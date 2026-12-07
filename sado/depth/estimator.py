"""Range and time-to-collision estimation from a single camera.

Three independent estimators, deliberately kept separate so the evaluation
harness can score each one and the report can compare them.

1. Known-size pinhole (`RangeMethod.KNOWN_SIZE`)
   Z = fy * H_real / h_px, using a per-class height prior. Metric, needs no
   ground plane, works for airborne or occluded-base objects. Its error is
   whatever the size prior's error is -- a child and a tall adult differ by
   ~40%, and that ratio passes straight through into the distance.

2. Ground plane / IPM (`RangeMethod.GROUND_PLANE`)
   Back-projects the bottom edge of the box onto a flat road. Needs no size
   prior at all, so it handles unknown-size objects, but it assumes flat
   ground and an unoccluded base, and it degrades sharply near the horizon
   where one pixel of box jitter is many metres of range.

3. Scale-change / looming TTC
   TTC = h / (dh/dt). This is the estimator that needs NO calibration of any
   kind -- no intrinsics, no camera height, no size prior. It is therefore the
   most trustworthy signal in an uncalibrated setup like public dashcam
   footage, and it is the one the decision layer leans on hardest.

   Derivation: for an object of real height H at range Z, the pixel height is
   h = fy*H/Z, so dh/dt = -fy*H*Z'/Z^2, and h / (dh/dt) = -Z/Z' = TTC.
   Every calibration constant cancels.

The fusion step combines (1) and (2) by inverse-variance weighting, with
variances that grow in the regimes where each method is known to be bad.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from sado.depth.camera import CameraModel
from sado.core.types import RangedObject, RangeMethod, Track

# Average real-world heights (in meters) for each object type.
# Used to guess distance: taller box on screen = closer to the car.
OBJECT_HEIGHTS_M: dict[str, float] = {
    "person": 1.70,
    "bicycle": 1.10,  # bike + rider silhouette as YOLO boxes it
    "car": 1.50,
    "motorcycle": 1.30,
    "bus": 3.20,
    "truck": 3.00,
    "train": 3.80,
    "traffic light": 0.80,
    "stop sign": 0.75,
    "dog": 0.55,
    "cat": 0.30,
}

# How much heights vary within each category (percentage uncertainty).
# People are fairly consistent (9% variation), while trucks vary wildly (35% variation).
# The fusion filter uses this to decide how much to trust each height guess.
HEIGHT_PRIOR_CV: dict[str, float] = {
    "person": 0.09,
    "bicycle": 0.15,
    "car": 0.13,
    "motorcycle": 0.15,
    "bus": 0.20,
    "truck": 0.35,
    "train": 0.30,
    "traffic light": 0.25,
    "stop sign": 0.15,
    "dog": 0.40,
    "cat": 0.35,
}
DEFAULT_HEIGHT_CV = 0.30


# Settings for measuring distance, approach speed, and Time-to-Collision (TTC).
@dataclass(slots=True)
class RangeConfig:
    # Look back 15 frames (0.5s) to measure if an object is growing, needing at least 5 frames to start.
    history_frames: int = 15
    min_history: int = 5

    # Ignore tiny boxes (<12px) and non-threatening collisions (>30s away).
    min_box_height_px: float = 12.0
    max_ttc_s: float = 30.0
    # A longer detection gap restarts the TTC fit: a box from before the gap may not match the object now.
    max_history_gap_s: float = 0.5

    # Growth trend must be 4x stronger than random jitter to be believed.
    min_slope_tstat: float = 4.0
    max_closing_speed_mps: float = 55.0  # Max believable closing speed (~200 km/h)
    # Enable both estimators and set boundary guards to reject cut-off boxes or horizon jitter.
    use_known_size: bool = True
    use_ground_plane: bool = True
    min_pixels_below_horizon: float = 8.0
    edge_margin_px: float = 4.0
    # Weight of the new distance reading in the reported distance. 1.0 = no smoothing (the default).
    # Smoothing at 0.45 lagged approaching objects and pushed the range too far: 17.8% -> 13.9% error
    # on drive 0091 without it, with no change in decisions (EXPERIMENTS.md D9). Off since Session 9.
    distance_smoothing: float = 1.0

# Fits a trend line through measurements over time to find the rate of change (slope).
# Also calculates a confidence score (t-statistic = slope / error) to prove 
# whether the change is a real physical trend or just random camera jitter.
def fit_slope(ts: np.ndarray, ys: np.ndarray) -> tuple[float, float] | None:
    n = len(ts)
    if n < 3 or len(ys) != n:
        return None

    dt = ts - ts.mean()
    sxx = float((dt * dt).sum())
    if sxx <= 1e-12:
        return None  # all samples at the same instant

    slope = float((dt * (ys - ys.mean())).sum() / sxx)

    resid = ys - (ys.mean() + slope * dt)
    ss_resid = float((resid**2).sum())
    dof = n - 2
    s2 = ss_resid / dof

    if s2 <= 0:
        # A perfect fit. Real data never does this, but synthetic tests do.
        return slope, float("inf")

    se_slope = math.sqrt(s2 / sxx)
    if se_slope <= 0:
        return slope, float("inf")
    return slope, abs(slope) / se_slope

# Rolling history kept for each tracked object across the last 32 frames (about 1 second).
# Used to calculate how fast an object is approaching by looking at trends over time.
@dataclass(slots=True)
class _History:
    t: deque[float] = field(default_factory=lambda: deque(maxlen=32))
    box_h: deque[float] = field(default_factory=lambda: deque(maxlen=32))
    distance: deque[float] = field(default_factory=lambda: deque(maxlen=32))
    smoothed_distance: float | None = None
    last_seen_frame: int = -1

# Main estimator that tracks distance, approach speed, and Time-to-Collision (TTC) for all objects.
class RangeEstimator:
    def __init__(
        self,
        camera: CameraModel,
        cfg: RangeConfig | None = None,
        *,
        heights_m: dict[str, float] | None = None,
    ) -> None:
        self.camera = camera
        self.cfg = cfg or RangeConfig()
        self.heights_m = dict(OBJECT_HEIGHTS_M if heights_m is None else heights_m)
        self._hist: dict[int, _History] = {}
        self._frame_index = 0

    def reset(self) -> None:
        self._hist.clear()
        self._frame_index = 0

    # ------------------------------------------------------------------ API

    def update(self, tracks: list[Track], t_capture: float) -> list[RangedObject]:
        # Count this incoming video frame and prepare an empty list for our results
        self._frame_index += 1
        out: list[RangedObject] = []

        # Loop through every obstacle currently tracked in the camera's view
        for trk in tracks:
            # Look up this object's memory notebook (or start a brand new one if we just saw it)
            hist = self._hist.setdefault(trk.track_id, _History())
            # Mark that we saw it in this frame so the cleanup system doesn't delete it
            hist.last_seen_frame = self._frame_index

            # Create the final output container for this object
            obj = RangedObject(track=trk)

            # An empty basket to hold our distance guesses and how reliable each one is
            by_method: dict[RangeMethod, tuple[float, float]] = {}

            # --- Method 1: Distance based on known height (e.g. adult = 1.7m) ---
            if self.cfg.use_known_size:
                est = self._known_size_range(trk)
                if est is not None:
                    by_method[RangeMethod.KNOWN_SIZE] = est  # Put (distance, uncertainty) in basket

            # --- Method 2: Distance based on where feet/tires touch the road ---
            if self.cfg.use_ground_plane:
                est = self._ground_plane_range(trk)
                if est is not None:
                    by_method[RangeMethod.GROUND_PLANE] = est  # Put (distance, uncertainty) in basket

            # Blend the two distance guesses together (the more trustworthy guess gets more weight)
            fused = self._fuse(by_method)
            if fused is not None:
                distance, method = fused

                # Optional smoothing (off by default: distance_smoothing = 1.0 keeps only the new reading)
                prev = hist.smoothed_distance
                a = self.cfg.distance_smoothing  # weight of the new reading
                smoothed = distance if prev is None else a * distance + (1 - a) * prev
                hist.smoothed_distance = smoothed

                # Give the distance to the car/driver
                obj.distance_m = round(smoothed, 3)
                obj.distance_method = method
                # Keep a record of what each individual method guessed for debugging
                obj.distance_by_method = {
                    m.value: round(d, 3) for m, (d, _) in by_method.items()
                }

                # IMPORTANT: Save the RAW un-smoothed distance into history!
                # If we saved smoothed numbers, the smoothing curve would look like an obstacle 
                # closing in on us, tricking the speed math into thinking a stationary object is moving.
                hist.distance.append(distance)
            else:
                # If we couldn't measure distance this frame, record a blank (NaN) to keep the timeline in sync
                hist.distance.append(float("nan"))
                # A box cut off by the bottom of the picture is inside the camera's blind zone. Both methods
                # reject it, but it is not gone: report the far edge of the blind zone as the most it can be.
                if trk.bbox.y2 >= self.camera.height - self.cfg.edge_margin_px:
                    limit = self.camera.min_ground_range_m()
                    if math.isfinite(limit):
                        obj.distance_m = round(limit, 3)

            # --- Collision & Speed Calculations over Time ---

            # Only record box size if the camera ACTUALLY sees it right now.
            # Never record our own blind guesses when an object is temporarily hidden (coasting).
            if not trk.is_coasting:
                hist.t.append(t_capture)           # When this frame was taken
                hist.box_h.append(trk.bbox.height) # How tall the box looked on screen

            # Calculate Time-to-Collision (TTC) purely from how fast the box is expanding (looming)
            ttc_scale = self._ttc_from_scale(hist, trk)
            obj.ttc_from_scale_s = ttc_scale

            # Record how much bigger the box got compared to the previous frame (for display)
            obj.scale_ratio = self._scale_ratio(hist)

            # Calculate approach speed in meters per second by checking how fast distance is shrinking
            closing = self._closing_speed(hist)
            obj.closing_speed_mps = closing

            # LOCK the official emergency braking trigger STRICTLY to the box expansion (looming) time.
            # Why? Because distance-based speed is too noisy and causes phantom braking at long range.
            # Box expansion requires zero camera calibration and never cries wolf.
            obj.ttc_s = ttc_scale

            # Add this fully analyzed object to our output list
            out.append(obj)

        # Clean up memory: forget any objects that have been off-screen for more than 30 frames (1 second)
        self._evict_stale()

        # Hand the completed results over to the decision policy
        return out

    # ------------------------------------------------------- range estimators
    def _known_size_range(self, trk: Track) -> tuple[float, float] | None:
        # 1. Look up how tall this object normally is in real life (e.g. human = 1.7m)
        real_h = self.heights_m.get(trk.class_name)
        if real_h is None:
            return None  # We don't know how tall this object is, so we can't guess distance

        # 2. Reject tiny boxes (< 12px tall) where camera shimmer would create huge distance errors
        h_px = trk.bbox.height
        if h_px < self.cfg.min_box_height_px:
            return None

        # 3. CRITICAL SAFETY CHECK: Reject boxes cut off by the top or bottom of the screen!
        # If a person is close, their head gets cut off, making the box look short.
        # A short box tricks the math into thinking they are far away (a fatal false-safe error).
        m = self.cfg.edge_margin_px
        if trk.bbox.y1 <= m or trk.bbox.y2 >= self.camera.height - m:
            return None

        # 4. Calculate distance using pinhole math: Distance = (Focal_Length * Real_Height) / Box_Height
        z = self.camera.distance_from_height(h_px, real_h)
        if z is None or z <= 0:
            return None

        # 5. Measure how uncertain this guess is (used later to weight it against the ground method):
        # - cv_prior: how much this object class naturally varies in real life (trucks vary more than people)
        # - cv_jitter: percentage error caused by a 2-pixel boundary wobble on screen
        cv_prior = HEIGHT_PRIOR_CV.get(trk.class_name, DEFAULT_HEIGHT_CV)
        cv_jitter = 2.0 / h_px
        rel = math.hypot(cv_prior, cv_jitter)  # Total percentage uncertainty

        # Return the distance in meters, and its uncertainty variance (sigma squared)
        return z, (rel * z) ** 2

    def _ground_plane_range(self, trk: Track) -> tuple[float, float] | None:
        # 1. Find where the object touches the pavement (middle of the box's bottom edge)
        u, v = trk.bbox.bottom_center

        # 2. Reject points too close to the horizon (within 8px):
        # Near the horizon, a tiny 1-pixel shift can change distance by 50+ meters, making it too jumpy.
        if v - self.camera.horizon_v < self.cfg.min_pixels_below_horizon:
            return None

        # 3. Reject boxes touching the bottom edge of the screen:
        # If cut off at the bottom, their feet are in the car's blind spot and not visible to the lens.
        if trk.bbox.y2 >= self.camera.height - self.cfg.edge_margin_px:
            return None

        # 4. Trace a line from the camera to the flat road to find the forward distance in meters
        z = self.camera.distance_from_ground(u, v)
        if z is None or z <= 0:
            return None

        # 5. Measure uncertainty using a "wiggle test":
        # See how much the distance jumps if the detector wobbles by 2 pixels up or down.
        # - Up close: a 2px wobble changes distance by only a few inches (very reliable).
        # - Far away: a 2px wobble changes distance by dozens of meters (very unreliable).
        z_lo = self.camera.distance_from_ground(u, v + 2.0)
        z_hi = self.camera.distance_from_ground(u, max(v - 2.0, self.camera.horizon_v + 0.5))
        if z_lo is None or z_hi is None:
            return None

        sigma = abs(z_hi - z_lo) / 2.0      # Meters of error caused by a 2-pixel wobble
        sigma = max(sigma, 0.05 * z)        # Never claim better than 5% accuracy (real roads aren't perfectly flat)

        # Return the distance in meters, and its uncertainty variance (sigma squared)
        return z, sigma**2

    # Fuse the two distance estimates (known height vs ground contact) together
    def _fuse(
        self, by_method: dict[RangeMethod, tuple[float, float]]
    ) -> tuple[float, RangeMethod] | None:
        # 1. If neither method produced a valid distance, return None
        if not by_method:
            return None

        # 2. If only one method succeeded, don't bother blending—just return its reading directly
        if len(by_method) == 1:
            method, (dist, _) = next(iter(by_method.items()))
            return dist, method

        # 3. Both methods succeeded: blend them by trusting the more confident one more.
        # Weight = 1 / variance. Low variance (high certainty) gets a huge vote; high variance gets a tiny vote.
        num = sum(d / var for d, var in by_method.values() if var > 0)    # Sum of (distance * weight)
        den = sum(1.0 / var for _, var in by_method.values() if var > 0)  # Sum of all weights

        # Guard against zero or corrupted weights
        if den <= 0:
            return None

        # Return the final weighted average distance, marked with the "FUSED" label
        return num / den, RangeMethod.FUSED

    # ---------------------------------------------------- temporal estimators

    def _ttc_from_scale(self, hist: _History, trk: Track) -> float | None:
        # --- PART 1: Check if we have enough history to measure a trend ---

        # We look back across the last 15 frames (about half a second of video)
        n = self.cfg.history_frames

        # If we have tracked this object for fewer than 5 frames, stop.
        # You cannot draw a trustworthy trend line through only 2 or 3 points.
        if len(hist.t) < self.cfg.min_history:
            return None


        # --- PART 2: Extract timestamps and box sizes for our analysis window ---

        # Pull the timestamps (in seconds) for the most recent 15 frames into an array
        ts = np.fromiter(hist.t, dtype=np.float64)[-n:]

        # Pull how tall the box looked (in pixels) for those same 15 frames
        hs = np.fromiter(hist.box_h, dtype=np.float64)[-n:]

        # Use only the samples after the last long detection gap
        gaps = np.flatnonzero(np.diff(ts) > self.cfg.max_history_gap_s)
        if gaps.size:
            ts, hs = ts[gaps[-1] + 1:], hs[gaps[-1] + 1:]

        # Double-check that our extracted window actually has at least 5 frames
        if len(ts) < self.cfg.min_history:
            return None

        # Make sure time actually passed between the first and last frame.
        # If the timestamps are identical, we can't calculate speed over time.
        if ts[-1] - ts[0] <= 1e-6:
            return None


        # --- PART 3: Guard against tiny boxes and zero-size bugs ---

        # Grab how tall the box looks on screen right now in the current frame
        h_now = float(hs[-1])

        # If the box is smaller than 12 pixels tall, stop.
        # Tiny distant boxes jitter by 1-2 pixels constantly, which falsely mimics 
        # an approach trend. We only measure boxes large enough to be stable.
        if h_now < self.cfg.min_box_height_px:
            return None

        # Guard against corrupted data: if any box height is zero or negative, stop 
        # so we don't crash when dividing by zero in the next step.
        if np.any(hs <= 1e-6):
            return None


        # --- PART 4: The 1/Height trick (linearizing the growth curve) ---

        # Flip every box height upside down: calculate (1 / height).
        # WHY? As an object approaches, raw box height curves sharply upward like a hockey stick.
        # Fitting a straight line to a sharp curve underestimates growth and makes the car brake too late!
        # But (1 / height) shrinks in a mathematically perfect STRAIGHT LINE, making our timing exact.
        gs = 1.0 / hs

        # Grab the current frame's (1 / height) value
        g_now = float(gs[-1])


        # --- PART 5: Fit a straight line through the data ---

        # Fit a trend line through our (1 / height) values across time
        fit = fit_slope(ts, gs)

        # If the line calculation failed (e.g. not enough spread), stop
        if fit is None:
            return None

        # Unpack the two results:
        # - slope: how fast (1 / height) is changing per second
        # - t_stat: confidence score (how much stronger the trend is compared to random camera noise)
        slope, t_stat = fit


        # --- PART 6: Confirm that a real collision course exists ---

        # If slope is zero or positive, (1 / height) is not shrinking.
        # That means the box is NOT expanding. The object is standing still or moving away from us.
        # There is no collision danger, so return None.
        if slope >= 0:
            return None

        # If the confidence score is below 4.0, the growth is too weak or noisy to distinguish 
        # from random camera vibration. Ignore it so we don't trigger false alarms.
        if t_stat < self.cfg.min_slope_tstat:
            return None


        # --- PART 7: Calculate Time-to-Collision (TTC) ---

        # Divide current (1 / height) by its rate of shrinkage.
        # The minus sign cancels the negative slope, giving exact seconds until impact!
        ttc = -g_now / slope

        # Sanity check: make sure the result is a real, positive number
        if not math.isfinite(ttc) or ttc <= 0:
            return None

        # If the collision is more than 30 seconds away, it's not an immediate emergency.
        # Report nothing so the car doesn't react to distant, non-threatening traffic.
        if ttc > self.cfg.max_ttc_s:
            return None

        # Return collision time in seconds, rounded to 3 decimal places (e.g. 2.145 seconds)
        return round(ttc, 3)

    def _scale_ratio(self, hist: _History) -> float | None:
        # Need at least 2 frames to compare "now" vs "before"
        if len(hist.box_h) < 2:
            return None

        # Grab the previous frame's box height and the current frame's box height
        h_prev, h_now = hist.box_h[-2], hist.box_h[-1]

        # Guard against zero previous height so we don't divide by zero
        if h_prev <= 1e-6:
            return None

        # Return the growth factor (e.g. 1.0500 means the box grew by 5% since last frame)
        return round(h_now / h_prev, 4)


    def _closing_speed(self, hist: _History) -> float | None:
        # 1. Need at least 5 frames of history to calculate a trustworthy speed
        if len(hist.t) < self.cfg.min_history:
            return None

        # Extract timestamps and distance readings for up to the last 15 frames
        n = min(len(hist.t), len(hist.distance), self.cfg.history_frames)
        ts = np.fromiter(hist.t, dtype=np.float64)[-n:]
        ds = np.fromiter(hist.distance, dtype=np.float64)[-n:]

        # 2. Filter out blank (NaN) frames where distance couldn't be calculated
        mask = np.isfinite(ds)
        if mask.sum() < self.cfg.min_history:
            return None  # Not enough valid distance numbers left to fit a line
        ts, ds = ts[mask], ds[mask]

        # 3. Fit a line through distance over time to find how fast the gap is changing
        fit = fit_slope(ts, ds)
        if fit is None:
            return None
        slope, t_stat = fit

        # Reject the reading if the change is too noisy to separate from camera jitter
        if t_stat < self.cfg.min_slope_tstat:
            return None

        # Invert the slope: distance shrinking (negative slope) means closing speed is positive
        closing = -slope

        # 4. Reality check: reject speeds above 55 m/s (~200 km/h) as sensor glitches
        if abs(closing) > self.cfg.max_closing_speed_mps:
            return None

        # Return approach speed in meters per second (e.g. 12.450 m/s)
        return round(closing, 3)


    def _evict_stale(self, max_missing: int = 30) -> None:
        # Clean up memory: find any object not seen for more than 30 frames (1 full second)
        dead = [
            tid
            for tid, h in self._hist.items()
            if self._frame_index - h.last_seen_frame > max_missing
        ]
        # Permanently delete them from memory so RAM doesn't grow indefinitely
        for tid in dead:
            del self._hist[tid]

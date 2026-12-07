"""Classical lane detector: no neural network, every step can be explained.

Pipeline:
[Camera image]
       │
       ▼
1. WARP    ──> Bird's-eye view (BEV) of the road, built from the camera model.
       │       From above, lane lines become two near-parallel lines.
       ▼
2. PAINT   ──> Keep narrow bright stripes: brighter than the road on BOTH sides.
       │
       ▼
3. SEARCH  ──> Sliding windows, near to far, for the left and the right line.
       │
       ▼
4. FIT     ──> x = a*z^2 + b*z + c in metres, for each line.
       │
       ▼
5. CHECK   ──> Reject impossible pairs. Infer a missing line from the lane width.

The BEV assumes a flat road (same assumption as the ground-plane range method).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from sado.core.types import BBox, LaneEstimate, LaneLine
from sado.depth.camera import CameraModel
from sado.lanes.base import LaneDetector


@dataclass(slots=True)
class LaneConfig:
    # --- Bird's-eye view: the patch of road we look at ---
    x_range_m: float = 8.0          # BEV covers 8 m to each side of the camera
    z_near_m: float = 6.0           # BEV starts here, or at the nearest road the camera can see
    z_far_m: float = 40.0           # paint further than 40 m is a few pixels wide, too unreliable
    px_per_m_x: float = 20.0        # 5 cm per BEV pixel sideways, needed to resolve 15 cm wide paint
    px_per_m_z: float = 10.0        # 10 cm per BEV pixel forward, lines are long so less detail is needed
    # --- Paint test ---
    marking_width_m: float = 0.15   # typical lane paint width
    min_contrast: float = 20.0      # paint must be this many grey levels brighter than the road beside it
    min_blob_length_m: float = 1.0  # paint dashes are 3 m or more, texture (leaves, cobbles, shadows) is shorter
    max_blob_slant: float = 0.5     # sideways metres per forward metre, lanes point forward (about 27 deg max)
    # --- Sliding-window search ---
    n_windows: int = 10
    window_margin_m: float = 0.5    # half-width of a search window
    min_window_px: int = 8          # paint pixels needed for a window to count as a hit
    # --- Curve fit ---
    max_residual_m: float = 0.3     # points further than this from the first fit are outliers
    min_curve_span_m: float = 15.0  # with less paint than this along z, fit a straight line (bend is unreliable)
    max_curvature: float = 0.025    # |a| limit, 1/(2a) = 20 m minimum bend radius
    min_curve_gain: float = 0.3     # a bend is kept only if it cuts the straight-line error by 30%
    # --- Sanity checks ---
    min_line_confidence: float = 0.3  # a line needs paint in 30% of its windows
    lane_width_m: float = 3.5       # used to infer a missing line when there is no history (KITTI Road median: 3.45 m)
    min_lane_width_m: float = 2.3
    max_lane_width_m: float = 4.8
    max_width_change_m: float = 1.0  # near and far width must agree: the two lines must be near parallel
    max_heading: float = 0.12       # |b| limit, about 7 deg: the car follows its lane, so its lane points the same way


class ClassicalLaneDetector(LaneDetector):
    def __init__(self, camera: CameraModel, cfg: LaneConfig | None = None) -> None:
        self.cfg = cfg or LaneConfig()
        self.camera = camera
        c = self.cfg

        # Road nearer than this is below the bottom of the image, so the BEV cannot start before it.
        self.z_near = max(c.z_near_m, camera.min_ground_range_m())
        self._H: np.ndarray | None = None
        if not math.isfinite(self.z_near) or self.z_near >= c.z_far_m:
            return  # camera sees no usable road, detector stays disabled
        self.bev_w = int(round(2 * c.x_range_m * c.px_per_m_x))
        self.bev_h = int(round((c.z_far_m - self.z_near) * c.px_per_m_z))

        # A flat road maps to the image by a homography (a 3x3 perspective transform),
        # so 4 road points and their 4 pixels define the whole warp.
        src, dst = [], []
        for x in (-c.x_range_m, c.x_range_m):
            for z in (self.z_near, c.z_far_m):
                p = camera.project_ground(x, z)
                if p is None:
                    return
                src.append(p)
                dst.append(self._to_bev(x, z))
        self._H = cv2.getPerspectiveTransform(np.float32(src), np.float32(dst))

        # Which BEV pixels come from inside the image. Pixels outside it are black and their
        # border with real road would look like a paint edge, so shrink the valid area a little.
        inside = np.full((camera.height, camera.width), 255, np.uint8)
        valid = cv2.warpPerspective(inside, self._H, (self.bev_w, self.bev_h), flags=cv2.INTER_NEAREST)
        k = self._paint_px()
        self._valid = cv2.erode(valid, np.ones((1, 6 * k + 1), np.uint8)) > 0

    # ---------------------------------------------------------- coordinates

    def _to_bev(self, x: float, z: float) -> tuple[float, float]:
        # metres -> BEV pixel (col, row). Row 0 is the far edge, like a map with forward = up.
        c = self.cfg
        return ((x + c.x_range_m) * c.px_per_m_x, (c.z_far_m - z) * c.px_per_m_z)

    def _paint_px(self) -> int:
        return max(1, round(self.cfg.marking_width_m * self.cfg.px_per_m_x))

    # ---------------------------------------------------------- steps 1 + 2

    def bev(self, image: np.ndarray) -> np.ndarray:
        """Step 1: the road seen from above. Also useful for debugging."""
        assert self._H is not None
        return cv2.warpPerspective(image, self._H, (self.bev_w, self.bev_h), flags=cv2.INTER_LINEAR)

    def paint_mask(self, image: np.ndarray, objects: Sequence[BBox] = ()) -> np.ndarray:
        """Step 2: True where the BEV pixel looks like lane paint.

        `objects` are boxes of detected cars, people etc. Their pixels are not road, and bright
        parts of them (white cars, clothing) can pass the paint test, so they are removed.
        """
        mask = self._paint_candidates(image)
        if objects:
            blocked = np.zeros(image.shape[:2], np.uint8)
            for b in objects:
                cv2.rectangle(blocked, (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2)), 1, -1)
            # warped, a box also hides the road behind the object, which the camera cannot see anyway
            mask &= 1 - cv2.warpPerspective(blocked, self._H, (self.bev_w, self.bev_h), flags=cv2.INTER_NEAREST)

        # Keep only blobs shaped like paint: long, and pointing forward.
        c = self.cfg
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        length_m = stats[:, cv2.CC_STAT_HEIGHT] / c.px_per_m_z
        side_m = stats[:, cv2.CC_STAT_WIDTH] / c.px_per_m_x
        keep = (length_m >= c.min_blob_length_m) & (side_m <= c.max_blob_slant * length_m + 2 * c.marking_width_m)
        keep[0] = False  # label 0 is the background
        return keep[labels]

    def _paint_candidates(self, image: np.ndarray) -> np.ndarray:
        """BEV pixels (0/1) that pass the brightness test. The learned detector replaces only this."""
        top = self.bev(image)
        # White and yellow paint are both bright in the green and red channels, grey road is not.
        grey = (top[:, :, 1].astype(np.float32) + top[:, :, 2].astype(np.float32)) / 2.0

        # Mean brightness of a paint-wide strip at each pixel, and of the strips 2 paint-widths
        # to the left and right. Paint = centre brighter than BOTH sides. A shadow edge or a
        # large bright area is brighter on one side only, so it fails the test.
        k = self._paint_px()
        centre = cv2.blur(grey, (k, 1))
        left = np.roll(centre, 2 * k, axis=1)
        right = np.roll(centre, -2 * k, axis=1)
        contrast = np.minimum(centre - left, centre - right)
        return ((contrast > self.cfg.min_contrast) & self._valid).astype(np.uint8)

    # ---------------------------------------------------------- steps 3 - 5

    def detect(
        self, image: np.ndarray, prior: LaneEstimate | None = None, objects: Sequence[BBox] = ()
    ) -> LaneEstimate | None:
        if self._H is None:
            return None
        rows, cols = np.nonzero(self.paint_mask(image, objects))
        c = self.cfg
        # every paint pixel as a road point in metres
        xs = cols / c.px_per_m_x - c.x_range_m
        zs = c.z_far_m - rows / c.px_per_m_z

        # Search near last frame's lane first (fast and stable). If that fails, search from scratch.
        if prior is not None:
            found = self._pair(xs, zs, prior)
            if found is not None:
                return found
        return self._pair(xs, zs, None)

    def _pair(self, xs: np.ndarray, zs: np.ndarray, prior: LaneEstimate | None) -> LaneEstimate | None:
        """Steps 3 - 5: find candidate lines on each side, then keep the best plausible lane."""
        c = self.cfg
        if prior is not None:
            starts_l: list[float | LaneLine] = [prior.left]
            starts_r: list[float | LaneLine] = [prior.right]
        else:
            starts_l, starts_r = self._start_positions(xs, zs)
        lefts = [f for s in starts_l if (f := self._find_line(xs, zs, s)) is not None]
        rights = [f for s in starts_r if (f := self._find_line(xs, zs, s)) is not None]
        extra_l, extra_r = self._edge_candidates()
        lefts += extra_l
        rights += extra_r
        # The car must be inside its own lane: left line on our left, right line on our right (at z = 0, beside us).
        # And the lane must point roughly where the car points. Tram rails and the next road's lines often fail this.
        lefts = [f for f in lefts if f[0].c < 0 and abs(f[0].b) <= c.max_heading]
        rights = [f for f in rights if f[0].c > 0 and abs(f[0].b) <= c.max_heading]

        # Best pair: both lines well supported, and the width close to a normal lane.
        # The strongest paint on a side is often the sidewalk edge or the next lane's line,
        # so scoring the PAIR beats picking the strongest line on each side.
        best, best_score = None, -math.inf
        for left in lefts:
            for right in rights:
                if not self._plausible(left, right):
                    continue
                w = right[0].x_at(self.z_near) - left[0].x_at(self.z_near)
                score = left[0].confidence + right[0].confidence - abs(w - c.lane_width_m) / c.lane_width_m
                if score > best_score:
                    best, best_score = (left, right), score
        if best is not None:
            left, right = best
            return LaneEstimate(left[0], right[0], z_min=self.z_near, z_max=max(left[1], right[1]))

        # No plausible pair: keep the one line nearest the car (most likely our own lane
        # boundary) and copy it one lane width across.
        if not lefts and not rights:
            return None
        line, z_max = min(lefts + rights, key=lambda f: abs(f[0].x_at(self.z_near)))
        width = c.lane_width_m
        if prior is not None:
            width = min(max(prior.width_at(self.z_near), c.min_lane_width_m), c.max_lane_width_m)
        if any(line is f[0] for f in lefts):
            lane = LaneEstimate(line, LaneLine(line.a, line.b, line.c + width, 0.0), self.z_near, z_max)
        else:
            lane = LaneEstimate(LaneLine(line.a, line.b, line.c - width, 0.0), line, self.z_near, z_max)
        # the copied line must also leave the car inside the lane, else this line belongs to another lane
        return lane if lane.left.c < 0 < lane.right.c else None

    def _edge_candidates(self) -> tuple[list[tuple[LaneLine, float]], list[tuple[LaneLine, float]]]:
        """Extra (left, right) line candidates that are not paint. Classical has none."""
        return [], []

    def _plausible(self, left: tuple[LaneLine, float], right: tuple[LaneLine, float]) -> bool:
        """A real lane: sane width near and far, and the two lines near parallel."""
        c = self.cfg
        z_far = min(left[1], right[1])
        w_near = right[0].x_at(self.z_near) - left[0].x_at(self.z_near)
        w_far = right[0].x_at(z_far) - left[0].x_at(z_far)
        return (
            c.min_lane_width_m <= w_near <= c.max_lane_width_m
            and c.min_lane_width_m <= w_far <= c.max_lane_width_m
            and abs(w_far - w_near) <= c.max_width_change_m
        )

    def _start_positions(self, xs: np.ndarray, zs: np.ndarray) -> tuple[list[float], list[float]]:
        """Where lines may start: the paint peaks near the car, up to 3 per side, nearest first."""
        c = self.cfg
        near = zs < self.z_near + (c.z_far_m - self.z_near) / 2.0
        bins = np.arange(-c.x_range_m, c.x_range_m + 0.1, 0.1)
        hist, _ = np.histogram(xs[near], bins=bins)
        hist = np.convolve(hist, np.ones(3), mode="same")  # smooth, so a dashed line still gives one peak
        centres = (bins[:-1] + bins[1:]) / 2.0

        # a peak = a bin at least as high as its neighbours, with enough paint
        mid = hist[1:-1]
        is_peak = (mid >= hist[:-2]) & (mid > hist[2:]) & (mid >= c.min_window_px)
        peaks = centres[1:-1][is_peak]
        limit = c.max_lane_width_m * 0.8  # our car can sit off-centre, so each side gets a wide range
        left = sorted((float(x) for x in peaks if -limit <= x <= -0.3), key=abs)[:3]
        right = sorted((float(x) for x in peaks if 0.3 <= x <= limit), key=abs)[:3]
        return left, right

    def _find_line(
        self, xs: np.ndarray, zs: np.ndarray, start: float | LaneLine
    ) -> tuple[LaneLine, float] | None:
        """Steps 3 + 4 for one line. Returns the line and the furthest z where paint was found."""
        c = self.cfg
        edges = np.linspace(self.z_near, c.z_far_m, c.n_windows + 1)
        guide = start if isinstance(start, LaneLine) else None
        x_cur = start if guide is None else guide.x_at(self.z_near)
        slope = 0.0  # sideways drift per window, so the search follows a bend
        last_hit: tuple[int, float] | None = None
        keep = np.zeros(len(xs), dtype=bool)
        hits = 0

        for i in range(c.n_windows):
            z_lo, z_hi = edges[i], edges[i + 1]
            if guide is not None:
                x_cur = guide.x_at((z_lo + z_hi) / 2.0)
            sel = (zs >= z_lo) & (zs < z_hi) & (np.abs(xs - x_cur) < c.window_margin_m)
            if np.count_nonzero(sel) >= c.min_window_px:
                keep |= sel
                hits += 1
                x_new = float(np.median(xs[sel]))
                if last_hit is not None:
                    # damped, so one window on stray paint cannot send the search off sideways
                    slope = 0.5 * slope + 0.5 * (x_new - last_hit[1]) / (i - last_hit[0])
                last_hit = (i, x_new)
                x_cur = x_new
            if guide is None:
                x_cur += slope

        confidence = hits / c.n_windows
        if confidence < c.min_line_confidence or np.count_nonzero(keep) < 3 * c.min_window_px:
            return None

        z, x = zs[keep], xs[keep]
        coeffs = self._fit(z, x)
        # drop outliers (other paint that fell inside a window) and fit again
        inliers = np.abs(np.polyval(coeffs, z) - x) < c.max_residual_m
        if np.count_nonzero(inliers) >= max(3 * c.min_window_px, len(z) // 2):
            z, x = z[inliers], x[inliers]
            coeffs = self._fit(z, x)
        a, b, cc = coeffs
        return LaneLine(float(a), float(b), float(cc), confidence), float(z.max())

    def _fit(self, z: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Fit x = a*z^2 + b*z + c, but only keep the bend (a) when the data clearly needs it.

        Most roads are straight. A curve fit always matches the points a little better, even
        when the extra bend only follows noise or stray paint far away, so it must earn its place:
        it must cut the error of the straight fit by `min_curve_gain`.
        """
        c = self.cfg
        line = np.concatenate(([0.0], np.polyfit(z, x, 1)))
        if z.max() - z.min() < c.min_curve_span_m:
            return line
        curve = np.polyfit(z, x, 2)
        if abs(curve[0]) > c.max_curvature:
            return line
        rms_line = np.sqrt(np.mean((np.polyval(line, z) - x) ** 2))
        rms_curve = np.sqrt(np.mean((np.polyval(curve, z) - x) ** 2))
        return curve if rms_curve < (1.0 - c.min_curve_gain) * rms_line else line

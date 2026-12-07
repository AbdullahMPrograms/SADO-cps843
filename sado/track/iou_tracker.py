"""Multi-object tracker: IoU + Hungarian assignment with motion prediction.

Detection is stateless. Frame N says "a person at (x,y,w,h)"; frame N+1 says
"a person at (x',y',w',h')" with no guarantee it is the same person. Every
scale-change range estimate and every time-to-collision number in this system
is a comparison of one object against *itself* at an earlier time.

Pipeline:
[New Detections]
       │
       ▼
1. AGE      ──> Increment age of all existing tracks (+1)
       │
       ▼
2. MATCH    ──> Solve bipartite matching between predicted tracks and new boxes
       │
       ▼
3. UPDATE   ──> Matched: absorb box & update velocity
   COAST    ──> Unmatched Tracks: extrapolate forward using dead reckoning
   CREATE   ──> Unmatched Detections: spawn new tracks with a unique ID
       │
       ▼
4. DELETE   ──> Prune tracks that haven't been seen for > max_age (8) frames
       │
       ▼
5. PUBLISH  ──> Emit confirmed/active tracks as public Track objects
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from sado.core.types import BBox, Detection, Track


@dataclass(slots=True)
class TrackerConfig:
    min_iou: float = 0.25   # minimum IoU to accept a tracking match
    max_age: int = 8    # maximum number of frames to keep a track alive without seeing it
    min_hits: int = 3   # minimum number of hits before a track is confirmed
    velocity_smoothing: float = 0.5   # bounding boxes jitter quite a bit, velocity calculations are hard to make, smooth to avoid
    max_centre_dist: float = 0.6
    max_size_ratio: float = 2.0


class _TrackState:
    # Private state of Track
    # This is the internal representation of a track's state, which is not directly exposed to anywhere else
    # This is important as we here calculate values internally, but are not meant to be used outside of this module
    __slots__ = (
        "track_id", "bbox", "class_id", "class_name", "confidence",
        "age", "hits", "time_since_update", "vx", "vy", "vh",
    )

    def __init__(self, track_id: int, det: Detection) -> None:
        self.track_id = track_id
        self.bbox = det.bbox
        self.class_id = det.class_id
        self.class_name = det.class_name
        self.confidence = det.confidence
        self.age = 0
        self.hits = 1
        self.time_since_update = 0
        self.vx = 0.0  # px/frame, box centre
        self.vy = 0.0
        self.vh = 0.0  # px/frame, box height growth

    MIN_HALF_SIZE = 1.0  # px; a box may never collapse to nothing

    def predict_bbox(self, *, grow: bool = True) -> BBox:
        """
        Extrapolate the bounding box using the current velocity
        Scale based on height of object (much more stable than width)
        """
        b = self.bbox
        half_w, half_h = b.width / 2.0, b.height / 2.0
        center_x, center_y = b.center_x + self.vx, b.center_y + self.vy

        if grow and half_h > 1e-6:
            new_half_h = half_h + self.vh / 2.0

            # if an object is moving away, or if a bounding box jitters -vh
            # an unclamped calculation can produce a negative height, which is nonsense. Clamp to a minimum size to avoid this.
            new_half_h = max(new_half_h, self.MIN_HALF_SIZE)
            scale = new_half_h / half_h
            hw, hh = max(half_w * scale, self.MIN_HALF_SIZE), new_half_h
        else:
            hw, hh = max(half_w, self.MIN_HALF_SIZE), max(half_h, self.MIN_HALF_SIZE)

        return BBox(
            center_x - hw, center_y - hh,
            center_x + hw, center_y + hh,
        )

    def update(self, det: Detection, alpha: float) -> None:
        # Update the track when matched to a detection
        prev = self.bbox
        self.vx = alpha * (det.bbox.center_x - prev.center_x) + (1 - alpha) * self.vx
        self.vy = alpha * (det.bbox.center_y - prev.center_y) + (1 - alpha) * self.vy
        self.vh = alpha * (det.bbox.height - prev.height) + (1 - alpha) * self.vh
        self.bbox = det.bbox
        self.confidence = det.confidence
        self.hits += 1
        self.time_since_update = 0

    def coast(self) -> None:
        # Keep a dead detection alive based on the last known trajectory and keep the identity alive
        self.bbox = self.predict_bbox(grow=False) # Don't grow the box when coasting, as we don't know if the object is moving away or towards us
        self.time_since_update += 1

    def to_public(self) -> Track:
        return Track(
            track_id=self.track_id,
            bbox=self.bbox,
            class_id=self.class_id,
            class_name=self.class_name,
            confidence=self.confidence,
            age=self.age,
            hits=self.hits,
            time_since_update=self.time_since_update,
        )


class IouTracker:
    def __init__(self, cfg: TrackerConfig | None = None) -> None:
        self.cfg = cfg or TrackerConfig()
        self._tracks: list[_TrackState] = []
        self._next_id = 1

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1

    def update(self, detections: list[Detection]) -> list[Track]:
        """Advance the tracker by one frame; return the publishable tracks."""
        for t in self._tracks:
            t.age += 1

        matches, unmatched_tracks, unmatched_dets = self._associate(detections) # All tracking results are bound to these 3 variables regardless of method

        # self.tracks = memory
        # detections = brand new list of detections from yolo in latest frame

        # matches = in memory & seen again in latest frame, so update
        for ti, di in matches:
            self._tracks[ti].update(detections[di], self.cfg.velocity_smoothing)

        # Unmatched tracks = in memory but not seen in latest frame, so coast
        for ti in unmatched_tracks:
            self._tracks[ti].coast()

        # Unmatched detections = brand new detections that have not been seen before, so create new tracks
        for di in unmatched_dets:
            self._tracks.append(_TrackState(self._next_id, detections[di]))
            self._next_id += 1

        # delete tracks > max age
        self._tracks = [t for t in self._tracks if t.time_since_update <= self.cfg.max_age]

        # Return a clean set of tracks that is seen > min_hits or is immediately new
        return [
            t.to_public()
            for t in self._tracks
            if t.hits >= self.cfg.min_hits
            or (t.age < self.cfg.min_hits and not t.time_since_update)
        ]


    # DATA ASSOCIATION (HUNGARIAN MATCHING)
    #
    # We use Hungarian matching (linear_sum_assignment) instead of greedy matching:
    # 1. Greedy matching pairs whatever has the highest overlap first, which 
    #    swaps IDs when two objects cross paths (e.g. crossing pedestrians).
    # 2. Hungarian finds the globally optimal pairing for all objects at once, 
    #    preventing ID swaps and the wild speed/TTC spikes they cause.
    # 3. We pass `-iou` because the algorithm minimizes cost, so minimizing 
    #    negative overlap maximizes total IoU.
    def _associate(
        self, detections: list[Detection]
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        n_t, n_d = len(self._tracks), len(detections)
        if n_t == 0:
            return [], [], list(range(n_d))
        if n_d == 0:
            return [], list(range(n_t)), []

        iou = np.zeros((n_t, n_d), dtype=np.float32)
        for i, trk in enumerate(self._tracks):
            predicted = trk.predict_bbox()
            for j, det in enumerate(detections):
                # Class gate: identity must not migrate between categories.
                if det.class_id != trk.class_id:
                    continue
                iou[i, j] = predicted.iou(det.bbox)

        # Hungarian maximises total IoU (minimise the negative).
        rows, cols = linear_sum_assignment(-iou)

        matches: list[tuple[int, int]] = []
        matched_t: set[int] = set()
        matched_d: set[int] = set()
        for i, j in zip(rows, cols, strict=True):
            if iou[i, j] < self.cfg.min_iou:
                continue  # gated out: a forced bad match is worse than none
            matches.append((int(i), int(j)))
            matched_t.add(int(i))
            matched_d.add(int(j))

        unmatched_tracks = [i for i in range(n_t) if i not in matched_t]
        unmatched_dets = [j for j in range(n_d) if j not in matched_d]

        if unmatched_tracks and unmatched_dets:
            extra = self._match_by_centre(detections, unmatched_tracks, unmatched_dets)
            for ti, di in extra:
                matches.append((ti, di))
                matched_t.add(ti)
                matched_d.add(di)
            unmatched_tracks = [i for i in unmatched_tracks if i not in matched_t]
            unmatched_dets = [j for j in unmatched_dets if j not in matched_d]

        return matches, unmatched_tracks, unmatched_dets


    # STAGE 2: GEOMETRIC RESCUE (SCALE-FREE CENTER MATCHING)
    #
    # Rescues valid pairs that Stage 1 (IoU overlap) missed:
    # 1. Why IoU fails: Distant objects (e.g. a pedestrian at 40m) are tiny in 
    #    pixels. A tiny 5px detection jitter drops IoU to 0%, causing constant 
    #    ID resets and losing velocity history.
    # 2. Scale-free distance: We divide center distance by the box diagonal, 
    #    so the threshold behaves identically at 5m and at 50m.
    # 3. Height check: Candidates must be within 0.5x to 2.0x of predicted height 
    #    so a small distant box isn't claimed by a large nearby foreground object.
    def _match_by_centre(
        self, detections: list[Detection], t_idx: list[int], d_idx: list[int]
    ) -> list[tuple[int, int]]:
        """Rescue matches that overlap missed, using scale-free geometry."""
        cost = np.full((len(t_idx), len(d_idx)), 1e6, dtype=np.float32)

        for a, ti in enumerate(t_idx):
            trk = self._tracks[ti]
            pred = trk.predict_bbox()
            diag = math.hypot(pred.width, pred.height)
            if diag <= 1e-6:
                continue
            for b, di in enumerate(d_idx):
                det = detections[di]
                if det.class_id != trk.class_id:
                    continue

                # Centre offset as a fraction of the box diagonal.
                dist = math.hypot(
                    pred.center_x - det.bbox.center_x,
                    pred.center_y - det.bbox.center_y,
                ) / diag
                if dist > self.cfg.max_centre_dist:
                    continue

                # Size must be comparable. This stops a distant small box
                # being claimed by a near large track.
                h_ratio = pred.height / max(det.bbox.height, 1e-6)
                if not (1 / self.cfg.max_size_ratio <= h_ratio <= self.cfg.max_size_ratio):
                    continue

                cost[a, b] = dist

        rows, cols = linear_sum_assignment(cost)
        out: list[tuple[int, int]] = []
        for a, b in zip(rows, cols, strict=True):
            if cost[a, b] >= 1e6:
                continue
            out.append((t_idx[a], d_idx[b]))
        return out

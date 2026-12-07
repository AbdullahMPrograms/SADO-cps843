"""Learned lane detector: a neural network finds road and paint, SADO does the geometry.

Same pipeline as lanes/classical.py, with two changes:

1. PAINT  ──> the network's lane-line mask replaces the brightness test, and only paint
              on or beside the network's road mask is kept. Buildings, poles and planters
              are not road, so the streaks they made in the bird's-eye view are gone.
2. EDGES  ──> the edge of the road (a curb, grass, a parked car) is also offered as a
              lane boundary. Urban lanes often have paint on one side only.

Everything after that is unchanged and shared: sliding windows, curve fit in metres,
pair scoring, and the "car inside its lane / lane points our way" checks.

HybridLaneDetector (below) keeps BOTH paint sources, and trusts road edges less.
"""

from __future__ import annotations

import cv2
import numpy as np

from sado.core.types import LaneLine
from sado.depth.camera import CameraModel
from sado.lanes.classical import ClassicalLaneDetector, LaneConfig
from sado.lanes.segmenters import RoadSegmenter, TwinLiteNetPlusSegmenter, YoloPv2Segmenter

LANE_MODELS = ("classical", "twinlite", "yolopv2", "hybrid")


class LearnedLaneDetector(ClassicalLaneDetector):
    def __init__(self, camera: CameraModel, segmenter: RoadSegmenter, cfg: LaneConfig | None = None) -> None:
        super().__init__(camera, cfg)
        self.segmenter = segmenter
        self._road: np.ndarray | None = None  # BEV road mask of the current frame
        self._near_road: np.ndarray | None = None  # the road mask plus 0.5 m on each side (0/1)
        # Image-space (road, lanes) masks of the last frame, for debugging and drawing.
        self.last_masks: tuple[np.ndarray, np.ndarray] | None = None

    def _warp(self, mask: np.ndarray) -> np.ndarray:
        return cv2.warpPerspective(mask.astype(np.uint8), self._H, (self.bev_w, self.bev_h), flags=cv2.INTER_NEAREST)

    def _paint_candidates(self, image: np.ndarray) -> np.ndarray:
        road, lanes = self.segmenter.segment(image)
        self.last_masks = (road, lanes)
        valid = self._valid.astype(np.uint8)
        road_bev = self._warp(road) & valid
        self._road = road_bev.astype(bool)
        # Paint sits on the road or on its border, so allow 0.5 m beyond the road mask.
        k = max(1, round(0.5 * self.cfg.px_per_m_x))
        self._near_road = cv2.dilate(road_bev, np.ones((1, 2 * k + 1), np.uint8))
        return self._warp(lanes) & self._near_road & valid

    def _edge_candidates(self) -> tuple[list[tuple[LaneLine, float]], list[tuple[LaneLine, float]]]:
        """The road edges left and right of the car, as lane boundary candidates."""
        if self._road is None:
            return [], []
        c = self.cfg
        col0 = int(round(c.x_range_m * c.px_per_m_x))  # BEV column of x = 0, straight ahead of the camera
        sides: dict[str, list[tuple[float, float]]] = {"left": [], "right": []}
        for r in range(self.bev_h):
            row = self._road[r]
            if not row[col0]:
                continue  # the road ahead is hidden here (a car, or the road has ended)
            z = c.z_far_m - r / c.px_per_m_z
            off_left = np.flatnonzero(~row[:col0])
            off_right = np.flatnonzero(~row[col0:])
            # The first non-road pixel on each side is the edge, but only if it is inside the
            # image. Outside the image there is no information, so it is not an edge.
            if off_left.size and self._valid[r, off_left[-1]]:
                sides["left"].append(((off_left[-1] + 1) / c.px_per_m_x - c.x_range_m, z))
            if off_right.size and self._valid[r, col0 + off_right[0]]:
                sides["right"].append(((col0 + off_right[0]) / c.px_per_m_x - c.x_range_m, z))

        out: dict[str, list[tuple[LaneLine, float]]] = {"left": [], "right": []}
        edges = np.linspace(self.z_near, c.z_far_m, c.n_windows + 1)
        for side, pts in sides.items():
            if len(pts) < 3 * c.min_window_px:
                continue
            x, z = np.array(pts).T
            confidence = np.count_nonzero(np.histogram(z, bins=edges)[0] >= 3) / c.n_windows
            if confidence < c.min_line_confidence:
                continue
            coeffs = self._fit(z, x)
            inliers = np.abs(np.polyval(coeffs, z) - x) < c.max_residual_m
            if np.count_nonzero(inliers) >= len(z) // 2:
                z, x = z[inliers], x[inliers]
                coeffs = self._fit(z, x)
            a, b, cc = coeffs
            out[side].append((LaneLine(float(a), float(b), float(cc), confidence), float(z.max())))
        return out["left"], out["right"]


class HybridLaneDetector(LearnedLaneDetector):
    """Network paint OR brightness paint, both near the network's road; road edges count less.

    Why (EXPERIMENTS.md L19): on a curve (KITTI 0028) the network's lane mask can miss the
    lines and its road mask can be a narrow strip. Then two STRAIGHT road edges won the pair
    score and the drawn lane did not bend. The brightness test still saw the curved paint.
    The road mask still removes the off-road streaks that hurt classical in the city.
    """

    def __init__(
        self,
        camera: CameraModel,
        segmenter: RoadSegmenter,
        cfg: LaneConfig | None = None,
        edge_weight: float = 0.5,
    ) -> None:
        super().__init__(camera, segmenter, cfg)
        self.edge_weight = edge_weight  # road-edge confidence is multiplied by this

    def _paint_candidates(self, image: np.ndarray) -> np.ndarray:
        network = super()._paint_candidates(image)  # also sets self._road and self._near_road
        bright = ClassicalLaneDetector._paint_candidates(self, image)
        return network | (bright & self._near_road)

    def _edge_candidates(self) -> tuple[list[tuple[LaneLine, float]], list[tuple[LaneLine, float]]]:
        def weaker(cands: list[tuple[LaneLine, float]]) -> list[tuple[LaneLine, float]]:
            return [(LaneLine(l.a, l.b, l.c, l.confidence * self.edge_weight), z) for l, z in cands]

        left, right = super()._edge_candidates()
        return weaker(left), weaker(right)


def build_lane_detector(
    name: str,
    camera: CameraModel,
    *,
    device: str = "cpu",
    cfg: LaneConfig | None = None,
    segmenter: RoadSegmenter | None = None,
) -> ClassicalLaneDetector:
    """One place that turns a model name into a detector. `segmenter` lets callers reuse a loaded network."""
    if name == "classical":
        return ClassicalLaneDetector(camera, cfg)
    if segmenter is None:
        segmenter = build_segmenter("twinlite" if name == "hybrid" else name, device=device)
    if name == "hybrid":
        return HybridLaneDetector(camera, segmenter, cfg)
    return LearnedLaneDetector(camera, segmenter, cfg)


def build_segmenter(name: str, *, device: str = "cpu", width: int = 640, fit: str = "pad") -> RoadSegmenter:
    # "pad" keeps KITTI's true picture shape; it scored higher than "stretch" for both models
    if name == "twinlite":
        return TwinLiteNetPlusSegmenter(device=device, width=width, fit=fit)
    if name == "yolopv2":
        return YoloPv2Segmenter(device=device, width=width, fit=fit)
    raise ValueError(f"unknown lane model {name!r}, choose from {LANE_MODELS}")

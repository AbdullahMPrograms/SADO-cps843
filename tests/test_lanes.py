"""Lane detection, lane tracking, and the lane-shaped corridor.

The detector tests paint lanes with a KNOWN shape onto a synthetic road image,
using the camera model, then check the detector measures that shape back in
metres. Real-footage accuracy is measured separately on KITTI Road by
scripts/evaluate/evaluate_lanes.py, because it needs downloaded labels.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from sado.core.types import (
    Action, BBox, HazardLevel, LaneEstimate, LaneLine, PerceptionOutput, RangedObject, Track,
)
from sado.decide.policy import DecisionPolicy
from sado.depth.camera import CameraModel
from sado.lanes.classical import ClassicalLaneDetector
from sado.lanes.tracker import LaneTracker, LaneTrackerConfig

W, H = 1242, 375


def kitti_camera() -> CameraModel:
    return CameraModel(fx=721.5, fy=721.5, cx=609.6, cy=172.9, width=W, height=H, height_m=1.65)


def road_image(cam: CameraModel, lines, *, dash: tuple[float, float] | None = None, seed: int = 0) -> np.ndarray:
    """Grey noisy road with white paint along each line x = f(z).

    dash = (mark length, period) in metres, e.g. (3, 6) = 3 m marks with 3 m gaps.
    """
    rng = np.random.default_rng(seed)
    img = rng.normal(90, 6, (H, W, 3)).clip(0, 255).astype(np.uint8)
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    # every pixel below the horizon -> road point (same maths as CameraModel.ground_point, pitch 0)
    below = v > cam.cy + 1
    z = np.where(below, cam.fy * cam.height_m / np.maximum(v - cam.cy, 1e-6), 1e6)  # 1e6 = sky, never painted
    x = (u - cam.cx) / cam.fx * z
    for f in lines:
        paint = below & (np.abs(x - f(z)) < 0.075)
        if dash is not None:
            paint &= (z % dash[1]) < dash[0]
        img[paint] = 230
    return img


def straight(c: float):
    return lambda z: c + 0.0 * z


# ---------------------------------------------------------------- camera


def test_project_ground_is_the_reverse_of_ground_point():
    for pitch in (0.0, 3.0, -1.0):
        cam = CameraModel.from_fov(1280, 720, 70.0, height_m=1.3, pitch_deg=pitch)
        for x, z in ((0.0, 5.0), (-2.0, 12.0), (3.5, 30.0)):
            u, v = cam.project_ground(x, z)
            back = cam.ground_point(u, v)
            assert back is not None
            assert back[0] == pytest.approx(x, abs=1e-6)
            assert back[1] == pytest.approx(z, abs=1e-6)


def test_project_ground_behind_camera_is_none():
    assert kitti_camera().project_ground(0.0, -5.0) is None


# ---------------------------------------------------------------- detector


def test_straight_lane_is_measured_in_metres():
    cam = kitti_camera()
    lane = ClassicalLaneDetector(cam).detect(road_image(cam, [straight(-1.7), straight(1.8)]))
    assert lane is not None
    assert lane.left.c == pytest.approx(-1.7, abs=0.1)
    assert lane.right.c == pytest.approx(1.8, abs=0.1)
    assert abs(lane.left.b) < 0.01 and abs(lane.right.b) < 0.01
    assert lane.left.confidence > 0.5 and lane.right.confidence > 0.5
    assert lane.width_at(15.0) == pytest.approx(3.5, abs=0.15)


def test_dashed_centre_line_is_still_found():
    cam = kitti_camera()
    img = road_image(cam, [straight(-1.75)], dash=(3.0, 6.0))
    img = np.maximum(img, road_image(cam, [straight(1.75)], seed=1))
    lane = ClassicalLaneDetector(cam).detect(img)
    assert lane is not None
    assert lane.left.confidence > 0  # measured, not inferred
    assert lane.left.c == pytest.approx(-1.75, abs=0.1)


def test_curve_is_measured():
    cam = kitti_camera()
    a = 0.004  # bend radius 1/(2a) = 125 m
    img = road_image(cam, [lambda z: a * z**2 - 1.75, lambda z: a * z**2 + 1.75])
    lane = ClassicalLaneDetector(cam).detect(img)
    assert lane is not None
    assert lane.left.a == pytest.approx(a, abs=0.0015)
    assert lane.path_x_at(30.0) == pytest.approx(a * 30**2, abs=0.5)


def test_one_line_infers_the_other_from_lane_width():
    cam = kitti_camera()
    lane = ClassicalLaneDetector(cam).detect(road_image(cam, [straight(-1.6)]))
    assert lane is not None
    assert lane.left.confidence > 0
    assert lane.right.confidence == 0.0  # inferred
    assert lane.right.c == pytest.approx(-1.6 + 3.5, abs=0.1)


def test_blank_road_gives_no_lane():
    cam = kitti_camera()
    assert ClassicalLaneDetector(cam).detect(road_image(cam, [])) is None


def test_short_bright_marks_are_not_paint():
    # 0.4 m marks every 1.2 m: the right width for paint, but far too short (leaves, cobbles, litter)
    cam = kitti_camera()
    img = road_image(cam, [straight(-1.7), straight(1.8)], dash=(0.4, 1.2))
    assert ClassicalLaneDetector(cam).detect(img) is None


def test_lines_pointing_away_from_our_heading_are_rejected():
    # 0.25 m sideways per metre ahead (14 deg): the car is not driving in this "lane" (e.g. tram rails)
    cam = kitti_camera()
    img = road_image(cam, [lambda z: 0.25 * z - 3.0, lambda z: 0.25 * z + 0.5])
    assert ClassicalLaneDetector(cam).detect(img) is None


def test_paint_inside_object_boxes_is_ignored():
    cam = kitti_camera()
    img = road_image(cam, [straight(-1.75), straight(1.75)])
    det = ClassicalLaneDetector(cam)
    # a box over the whole right half of the road, like a large vehicle beside us
    u_mid = int(cam.project_ground(0.6, 10.0)[0])
    lane = det.detect(img, objects=[BBox(u_mid, 0, W, H)])
    assert lane is not None
    assert lane.right.confidence == 0.0  # the right line was hidden, so it is inferred


def test_disabled_when_camera_sees_no_road():
    cam = CameraModel.from_fov(W, H, 60.0, pitch_deg=-30.0)  # pointing at the sky
    assert ClassicalLaneDetector(cam).detect(np.zeros((H, W, 3), np.uint8)) is None


# ---------------------------------------------------------------- tracker


def lane(c_left: float, c_right: float, conf: float = 0.8) -> LaneEstimate:
    return LaneEstimate(LaneLine(0, 0, c_left, conf), LaneLine(0, 0, c_right, conf), 6.0, 40.0)


def test_tracker_smooths_measurements():
    trk = LaneTracker(LaneTrackerConfig(smoothing=0.5))
    trk.update(lane(-1.8, 1.8))
    out = trk.update(lane(-1.4, 1.8))
    assert out.left.c == pytest.approx(-1.6)


def test_tracker_coasts_then_drops_the_lane():
    trk = LaneTracker(LaneTrackerConfig(max_age=3))
    trk.update(lane(-1.8, 1.8))
    for i in range(1, 4):
        out = trk.update(None)
        assert out is not None and out.coasting == i
    assert trk.update(None) is None


def test_tracker_rejects_a_single_jump_but_accepts_a_lane_change():
    trk = LaneTracker(LaneTrackerConfig(max_jump_m=0.8, jump_confirm_frames=3))
    trk.update(lane(-1.8, 1.8))
    out = trk.update(lane(1.8, 5.3))  # jumped one lane right
    assert out.left.c == pytest.approx(-1.8) and out.coasting == 1
    trk.update(lane(1.8, 5.3))
    out = trk.update(lane(1.8, 5.3))  # third frame in a row: real lane change
    assert out.left.c == pytest.approx(1.8) and out.coasting == 0


# ---------------------------------------------------------------- policy


def obj_at(cam: CameraModel, x: float, z: float) -> RangedObject:
    """A 1.7 m person standing at road point (x, z)."""
    u, v = cam.project_ground(x, z)
    h = cam.fy * 1.7 / z
    trk = Track(1, BBox(u - h / 4, v - h, u + h / 4, v), 0, "person", 0.9, age=5, hits=5)
    return RangedObject(track=trk, distance_m=z)


def test_corridor_bends_with_the_lane():
    cam = kitti_camera()
    a = 0.005  # right-hand bend: path is 4.5 m to the right at 30 m
    bend = LaneEstimate(LaneLine(a, 0, -1.75, 0.8), LaneLine(a, 0, 1.75, 0.8), 6.0, 40.0)
    ahead, on_bend = obj_at(cam, 0.0, 30.0), obj_at(cam, 4.5, 30.0)
    pol = DecisionPolicy()

    pol.mark_in_path([ahead, on_bend], image_width=W, camera=cam)
    assert ahead.in_path and not on_bend.in_path  # straight corridor: wrong on a bend

    pol.mark_in_path([ahead, on_bend], image_width=W, camera=cam, lanes=bend)
    assert not ahead.in_path and on_bend.in_path  # lane corridor follows the road


def test_corridor_keeps_our_offset_in_the_lane():
    # Car sits 1 m right of the lane centre. The path continues 1 m right of centre, so it is straight here.
    cam = kitti_camera()
    off_centre = lane(-2.75, 0.75)
    ahead = obj_at(cam, 0.0, 20.0)
    DecisionPolicy().mark_in_path([ahead], image_width=W, camera=cam, lanes=off_centre)
    assert ahead.in_path


# ---------------------------------------------------------------- overlay


@pytest.mark.parametrize("lanes", [None, lane(-1.75, 1.75), lane(-1.75, 1.75, conf=0.0)])
def test_overlay_draws_path_with_and_without_lanes(lanes):
    from sado.viz.overlay import draw

    cam = kitti_camera()
    out = PerceptionOutput(0, 0.0, 0.01, [], HazardLevel.CLEAR, Action.CRUISE, lanes=lanes)
    img = np.full((H, W, 3), 90, np.uint8)
    drawn = draw(img, out, camera=cam)
    u, v = cam.project_ground(0.0, 8.0)
    assert not np.array_equal(drawn[int(v), int(u)], img[int(v), int(u)])  # the path covers the road ahead
    assert math.isfinite(float(drawn.mean()))


# ---------------------------------------------------------------- learned detector


def ground_mask(cam: CameraModel, inside) -> np.ndarray:
    """Bool image mask: True where the road point (x, z) under the pixel satisfies inside(x, z)."""
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    below = v > cam.cy + 1
    z = np.where(below, cam.fy * cam.height_m / np.maximum(v - cam.cy, 1e-6), 1e6)
    x = (u - cam.cx) / cam.fx * z
    return below & inside(x, z)


class FakeSegmenter:
    """Stands in for a network: returns fixed (road, lanes) masks."""

    def __init__(self, road: np.ndarray, lanes: np.ndarray) -> None:
        self.road, self.lanes = road, lanes

    def segment(self, image):
        return self.road, self.lanes


def learned(cam, road_inside, lane_inside):
    from sado.lanes.learned import LearnedLaneDetector

    seg = FakeSegmenter(ground_mask(cam, road_inside), ground_mask(cam, lane_inside))
    return LearnedLaneDetector(cam, seg)


def test_learned_lane_lines_are_measured():
    cam = kitti_camera()
    det = learned(
        cam,
        lambda x, z: np.abs(x) < 6.0,
        lambda x, z: (np.abs(x + 1.7) < 0.1) | (np.abs(x - 1.8) < 0.1),
    )
    lane = det.detect(np.zeros((H, W, 3), np.uint8))
    assert lane is not None
    assert lane.left.c == pytest.approx(-1.7, abs=0.1)
    assert lane.right.c == pytest.approx(1.8, abs=0.1)


def test_road_edge_bounds_the_lane_where_there_is_no_paint():
    # paint on the left only; on the right the road simply ends (a kerb) at x = +1.9
    cam = kitti_camera()
    det = learned(cam, lambda x, z: (x > -5.0) & (x < 1.9), lambda x, z: np.abs(x + 1.6) < 0.1)
    lane = det.detect(np.zeros((H, W, 3), np.uint8))
    assert lane is not None
    assert lane.right.confidence > 0  # measured from the road edge, not inferred from a width guess
    assert lane.right.c == pytest.approx(1.9, abs=0.15)


def test_paint_off_the_road_is_ignored():
    # The road ends at x = +1.0 (a narrow 2.6 m lane). Paint 0.9 m beyond it, on the pavement,
    # would make a "perfect" 3.5 m lane, so pair scoring would pick it, if it were allowed.
    cam = kitti_camera()
    det = learned(
        cam,
        lambda x, z: (x > -5.0) & (x < 1.0),
        lambda x, z: (np.abs(x + 1.6) < 0.1) | (np.abs(x - 1.9) < 0.1),
    )
    lane = det.detect(np.zeros((H, W, 3), np.uint8))
    assert lane is not None
    assert lane.right.c == pytest.approx(1.0, abs=0.15)  # the road edge, not the pavement paint


@pytest.mark.parametrize("fit", ["pad", "stretch"])
def test_segmenter_input_shape(fit):
    from sado.lanes.segmenters import RoadSegmenter

    class Probe(RoadSegmenter):
        def _forward(self, x):
            raise NotImplementedError

    net_in, (y0, y1, x0, x1) = Probe(fit=fit, width=640)._prepare(np.zeros((375, 1242, 3), np.uint8))
    assert net_in.shape[:2] == (1, 3)
    assert net_in.shape[2] % 32 == 0 and net_in.shape[3] == 640
    expected_h = round(640 * 375 / 1242) if fit == "pad" else 360  # pad keeps KITTI's shape, stretch makes 16:9
    assert y1 - y0 == expected_h and (x0, x1) == (0, 640)


def test_real_twinlite_finds_the_lane_on_kitti_road():
    """Needs downloaded weights and KITTI Road data, so it is skipped on a fresh checkout."""
    from sado.paths import KITTI_ROAD, MODELS

    weights = MODELS / "twinlitenetplus" / "large.pth"
    image_path = KITTI_ROAD / "image_2" / "um_000000.png"
    if not (weights.exists() and image_path.exists()):
        pytest.skip("needs data/models/twinlitenetplus and data/datasets/kitti_road")
    import cv2

    from sado.lanes.learned import build_lane_detector

    image = cv2.imread(str(image_path))
    cam = CameraModel(fx=721.5, fy=721.5, cx=609.6, cy=172.9, width=image.shape[1], height=image.shape[0],
                      height_m=1.6, pitch_deg=-0.64)
    lane = build_lane_detector("twinlite", cam).detect(image)
    assert lane is not None
    assert 2.3 <= lane.width_at(10.0) <= 4.8


def test_hybrid_keeps_curved_paint_the_network_missed():
    # KITTI 0028 frame 32 (EXPERIMENTS.md L19): the network sees the road but not its lines.
    # TwinLiteNet+ alone then has only road edges; the hybrid also sees the bright paint.
    from sado.lanes.learned import HybridLaneDetector, LearnedLaneDetector

    cam = kitti_camera()
    bend = 0.004  # x = a z^2, a gentle right-hand curve
    img = road_image(cam, [lambda z: -1.75 + bend * z * z, lambda z: 1.75 + bend * z * z])
    seg = FakeSegmenter(ground_mask(cam, lambda x, z: np.abs(x - bend * z * z) < 3.0), np.zeros((H, W), bool))

    lane = HybridLaneDetector(cam, seg).detect(img)
    assert lane is not None
    assert lane.left.c == pytest.approx(-1.75, abs=0.1)
    assert lane.right.c == pytest.approx(1.75, abs=0.1)
    assert lane.left.a == pytest.approx(bend, abs=0.0015)

    only_net = LearnedLaneDetector(cam, seg).detect(img)
    assert only_net is None or abs(only_net.left.c + 1.75) > 0.5  # no paint seen: it cannot find these lines


def test_hybrid_prefers_paint_over_a_road_edge():
    # A dashed right line at +1.75 (confidence about 0.6) and the road edge (a kerb) just outside
    # it at +1.85 (confidence 1.0). At full weight the edge wins the pair score; at half weight
    # the painted line wins, which is what the hybrid is for.
    from sado.lanes.learned import HybridLaneDetector

    cam = kitti_camera()
    img = np.maximum(road_image(cam, [straight(-1.75)], seed=1),
                     road_image(cam, [straight(1.75)], dash=(2, 7), seed=1))
    seg = FakeSegmenter(ground_mask(cam, lambda x, z: (x > -6.0) & (x < 1.85)), np.zeros((H, W), bool))
    lane = HybridLaneDetector(cam, seg).detect(img)
    assert lane is not None
    assert lane.right.c == pytest.approx(1.75, abs=0.05)
    full = HybridLaneDetector(cam, seg, edge_weight=1.0).detect(img)
    assert full is not None and full.right.c == pytest.approx(1.88, abs=0.05)

"""End-to-end and policy tests using a scripted detector.

A stub detector lets us drive the whole pipeline with an analytically known
scene, so we can assert on *when* the system brakes rather than merely that it
runs. This is the closest thing to a ground-truth test we can have before real
labelled footage exists, and it is the harness the real evaluation will reuse.
"""

from __future__ import annotations

import numpy as np
import pytest

from sado.decide.policy import DecisionPolicy, PolicyConfig
from sado.depth.camera import CameraModel
from sado.detect.base import Detector, DetectorConfig
from sado.core.pipeline import build_pipeline
from sado.core.types import Action, BBox, Detection, Frame, HazardLevel, RangedObject, Track

W, H, FPS = 1280, 720, 30.0
PERSON_H = 1.70


def make_camera() -> CameraModel:
    return CameraModel.from_fov(W, H, hfov_deg=60.0, height_m=1.25, pitch_deg=0.0)


class ScriptedDetector(Detector):
    """Emits boxes from a per-frame script instead of running a network."""

    def __init__(self, script: list[list[Detection]]) -> None:
        super().__init__(DetectorConfig(device="cpu"))
        self.script = script
        self.i = 0

    @property
    def class_names(self) -> dict[int, str]:
        return {0: "person", 2: "car"}

    def detect(self, image: np.ndarray) -> list[Detection]:
        out = self.script[self.i] if self.i < len(self.script) else []
        self.i += 1
        return out


def person_det(cam: CameraModel, z: float, lateral_m: float = 0.0) -> Detection:
    """Exact projection of a person at range z and lateral offset."""
    v2 = cam.cy + cam.fy * cam.height_m / z
    v1 = v2 - cam.fy * PERSON_H / z
    u = cam.cx + cam.fx * lateral_m / z
    half_w = (cam.fx * 0.45 / z) / 2.0
    return Detection(
        bbox=BBox(u - half_w, v1, u + half_w, v2),
        class_id=0,
        class_name="person",
        confidence=0.92,
    )


def approach_script(cam, z0, speed, n, lateral_m=0.0) -> list[list[Detection]]:
    script = []
    for i in range(n):
        z = z0 - speed * (i / FPS)
        script.append([person_det(cam, z, lateral_m)] if z > 1.0 else [])
    return script


def run_script(script, *, policy_cfg=None, camera=None):
    cam = camera or make_camera()
    pipeline = build_pipeline(
        source_width=W,
        source_height=H,
        detector=ScriptedDetector(script),
        camera=cam,
        policy_cfg=policy_cfg,
        lanes=False,  # blank images: no road to find
    )
    blank = np.zeros((H, W, 3), dtype=np.uint8)
    outs = []
    for i in range(len(script)):
        outs.append(pipeline.process(Frame(index=i, t_capture=i / FPS, image=blank)))
    return outs


# ------------------------------------------------------------------- basics


def test_empty_scene_is_clear_and_cruises():
    outs = run_script([[] for _ in range(20)])
    assert all(o.hazard is HazardLevel.CLEAR for o in outs)
    assert all(o.action is Action.CRUISE for o in outs)


def test_pipeline_populates_latency_and_stages():
    outs = run_script(approach_script(make_camera(), 30.0, 8.0, 10))
    assert outs[-1].stage_ms["total"] > 0
    assert set(outs[-1].stage_ms) >= {"detect", "track", "range", "total"}
    assert outs[-1].latency_ms >= 0


def test_output_is_json_serialisable():
    import json

    outs = run_script(approach_script(make_camera(), 25.0, 6.0, 30))
    payload = json.dumps(outs[-1].to_json_dict())
    assert "hazard" in payload and "objects" in payload


# ----------------------------------------------------------------- braking


def test_approaching_pedestrian_eventually_triggers_stop():
    outs = run_script(approach_script(make_camera(), 30.0, 8.0, 100))
    assert any(o.action is Action.STOP for o in outs), "should have braked"


def test_brake_fires_before_impact_with_margin():
    """The whole point of the system: stop before you hit the thing."""
    cam = make_camera()
    speed, z0 = 8.0, 30.0
    outs = run_script(approach_script(cam, z0, speed, 110))

    first_stop = next((o for o in outs if o.action is Action.STOP), None)
    assert first_stop is not None
    z_at_stop = z0 - speed * first_stop.t_capture
    time_remaining = z_at_stop / speed
    # The vulnerable-road-user brake threshold is 2.2s; allow for the
    # confirmation frames on top.
    assert 1.2 < time_remaining < 3.0, f"braked with {time_remaining:.2f}s left"


def test_escalation_order_is_monotonic():
    """The system should pass through caution on its way to braking, never
    jump from clear straight to an emergency stop on a smooth approach."""
    outs = run_script(approach_script(make_camera(), 35.0, 7.0, 120))
    seq = [o.hazard for o in outs]
    first_caution = next((i for i, x in enumerate(seq) if x is HazardLevel.CAUTION), None)
    first_brake = next((i for i, x in enumerate(seq) if x is HazardLevel.BRAKE), None)
    assert first_caution is not None and first_brake is not None
    assert first_caution < first_brake


def test_stationary_distant_pedestrian_does_not_brake():
    """A person standing 25m away is not an emergency."""
    cam = make_camera()
    script = [[person_det(cam, 25.0)] for _ in range(60)]
    outs = run_script(script)
    assert not any(o.action is Action.STOP for o in outs)


def test_pedestrian_far_to_the_side_is_not_in_path():
    """False braking on off-path objects is what makes these systems useless."""
    cam = make_camera()
    outs = run_script(approach_script(cam, 25.0, 8.0, 80, lateral_m=4.0))
    assert not any(o.action is Action.STOP for o in outs)
    # ...but it must still be tracked and reported.
    assert any(o.objects for o in outs)


def test_same_pedestrian_in_path_does_brake():
    """Control for the previous test: identical approach, but head-on."""
    cam = make_camera()
    outs = run_script(approach_script(cam, 25.0, 8.0, 80, lateral_m=0.0))
    assert any(o.action is Action.STOP for o in outs)


# ------------------------------------------------------------- policy units


def _ranged(ttc=None, dist=None, name="person", tid=1, in_path=True) -> RangedObject:
    o = RangedObject(
        track=Track(track_id=tid, bbox=BBox(600, 300, 680, 500), class_id=0,
                    class_name=name, confidence=0.9)
    )
    o.ttc_s = ttc
    o.distance_m = dist
    o.in_path = in_path
    return o


def test_vulnerable_road_users_get_a_longer_brake_threshold():
    pol_a, pol_b = DecisionPolicy(), DecisionPolicy()
    ttc = 2.0  # between the car threshold (1.6) and the person one (2.2)
    for i in range(5):
        ha, *_ = pol_a.decide([_ranged(ttc=ttc, name="person")], t_capture=i / FPS, image_width=W)
        hb, *_ = pol_b.decide([_ranged(ttc=ttc, name="car")], t_capture=i / FPS, image_width=W)
    assert ha is HazardLevel.BRAKE
    assert hb is not HazardLevel.BRAKE


def test_single_frame_spike_does_not_trigger_a_brake():
    """One noisy frame must not slam the brakes."""
    pol = DecisionPolicy(PolicyConfig(brake_confirm_frames=3))
    for i in range(6):
        pol.decide([_ranged(ttc=10.0)], t_capture=i / FPS, image_width=W)
    hazard, action, *_ = pol.decide([_ranged(ttc=0.3)], t_capture=6 / FPS, image_width=W)
    assert action is not Action.STOP


def test_brake_is_held_through_a_brief_dropout():
    """Hysteresis: the detector losing the object for a frame must not
    immediately release the brake."""
    pol = DecisionPolicy(PolicyConfig(brake_confirm_frames=2, release_hold_frames=6))
    for i in range(5):
        pol.decide([_ranged(ttc=0.8)], t_capture=i / FPS, image_width=W)
    # Object vanishes.
    hazard, action, *_ = pol.decide([], t_capture=5 / FPS, image_width=W)
    assert action is Action.STOP


def test_brake_releases_after_sustained_clear():
    pol = DecisionPolicy(PolicyConfig(brake_confirm_frames=2, release_hold_frames=4))
    for i in range(5):
        pol.decide([_ranged(ttc=0.8)], t_capture=i / FPS, image_width=W)
    last = None
    for i in range(5, 20):
        last = pol.decide([], t_capture=i / FPS, image_width=W)
    assert last[1] is Action.CRUISE


def test_sensor_gap_fails_safe_to_stop():
    """A dropped feed is not evidence of a clear road."""
    pol = DecisionPolicy(PolicyConfig(max_frame_gap_s=0.2))
    pol.decide([], t_capture=0.0, image_width=W)
    hazard, action, reason, _ = pol.decide([], t_capture=1.0, image_width=W)
    assert hazard is HazardLevel.UNKNOWN
    assert action is Action.STOP
    assert "gap" in reason


def test_dead_feed_stops_by_timer_without_any_frame():
    """A feed that dies sends no frame, so only the timer can stop the car."""
    pol = DecisionPolicy()
    assert pol.decide([], t_capture=0.0, image_width=W)[1] is Action.CRUISE
    assert pol.tick(0.5) is None
    out = pol.tick(0.55)
    assert out.hazard is HazardLevel.UNKNOWN
    assert out.action is Action.STOP
    assert "gap" in out.reason
    assert pol.tick(10.0).action is Action.STOP


def test_feed_that_never_starts_stops_by_timer():
    pol = DecisionPolicy()
    assert pol.tick(0.05) is None
    assert pol.tick(0.55) is None
    assert pol.tick(0.60).action is Action.STOP


def test_stop_is_held_for_8_clear_frames_after_video_returns():
    """A returning feed must not release the car on its first clear frame."""
    for use_timer in (True, False):
        pol = DecisionPolicy()
        pol.decide([], t_capture=0.0, image_width=W)
        if use_timer:
            assert pol.tick(0.6).action is Action.STOP
        actions = [pol.decide([], t_capture=1.0 + i / FPS, image_width=W)[1] for i in range(8)]
        assert actions == [Action.STOP] * 7 + [Action.CRUISE]


def test_stationary_object_very_close_brakes_without_any_ttc():
    """The distance floor must catch an obstacle that generates no TTC."""
    pol = DecisionPolicy()
    for i in range(4):
        hazard, action, *_ = pol.decide(
            [_ranged(ttc=None, dist=1.5)], t_capture=i / FPS, image_width=W
        )
    assert action is Action.STOP


def test_most_urgent_object_is_selected_as_primary():
    pol = DecisionPolicy()
    objs = [_ranged(ttc=5.0, tid=1), _ranged(ttc=1.2, tid=2), _ranged(ttc=8.0, tid=3)]
    for i in range(4):
        *_, primary = pol.decide(objs, t_capture=i / FPS, image_width=W)
    assert primary.track.track_id == 2


def test_traffic_light_is_never_a_collision_hazard():
    """The vehicle drives UNDER an overhead traffic light.

    Its box grows on approach exactly like a real obstacle, so the geometry
    alone cannot tell them apart. On the first real-footage run this produced
    the only brake in 340 frames, and it was wrong.
    """
    pol = DecisionPolicy()
    light = _ranged(ttc=0.5, dist=8.0, name="traffic light")
    for i in range(10):
        pol.mark_in_path([light], image_width=W)
        hazard, action, *_ = pol.decide([light], t_capture=i / FPS, image_width=W)
    assert light.in_path is False
    assert action is not Action.STOP


def test_stop_sign_is_never_a_collision_hazard():
    pol = DecisionPolicy()
    sign = _ranged(ttc=0.4, dist=6.0, name="stop sign")
    for i in range(10):
        pol.mark_in_path([sign], image_width=W)
        hazard, action, *_ = pol.decide([sign], t_capture=i / FPS, image_width=W)
    assert action is not Action.STOP


def test_pedestrian_with_identical_numbers_does_brake():
    """Control for the two tests above: same geometry, a real hazard."""
    pol = DecisionPolicy()
    for i in range(10):
        ped = _ranged(ttc=0.5, dist=8.0, name="person")
        pol.mark_in_path([ped], image_width=W)
        hazard, action, *_ = pol.decide([ped], t_capture=i / FPS, image_width=W)
    assert action is Action.STOP

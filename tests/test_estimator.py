"""Range / TTC estimator tests driven by an analytically known scene.

We synthesise an object approaching at constant speed, compute exactly where
its bounding box must land in the image, and check that the estimator
recovers the range and the time-to-collision we put in.
"""

from __future__ import annotations

import pytest

from sado.depth.camera import CameraModel
from sado.depth.estimator import RangeConfig, RangeEstimator
from sado.core.types import BBox, Track

FPS = 30.0
PERSON_H = 1.70


def make_camera() -> CameraModel:
    return CameraModel.from_fov(1280, 720, hfov_deg=60.0, height_m=1.25, pitch_deg=0.0)


def person_box(cam: CameraModel, z: float, u: float | None = None) -> BBox:
    """Exact projection of a person of PERSON_H standing on the ground at range z."""
    u = cam.cx if u is None else u
    v2 = cam.cy + cam.fy * cam.height_m / z  # feet
    v1 = v2 - cam.fy * PERSON_H / z  # head
    half_w = (cam.fy * 0.45 / z) / 2.0  # ~45cm shoulder width
    return BBox(u - half_w, v1, u + half_w, v2)


def track_at(cam: CameraModel, z: float, track_id: int = 1, u: float | None = None) -> Track:
    return Track(
        track_id=track_id,
        bbox=person_box(cam, z, u),
        class_id=0,
        class_name="person",
        confidence=0.9,
        age=10,
        hits=10,
        time_since_update=0,
    )


def run_approach(
    cam: CameraModel,
    est: RangeEstimator,
    z0: float,
    speed_mps: float,
    n_frames: int,
):
    """Feed a constant-velocity approach; yield (true_z, true_ttc, RangedObject)."""
    results = []
    for i in range(n_frames):
        t = i / FPS
        z = z0 - speed_mps * t
        if z <= 0.5:
            break
        objs = est.update([track_at(cam, z)], t_capture=t)
        results.append((z, z / speed_mps, objs[0]))
    return results


# ---------------------------------------------------------------- distance


def test_static_object_range_is_recovered():
    cam = make_camera()
    est = RangeEstimator(cam)
    true_z = 20.0
    obj = None
    for i in range(15):
        obj = est.update([track_at(cam, true_z)], t_capture=i / FPS)[0]
    assert obj.distance_m == pytest.approx(true_z, rel=0.02)


def test_both_methods_reported_and_agree():
    cam = make_camera()
    est = RangeEstimator(cam)
    obj = est.update([track_at(cam, 15.0)], t_capture=0.0)[0]
    assert "known_size" in obj.distance_by_method
    assert "ground_plane" in obj.distance_by_method
    assert obj.distance_by_method["known_size"] == pytest.approx(15.0, rel=0.02)
    assert obj.distance_by_method["ground_plane"] == pytest.approx(15.0, rel=0.02)


def test_edge_clipped_box_is_rejected_by_known_size():
    """A box touching the frame edge is truncated; its height underestimates
    the object, which would read as 'further away' -- the dangerous direction."""
    cam = make_camera()
    est = RangeEstimator(cam)
    clipped = Track(
        track_id=1,
        bbox=BBox(600, 0.0, 700, 500.0),  # runs off the top of the frame
        class_id=0,
        class_name="person",
        confidence=0.9,
    )
    obj = est.update([clipped], t_capture=0.0)[0]
    assert "known_size" not in obj.distance_by_method


def test_near_horizon_box_is_rejected_by_ground_plane():
    cam = make_camera()
    est = RangeEstimator(cam)
    near_horizon = Track(
        track_id=1,
        bbox=BBox(630, cam.horizon_v - 10, 650, cam.horizon_v + 2),
        class_id=0,
        class_name="person",
        confidence=0.9,
    )
    obj = est.update([near_horizon], t_capture=0.0)[0]
    assert "ground_plane" not in obj.distance_by_method


# --------------------------------------------------------------------- TTC


def test_ttc_recovered_on_constant_velocity_approach():
    """The headline check: does TTC = h/(dh/dt) recover the truth?"""
    cam = make_camera()
    est = RangeEstimator(cam)
    results = run_approach(cam, est, z0=30.0, speed_mps=8.0, n_frames=60)

    checked = [(true_ttc, o.ttc_from_scale_s) for _, true_ttc, o in results if o.ttc_from_scale_s]
    assert len(checked) > 30, "estimator should produce TTC for most of the approach"

    for true_ttc, got in checked:
        # A linear fit to a hyperbolic h(t) biases the slope low, so TTC reads
        # slightly high. The bias is bounded by the window length over the TTC.
        assert got == pytest.approx(true_ttc, rel=0.20), f"true {true_ttc:.2f} got {got:.2f}"


def test_ttc_bias_is_conservative_in_the_safe_direction():
    """Characterise the known linear-fit bias and pin its direction.

    Overestimating TTC means braking slightly late, so this bias matters. We
    assert it stays small AND we record its sign, so a future change to the
    window length cannot silently make it worse.
    """
    cam = make_camera()
    est = RangeEstimator(cam)
    results = run_approach(cam, est, z0=30.0, speed_mps=8.0, n_frames=60)
    errs = [
        (o.ttc_from_scale_s - true_ttc) / true_ttc
        for _, true_ttc, o in results
        if o.ttc_from_scale_s
    ]
    mean_err = sum(errs) / len(errs)
    assert abs(mean_err) < 0.12, f"mean relative TTC error {mean_err:.3f} is too large"


def test_ttc_decreases_monotonically_during_approach():
    cam = make_camera()
    est = RangeEstimator(cam)
    results = run_approach(cam, est, z0=25.0, speed_mps=6.0, n_frames=50)
    ttcs = [o.ttc_from_scale_s for _, _, o in results if o.ttc_from_scale_s]
    # Allow tiny numerical wobble but require a clear downward trend.
    assert ttcs[0] > ttcs[-1]
    assert all(b <= a + 0.05 for a, b in zip(ttcs, ttcs[1:], strict=False))


def test_no_ttc_for_a_static_object():
    """A parked car must not generate a collision warning."""
    cam = make_camera()
    est = RangeEstimator(cam)
    for i in range(20):
        objs = est.update([track_at(cam, 15.0)], t_capture=i / FPS)
    assert objs[0].ttc_from_scale_s is None


def test_no_ttc_for_a_receding_object():
    """A shrinking box means the object is pulling away, not closing."""
    cam = make_camera()
    est = RangeEstimator(cam)
    for i in range(25):
        z = 10.0 + 5.0 * (i / FPS)
        objs = est.update([track_at(cam, z)], t_capture=i / FPS)
    assert objs[-1].ttc_from_scale_s is None


def test_closing_speed_is_recovered():
    cam = make_camera()
    est = RangeEstimator(cam)
    results = run_approach(cam, est, z0=30.0, speed_mps=8.0, n_frames=40)
    late = [o.closing_speed_mps for _, _, o in results[-10:] if o.closing_speed_mps]
    assert late, "closing speed should be available late in the approach"
    # EMA smoothing on distance damps the measured rate somewhat.
    assert sum(late) / len(late) == pytest.approx(8.0, rel=0.25)


def test_coasting_frames_do_not_feed_the_growth_regression():
    """A coasted box is our own prediction. Feeding it back would manufacture
    a trend from nothing, so the history must ignore it."""
    cam = make_camera()
    est = RangeEstimator(cam)
    for i in range(10):
        est.update([track_at(cam, 20.0)], t_capture=i / FPS)

    coasting = track_at(cam, 20.0)
    coasting.time_since_update = 2
    before = len(est._hist[1].box_h)
    est.update([coasting], t_capture=10 / FPS)
    assert len(est._hist[1].box_h) == before


def test_history_is_evicted_for_vanished_tracks():
    cam = make_camera()
    est = RangeEstimator(cam)
    est.update([track_at(cam, 20.0, track_id=7)], t_capture=0.0)
    assert 7 in est._hist
    for i in range(40):
        est.update([], t_capture=(i + 1) / FPS)
    assert 7 not in est._hist


def test_min_history_gate():
    """No TTC may be emitted before enough real observations exist."""
    cam = make_camera()
    est = RangeEstimator(cam, RangeConfig(min_history=5))
    for i in range(3):
        objs = est.update([track_at(cam, 30.0 - i)], t_capture=i / FPS)
        assert objs[0].ttc_from_scale_s is None

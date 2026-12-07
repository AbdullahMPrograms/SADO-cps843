"""Geometry tests.

These are worth writing carefully: a sign error or a swapped axis in the
camera model yields distances that look entirely plausible and are wrong, and
nothing downstream can detect that.
"""

from __future__ import annotations

import math

import pytest

from sado.depth.camera import CameraModel


def test_from_fov_focal_length():
    # 90 degree HFOV on a 1280px-wide image: fx = (W/2)/tan(45deg) = W/2.
    cam = CameraModel.from_fov(1280, 720, hfov_deg=90.0)
    assert cam.fx == pytest.approx(640.0)
    assert cam.fy == pytest.approx(640.0)
    assert cam.cx == pytest.approx(640.0)
    assert cam.cy == pytest.approx(360.0)


def test_known_size_range_is_inverse_in_pixel_height():
    cam = CameraModel.from_fov(1280, 720, hfov_deg=60.0)
    # Z = fy * H / h
    h_px = 100.0
    z = cam.distance_from_height(h_px, 1.70)
    assert z == pytest.approx(cam.fy * 1.70 / h_px)

    # Halving the pixel height doubles the range.
    assert cam.distance_from_height(h_px / 2, 1.70) == pytest.approx(2 * z)


def test_known_size_range_rejects_degenerate_input():
    cam = CameraModel.from_fov(640, 480)
    assert cam.distance_from_height(0.0, 1.7) is None
    assert cam.distance_from_height(50.0, 0.0) is None


def test_horizon_is_image_centre_with_zero_pitch():
    cam = CameraModel.from_fov(1280, 720, hfov_deg=60.0, pitch_deg=0.0)
    assert cam.horizon_v == pytest.approx(cam.cy)


def test_pitching_down_raises_the_horizon_in_the_image():
    """Tilting the camera toward the road moves the horizon to a smaller row."""
    flat = CameraModel.from_fov(1280, 720, pitch_deg=0.0)
    tilted = CameraModel.from_fov(1280, 720, pitch_deg=10.0)
    assert tilted.horizon_v < flat.horizon_v


def test_ground_plane_range_zero_pitch_closed_form():
    """With zero pitch, Z = fy * camera_height / (v - cy)."""
    cam = CameraModel.from_fov(1280, 720, hfov_deg=60.0, height_m=1.25, pitch_deg=0.0)
    v = cam.cy + 120.0
    expected = cam.fy * cam.height_m / 120.0
    assert cam.distance_from_ground(cam.cx, v) == pytest.approx(expected, rel=1e-9)


def test_ground_plane_range_decreases_as_base_moves_down_the_image():
    cam = CameraModel.from_fov(1280, 720, height_m=1.25, pitch_deg=5.0)
    near = cam.distance_from_ground(640, 700)
    far = cam.distance_from_ground(640, 450)
    assert near is not None and far is not None
    assert near < far


def test_ground_plane_returns_none_at_or_above_horizon():
    cam = CameraModel.from_fov(1280, 720, pitch_deg=5.0)
    assert cam.distance_from_ground(640, cam.horizon_v) is None
    assert cam.distance_from_ground(640, cam.horizon_v - 20) is None


def test_ground_point_lateral_sign():
    """Right of the principal point must map to positive lateral offset."""
    cam = CameraModel.from_fov(1280, 720, height_m=1.25, pitch_deg=5.0)
    left = cam.ground_point(300, 650)
    right = cam.ground_point(980, 650)
    assert left is not None and right is not None
    assert left[0] < 0 < right[0]
    # Symmetric points about the centre have equal magnitude and equal range.
    assert left[0] == pytest.approx(-right[0])
    assert left[1] == pytest.approx(right[1])


def test_the_two_range_methods_agree_on_a_consistent_synthetic_scene():
    """Cross-validation: place an object at a known range and check that the
    size-based and ground-based estimators independently recover it.

    This is the test that catches a systematic error in either method, since
    they share no code path.
    """
    cam = CameraModel.from_fov(1280, 720, hfov_deg=60.0, height_m=1.25, pitch_deg=0.0)
    true_z = 18.0
    person_h = 1.70

    # Project a person standing on the ground at true_z, zero pitch:
    #   base row  v2 = cy + fy*camera_height/Z
    #   apex row  v1 = v2 - fy*person_height/Z
    v2 = cam.cy + cam.fy * cam.height_m / true_z
    v1 = v2 - cam.fy * person_h / true_z

    assert cam.distance_from_ground(cam.cx, v2) == pytest.approx(true_z, rel=1e-9)
    assert cam.distance_from_height(v2 - v1, person_h) == pytest.approx(true_z, rel=1e-9)


def test_scaled_intrinsics_preserve_geometry():
    """Resizing the image must not change the recovered distance."""
    cam = CameraModel.from_fov(1280, 720, hfov_deg=60.0, height_m=1.25)
    half = cam.scaled(640, 360)

    z_full = cam.distance_from_height(100.0, 1.70)
    z_half = half.distance_from_height(50.0, 1.70)  # same object, half the pixels
    assert z_full == pytest.approx(z_half)

    v_full = cam.cy + 120.0
    v_half = half.cy + 60.0
    assert cam.distance_from_ground(cam.cx, v_full) == pytest.approx(
        half.distance_from_ground(half.cx, v_half)
    )

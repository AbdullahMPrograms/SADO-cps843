"""Path ground truth (sado/eval/path_truth.py) on small fake KITTI drives with known geometry."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from sado.eval.path_truth import PathTruth

R_EARTH = 6378137.0
LAT0 = 49.0


def _rt(path: Path, r: np.ndarray, t=(0.0, 0.0, 0.0)) -> None:
    path.write_text("calib_time: test\nR: " + " ".join(map(str, r.ravel())) + "\nT: " + " ".join(map(str, t)) + "\n")


def fake_drive(tmp_path: Path, xy_yaw: list[tuple[float, float, float]], cam_yaw_deg: float = 0.0) -> Path:
    """Write calibration + oxts for a drive through local (east, north) metre positions with headings."""
    psi = math.radians(cam_yaw_deg)  # camera turned LEFT of the IMU forward axis by psi
    # camera axes (x right, y down, z forward) written in IMU axes (x forward, y left, z up)
    cam_in_imu = np.array([[math.sin(psi), 0.0, math.cos(psi)],
                           [-math.cos(psi), 0.0, math.sin(psi)],
                           [0.0, -1.0, 0.0]])
    _rt(tmp_path / "calib_imu_to_velo.txt", np.eye(3))
    _rt(tmp_path / "calib_velo_to_cam.txt", cam_in_imu.T)
    (tmp_path / "calib_cam_to_cam.txt").write_text("R_rect_00: " + " ".join(map(str, np.eye(3).ravel())) + "\n")

    seq = tmp_path / "drive_sync"
    (seq / "oxts" / "data").mkdir(parents=True)
    scale = math.cos(math.radians(LAT0))
    y0 = scale * R_EARTH * math.log(math.tan(math.radians(90.0 + LAT0) / 2.0))
    for i, (east, north, yaw) in enumerate(xy_yaw):
        lon = math.degrees(east / (scale * R_EARTH))
        lat = math.degrees(2.0 * math.atan(math.exp((y0 + north) / (scale * R_EARTH)))) - 90.0
        (seq / "oxts" / "data" / f"{i:010d}.txt").write_text(f"{lat:.12f} {lon:.12f} 100 0 0 {yaw:.12f}\n")
    return seq


def test_straight_drive_has_no_sideways_offset(tmp_path):
    yaw = 0.7  # any heading, not only east
    poses = [(i * math.cos(yaw), i * math.sin(yaw), yaw) for i in range(60)]
    t = PathTruth(fake_drive(tmp_path, poses))
    for got in t.lateral_at(0, (10.0, 20.0, 30.0)):
        assert got == pytest.approx(0.0, abs=0.01)


def test_left_curve_is_negative_and_has_circle_geometry(tmp_path):
    radius = 100.0
    # drive east, turning left (counter-clockwise) around a centre at (0, radius)
    poses = []
    for i in range(80):
        a = i / radius  # 1 m of arc per frame
        poses.append((radius * math.sin(a), radius - radius * math.cos(a), a))
    t = PathTruth(fake_drive(tmp_path, poses))
    for z, got in zip((10.0, 20.0, 30.0), t.lateral_at(0, (10.0, 20.0, 30.0))):
        expected = -(radius - math.sqrt(radius**2 - z**2))  # metres LEFT of the camera -> negative
        assert got == pytest.approx(expected, abs=0.02)


def test_camera_yaw_is_removed(tmp_path):
    # camera turned 1 deg left: a straight drive moves to the RIGHT in the camera's view
    poses = [(float(i), 0.0, 0.0) for i in range(60)]
    t = PathTruth(fake_drive(tmp_path, poses, cam_yaw_deg=1.0))
    assert t.cam_yaw == pytest.approx(math.radians(1.0), abs=1e-6)
    z = 30.0
    assert t.lateral_at(0, (z,))[0] == pytest.approx(z * math.tan(math.radians(1.0)), abs=0.01)


def test_end_of_drive_gives_none(tmp_path):
    poses = [(float(i), 0.0, 0.0) for i in range(25)]
    t = PathTruth(fake_drive(tmp_path, poses))
    assert t.lateral_at(0, (10.0, 30.0)) == [pytest.approx(0.0, abs=0.01), None]
    assert t.lateral_at(20, (10.0,)) == [None]


def test_stopped_car_gets_no_truth(tmp_path):
    # 30 frames stopped while the GPS drifts 1 cm/frame sideways, then a straight drive
    poses = [(0.0, 0.01 * i, 0.0) for i in range(30)] + [(float(i), 0.3, 0.0) for i in range(1, 60)]
    t = PathTruth(fake_drive(tmp_path, poses))
    assert t.lateral_at(5, (10.0,)) == [None]
    assert t.lateral_at(35, (10.0,))[0] == pytest.approx(0.0, abs=0.01)


def test_intersection_turn_gets_no_truth_but_a_road_curve_does(tmp_path):
    def arc(radius: float) -> list[tuple[float, float, float]]:
        return [(radius * math.sin(i / radius), radius - radius * math.cos(i / radius), i / radius) for i in range(60)]

    # radius 12 m: 30 m of driving turns the car 143 deg (a turn at a junction)
    assert PathTruth(fake_drive(tmp_path, arc(12.0))).lateral_at(0, (10.0,)) == [None]
    # radius 150 m: 30 m turns the car 11 deg (a normal road curve)
    curve_dir = tmp_path / "curve"
    curve_dir.mkdir()
    assert PathTruth(fake_drive(curve_dir, arc(150.0))).lateral_at(0, (10.0,))[0] is not None


def test_turn_after_a_straight_run_is_found(tmp_path):
    # 25 m straight, then a 12 m radius left turn. 30 m of TRAVEL is still nearly straight,
    # but the car is not yet 30 m ahead when it has turned 90 deg.
    poses = [(float(i), 0.0, 0.0) for i in range(25)]
    for k in range(1, 40):
        a = k / 12.0
        poses.append((24 + 12 * math.sin(a), 12 - 12 * math.cos(a), a))
    assert PathTruth(fake_drive(tmp_path, poses)).lateral_at(0, (10.0,)) == [None]

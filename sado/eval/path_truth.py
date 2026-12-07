"""Ground truth for the driving path: where the car really went next.

KITTI records the car's pose (GPS position + IMU orientation, "OXTS") in every
frame. For frame i, the car's FUTURE positions, expressed in frame i's camera
coordinates, are the path it actually drove. On a road where the driver stays
in the lane, that path follows the lane, so it can score the lane detector
with no hand labels.

    truth_x(i, z) = metres right (+) / left (-) of the camera at frame i,
                    at the moment the car had moved z metres forward.

Compare it with LaneEstimate.path_x_at(z), the path the brake policy uses.

Limits, stated for the report:
    * It is the driver's path, not the lane. A lane change or a turn at an
      intersection makes "follow the lane" disagree with the truth.
    * GPS/IMU noise is a few centimetres over 30 m (KITTI's RTK system).
    * While the car is stopped the GPS position still drifts (0.75 m sideways in the
      first 55 frames of drive 0101), so frames slower than MIN_SPEED_MPS get no truth.
    * At an intersection the driver turns and leaves the lane. Frames where the car turns
      more than MAX_TURN_DEG before it is TURN_HORIZON_M ahead get no truth. Road curves on our drives turn at most
      12.6 deg in 30 m; intersection turns (drive 0005) turn 20 - 75 deg.
    * A driver who is off-centre steers back toward the lane centre; a lane-following
      path keeps its offset. This adds error that no detector can remove (EXPERIMENTS.md P1).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

EARTH_RADIUS_M = 6378137.0
KITTI_FPS = 10.0
MIN_SPEED_MPS = 1.0  # slower than this, GPS drift is a large part of the "motion"
TURN_HORIZON_M = 30.0
MAX_TURN_DEG = 20.0  # more heading change than this over TURN_HORIZON_M = a turn, not a lane


def _read_rt(path: Path) -> np.ndarray:
    """KITTI 'R: ... T: ...' calibration file -> 4x4 transform."""
    vals = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            try:
                vals[k.strip()] = np.array([float(t) for t in v.split()])
            except ValueError:
                continue
    m = np.eye(4)
    m[:3, :3] = vals["R"].reshape(3, 3)
    m[:3, 3] = vals["T"]
    return m


def camera_in_imu(calib_dir: Path) -> tuple[np.ndarray, float]:
    """Camera position in the IMU frame (x forward, y left, z up, metres), and camera yaw (rad).

    The yaw is the small angle between where the camera looks and the IMU's forward axis.
    The images are RECTIFIED, so the camera frame is R_rect_00 @ (raw camera 0 frame).
    calib_velo_to_cam gives the raw frame only; R_rect_00 turns it by about 0.43 deg
    (raw yaw 0.487 deg, rectified 0.059 deg). Without it the truth bends 0.22 m
    to the right at 30 m (EXPERIMENTS.md P1).
    """
    imu_to_velo = _read_rt(calib_dir / "calib_imu_to_velo.txt")
    velo_to_cam = _read_rt(calib_dir / "calib_velo_to_cam.txt")
    rect = np.eye(4)
    for line in (calib_dir / "calib_cam_to_cam.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("R_rect_00:"):
            rect[:3, :3] = np.array([float(t) for t in line.split()[1:]]).reshape(3, 3)
    cam_to_imu = np.linalg.inv(rect @ velo_to_cam @ imu_to_velo)
    look = cam_to_imu[:3, 2]  # the camera's optical axis (camera z), written in IMU axes
    return cam_to_imu[:3, 3], math.atan2(look[1], look[0])


def load_poses(sequence_dir: Path) -> list[np.ndarray]:
    """One 4x4 IMU-to-world pose per frame (world = local metric map, z up)."""
    files = sorted((sequence_dir / "oxts" / "data").glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"no oxts data in {sequence_dir}; re-run scripts/setup/fetch_kitti.py")
    rows = [np.array([float(t) for t in f.read_text().split()[:6]]) for f in files]
    lat0 = rows[0][0]
    scale = math.cos(math.radians(lat0))  # Mercator scale for this latitude (KITTI devkit)
    poses = []
    for lat, lon, alt, roll, pitch, yaw in rows:
        x = scale * math.radians(lon) * EARTH_RADIUS_M
        y = scale * EARTH_RADIUS_M * math.log(math.tan(math.radians(90.0 + lat) / 2.0))
        cr, sr = math.cos(roll), math.sin(roll)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cy, sy = math.cos(yaw), math.sin(yaw)
        rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        pose = np.eye(4)
        pose[:3, :3] = rz @ ry @ rx
        pose[:3, 3] = (x, y, alt)
        poses.append(pose)
    return poses


class PathTruth:
    """Future camera path for every frame of one KITTI drive."""

    def __init__(self, sequence_dir: Path) -> None:
        sequence_dir = Path(sequence_dir)
        self.poses = load_poses(sequence_dir)
        cam, self.cam_yaw = camera_in_imu(sequence_dir.parent)
        # camera position in the world, frame by frame
        self.cam_world = np.array([p[:3, :3] @ cam + p[:3, 3] for p in self.poses])
        step = np.linalg.norm(np.diff(self.cam_world, axis=0), axis=1)
        self.speed_mps = np.append(step, step[-1:]) * KITTI_FPS
        self.yaw = np.array([math.atan2(p[1, 0], p[0, 0]) for p in self.poses])

    def _ahead(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """Future camera positions (forward, left) in metres, along the camera heading at frame i."""
        r = self.poses[i][:3, :3]
        d = (self.cam_world[i:] - self.cam_world[i]) @ r  # in frame i's IMU axes: x forward, y left
        c, s = math.cos(self.cam_yaw), math.sin(self.cam_yaw)  # turn to the camera's heading
        return c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]

    def is_turn(self, i: int) -> bool:
        """True when the car turns more than MAX_TURN_DEG before it is TURN_HORIZON_M ahead.

        Measured up to FORWARD distance, not distance travelled: in a turn the car travels
        much more than 30 m before it is 30 m ahead of where it was.
        """
        fwd, _ = self._ahead(i)
        past = np.flatnonzero(fwd >= TURN_HORIZON_M)
        j = i + (int(past[0]) if past.size else len(fwd) - 1)
        turned = np.remainder(self.yaw[i:j + 1] - self.yaw[i] + math.pi, 2 * math.pi) - math.pi
        return bool(np.degrees(np.abs(turned)).max() > MAX_TURN_DEG)

    def __len__(self) -> int:
        return len(self.poses)

    def lateral_at(self, i: int, distances: tuple[float, ...]) -> list[float | None]:
        """Truth x (metres right of the camera at frame i) after driving each distance forward.

        None when the drive ends before the car has gone that far, the car is (nearly)
        stopped, or the car turns at an intersection.
        """
        if self.speed_mps[i] < MIN_SPEED_MPS or self.is_turn(i):
            return [None] * len(distances)
        fwd, left = self._ahead(i)
        out: list[float | None] = []
        for z in distances:
            past = np.flatnonzero(fwd >= z)
            if past.size == 0:
                out.append(None)
                continue
            k = past[0]
            if k == 0:
                out.append(0.0)
                continue
            # interpolate between the last pose before z and the first one after it
            t = (z - fwd[k - 1]) / max(fwd[k] - fwd[k - 1], 1e-9)
            out.append(-float(left[k - 1] + t * (left[k] - left[k - 1])))  # camera x is positive to the RIGHT
        return out

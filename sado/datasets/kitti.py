"""KITTI raw dataset adapter.

KITTI gives SADO three things the synthetic clips cannot.

1. Real dashcam images, with motion blur, real lighting and real clutter.
2. Real camera calibration, which replaces the guessed field of view. Guessed
   intrinsics put tens of percent of error into every metric distance.
3. Real 3D object labels, so range error can be measured on real footage.

Licence: KITTI is CC BY-NC-SA 3.0, non-commercial. Cite Geiger et al.,
"Vision meets Robotics: The KITTI Dataset", IJRR 2013.

Layout produced by `scripts/setup/fetch_kitti.py`:

    data/datasets/kitti/2011_09_26/
        calib_cam_to_cam.txt
        calib_velo_to_cam.txt
        2011_09_26_drive_0005_sync/
            image_02/data/0000000000.png
            image_02/timestamps.txt
            tracklet_labels.xml
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from sado.core.types import Frame
from sado.depth.camera import CameraModel
from sado.paths import KITTI
from sado.sources.base import FrameSource, SourceInfo

# KITTI label names mapped onto the COCO names SADO's detector produces.
KITTI_TO_COCO: dict[str, str] = {
    "Car": "car",
    "Van": "car",
    "Truck": "truck",
    "Pedestrian": "person",
    "Person (sitting)": "person",
    "Cyclist": "bicycle",
    "Tram": "train",
}


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------


def _parse_calib_file(path: Path) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        try:
            out[key.strip()] = np.array([float(v) for v in value.split()])
        except ValueError:
            continue  # calib_time and similar text fields
    return out


def load_camera(
    calib_dir: Path,
    *,
    cam: str = "02",
    camera_height_m: float = 1.65,
    pitch_deg: float = 0.0,
) -> CameraModel:
    """Build a CameraModel from KITTI's rectified projection matrix.

    KITTI's `P_rect_0x` is a 3x4 projection matrix for the rectified image.
    Its first two diagonal entries are the focal lengths in pixels and the
    third column holds the principal point. These are measured values, not the
    field-of-view guess used on unlabelled footage.

    Args:
        calib_dir: directory holding `calib_cam_to_cam.txt`.
        cam: KITTI camera id. "02" is the left colour camera.
        camera_height_m: height of the camera above the road. KITTI's sensor
            setup places the cameras about 1.65 m up. The dataset does not
            state this per frame, so it stays a parameter.
        pitch_deg: downward tilt. KITTI's cameras are near horizontal.

    Returns:
        A CameraModel with real intrinsics.
    """
    calib = _parse_calib_file(calib_dir / "calib_cam_to_cam.txt")

    key = f"P_rect_{cam}"
    if key not in calib:
        raise KeyError(f"{key} not found in calib_cam_to_cam.txt")
    p = calib[key].reshape(3, 4)

    size_key = f"S_rect_{cam}"
    if size_key in calib:
        width, height = (int(round(v)) for v in calib[size_key])
    else:
        width, height = 1242, 375

    return CameraModel(
        fx=float(p[0, 0]),
        fy=float(p[1, 1]),
        cx=float(p[0, 2]),
        cy=float(p[1, 2]),
        width=width,
        height=height,
        height_m=camera_height_m,
        pitch_deg=pitch_deg,
    )


# ---------------------------------------------------------------------------
# Frame source
# ---------------------------------------------------------------------------


class KittiSequenceSource(FrameSource):
    """Reads a KITTI raw drive as a stream of Frames."""

    def __init__(
        self,
        sequence_dir: str | Path,
        *,
        cam: str = "02",
        max_frames: int | None = None,
        stride: int = 1,
        start_frame: int = 0,
    ) -> None:
        self.dir = Path(sequence_dir)
        self.image_dir = self.dir / f"image_{cam}" / "data"
        if not self.image_dir.is_dir():
            raise FileNotFoundError(f"no image data at {self.image_dir}")

        self.paths = sorted(self.image_dir.glob("*.png"))[start_frame:]
        if stride > 1:
            self.paths = self.paths[::stride]
        if max_frames is not None:
            self.paths = self.paths[:max_frames]
        if not self.paths:
            raise RuntimeError(f"no PNG frames found in {self.image_dir}")

        self.times = self._load_timestamps(
            self.dir / f"image_{cam}" / "timestamps.txt", start_frame, stride, len(self.paths)
        )

        first = cv2.imread(str(self.paths[0]))
        if first is None:
            raise RuntimeError(f"could not read {self.paths[0]}")
        h, w = first.shape[:2]

        span = self.times[-1] - self.times[0] if len(self.times) > 1 else 0.0
        fps = (len(self.times) - 1) / span if span > 0 else 10.0

        self._info = SourceInfo(
            width=w, height=h, fps=fps, frame_count=len(self.paths), name=self.dir.name
        )

    @staticmethod
    def _load_timestamps(
        path: Path, start: int, stride: int, n: int
    ) -> list[float]:
        """Read KITTI timestamps. Fall back to 10 Hz if absent.

        Real timestamps matter: KITTI is nominally 10 Hz but the true interval
        varies, and time-to-collision divides by elapsed time.
        """
        if not path.exists():
            return [i / 10.0 for i in range(n)]

        stamps: list[float] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            # Format: 2011-09-26 13:02:25.964389888 (nanoseconds)
            head, _, frac = line.partition(".")
            base = datetime.strptime(head, "%Y-%m-%d %H:%M:%S")
            stamps.append(base.timestamp() + float(f"0.{frac}" if frac else 0))

        stamps = stamps[start:][::stride][:n]
        if not stamps:
            return [i / 10.0 for i in range(n)]
        t0 = stamps[0]
        return [s - t0 for s in stamps]

    @property
    def info(self) -> SourceInfo:
        return self._info

    def __iter__(self) -> Iterator[Frame]:
        for i, path in enumerate(self.paths):
            image = cv2.imread(str(path))
            if image is None:
                continue
            t = self.times[i] if i < len(self.times) else i / 10.0
            yield Frame(index=i, t_capture=float(t), image=image)


# ---------------------------------------------------------------------------
# Ground truth from tracklets
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class GtObject:
    """One labelled object in one frame, in camera coordinates."""

    frame: int
    track_id: int
    kitti_class: str
    coco_class: str
    x_m: float  # lateral, positive right
    z_m: float  # forward range
    height_m: float
    width_m: float
    length_m: float
    occluded: int
    truncated: float


def load_tracklets(path: Path) -> dict[int, list[GtObject]]:
    """Parse KITTI `tracklet_labels.xml` into per-frame ground truth.

    KITTI tracklets give each object's 3D pose in VELODYNE coordinates:
    x forward, y left, z up. SADO uses camera coordinates: x right, z forward.
    The conversion is x_cam = -y_velo and z_cam = x_velo.

    The velodyne and the camera sit about 0.3 m apart, so ranges carry that
    much systematic offset. That is small against the errors being measured,
    but it is a real bias and it is stated here rather than hidden.

    Returns:
        A mapping of frame index to the objects visible in that frame.
    """
    tree = ET.parse(path)
    root = tree.getroot()

    by_frame: dict[int, list[GtObject]] = {}
    track_id = 0

    for item in root.iter("item"):
        type_el = item.find("objectType")
        first_el = item.find("first_frame")
        poses_el = item.find("poses")
        if type_el is None or first_el is None or poses_el is None:
            continue

        kitti_class = (type_el.text or "").strip()
        first_frame = int(first_el.text or 0)
        h = float((item.findtext("h") or 0))
        w = float((item.findtext("w") or 0))
        length = float((item.findtext("l") or 0))

        for offset, pose in enumerate(poses_el.findall("item")):
            tx = float(pose.findtext("tx") or 0)  # forward, velodyne
            ty = float(pose.findtext("ty") or 0)  # left, velodyne
            occ = int(float(pose.findtext("occlusion") or 0))
            trunc = float(pose.findtext("truncation") or 0)

            frame = first_frame + offset
            by_frame.setdefault(frame, []).append(
                GtObject(
                    frame=frame,
                    track_id=track_id,
                    kitti_class=kitti_class,
                    coco_class=KITTI_TO_COCO.get(kitti_class, kitti_class.lower()),
                    x_m=-ty,
                    z_m=tx,
                    height_m=h,
                    width_m=w,
                    length_m=length,
                    occluded=occ,
                    truncated=trunc,
                )
            )
        track_id += 1

    return by_frame


def find_sequences(root: Path = KITTI) -> list[Path]:
    """List downloaded KITTI drive directories."""
    return sorted(p for p in root.rglob("*_sync") if (p / "image_02" / "data").is_dir())

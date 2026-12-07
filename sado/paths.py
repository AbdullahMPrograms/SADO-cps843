"""Every folder SADO reads from or writes to, in one place.

    data/                         not in git (large, licensed, or made again by a script)
      datasets/kitti/             KITTI raw drives: camera images + GPS/IMU   (scripts/setup/fetch_kitti.py)
      datasets/kitti_road/        KITTI Road lane labels                      (manual download)
      models/                     network weights: YOLO, TwinLiteNet+, YOLOPv2
      third_party/                upstream source code, kept for reference only
      outputs/
        videos/                   one video per drive and detector            (sado kitti --save)
        videos/comparisons/       all detectors side by side                  (scripts/visualize/compare_videos.py)
        logs/                     decision logs, one JSON line per frame      (sado kitti --jsonl)
        logs/console/             console output of batch runs
        images/                   overlays and figures
        reports/                  JSON results, read by the report tables and figures
        archive/                  outputs of earlier sessions, kept, not used by any script
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

DATASETS = DATA / "datasets"
KITTI = DATASETS / "kitti"
KITTI_DATE = "2011_09_26"
KITTI_ROAD = DATASETS / "kitti_road" / "data_road" / "training"
MODELS = DATA / "models"
THIRD_PARTY = DATA / "third_party"

OUTPUTS = DATA / "outputs"
VIDEOS = OUTPUTS / "videos"
COMPARISONS = VIDEOS / "comparisons"
LOGS = OUTPUTS / "logs"
CONSOLE_LOGS = LOGS / "console"
IMAGES = OUTPUTS / "images"
REPORTS = OUTPUTS / "reports"
ARCHIVE = OUTPUTS / "archive"


def kitti_drive(drive: str) -> Path:
    """Folder of one KITTI raw drive, e.g. kitti_drive("0028")."""
    return KITTI / KITTI_DATE / f"{KITTI_DATE}_drive_{drive}_sync"


def run_log(drive: str, detector: str) -> Path:
    """Decision log of one drive run with one lane detector."""
    return LOGS / f"kitti_{drive}_{detector}.jsonl"


def run_video(drive: str, detector: str) -> Path:
    return VIDEOS / f"kitti_{drive}_{detector}.mp4"

"""Is the full pipeline fast enough with lanes on? YOLO26m plus each lane method, on the ROCm GPU.

Writes data/outputs/reports/pipeline_speed.json.
Usage: python scripts/evaluate/pipeline_speed.py cuda   (.venv-rocm)
"""
import json
import sys

import numpy as np

from sado import paths
from sado.core.pipeline import build_pipeline
from sado.datasets.kitti import KittiSequenceSource, load_camera
from sado.detect.base import DetectorConfig

sys.stdout.reconfigure(encoding="utf-8")
DEVICE = sys.argv[1] if len(sys.argv) > 1 else "cuda"
report = {}
for name, lanes, model in (("No lanes", False, "classical"), ("Classical", True, "classical"), ("TwinLiteNet+", True, "twinlite"),
                           ("YOLOPv2", True, "yolopv2"), ("Hybrid", True, "hybrid")):
    seq = paths.kitti_drive("0028")
    source = KittiSequenceSource(seq)
    info = source.info
    camera = load_camera(seq.parent, camera_height_m=1.65, pitch_deg=0.0)
    if (camera.width, camera.height) != (info.width, info.height):
        camera = camera.scaled(info.width, info.height)
    pipe = build_pipeline(source_width=info.width, source_height=info.height,
                          detector_cfg=DetectorConfig(model="yolo26m.pt", device=DEVICE), camera=camera, lanes=lanes, lane_model=model)
    rows = []
    for frame, out in pipe.run(source):
        rows.append((out.stage_ms["detect"], out.stage_ms["lanes"], out.stage_ms["total"]))
    rows = np.array(rows[30:])  # the first frames include model start-up
    detect, lane, total = (float(np.median(rows[:, i])) for i in range(3))
    report[name] = {"detect_ms": round(detect, 1), "lanes_ms": round(lane, 1), "total_ms": round(total, 1), "fps": round(1000 / total, 1),
                    "fps_lanes_every_2nd_frame": round(1000 / (total - lane / 2), 1)}
    print(name, report[name], flush=True)
paths.REPORTS.mkdir(parents=True, exist_ok=True)
with open(paths.REPORTS / "pipeline_speed.json", "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)

"""Audit of the 12.8 % range-error figure (EXPERIMENTS.md D8).

Repeats scripts/evaluate/evaluate_kitti.py exactly, then re-scores the SAME
matches against three versions of the truth:
  A  lidar box centre, velodyne origin   (what evaluate_kitti.py uses)
  B  lidar box centre, camera origin     (A - 0.272 m, from calib_velo_to_cam T)
  C  near face of the box, camera origin (B - length/2): the surface a camera sees
Also breaks the error down by class, by distance band and by distinct object.
"""
import json
import sys
from collections import defaultdict

import numpy as np

from sado.core.pipeline import build_pipeline
from sado.datasets.kitti import KittiSequenceSource, load_camera, load_tracklets
from sado.detect.base import DetectorConfig
from sado.eval.matching import match_frame, relevant_truths
from sado.paths import REPORTS, kitti_drive

sys.stdout.reconfigure(encoding="utf-8")
DRIVE = sys.argv[1] if len(sys.argv) > 1 else "0091"
DEVICE = sys.argv[2] if len(sys.argv) > 2 else "cuda"
CAM_FORWARD_OFFSET_M = 0.272  # calib_velo_to_cam.txt, T[2]

seq = kitti_drive(DRIVE)
camera = load_camera(seq.parent, camera_height_m=1.65, pitch_deg=0.0)
source = KittiSequenceSource(seq)
info = source.info
if (camera.width, camera.height) != (info.width, info.height):
    camera = camera.scaled(info.width, info.height)
gt = load_tracklets(seq / "tracklet_labels.xml")
pipe = build_pipeline(source_width=info.width, source_height=info.height,
                      detector_cfg=DetectorConfig(model="yolo26m.pt", device=DEVICE),
                      camera=camera)
pipe.detector.warmup(info.height, info.width)

rows = []
for frame, out in pipe.run(source):
    res = match_frame(relevant_truths(gt.get(frame.index, [])), out.objects, camera)
    for m in res.matches:
        o, t = m.reported, m.truth
        rows.append({
            "cls": t.coco_class, "tid": t.track_id, "z": t.z_m, "len": t.length_m,
            "occ": t.occluded, "fused": o.distance_m, "coast": o.track.is_coasting,
            **{k: v for k, v in o.distance_by_method.items()},
        })

def stats(est, true):
    e = (np.asarray(est) - np.asarray(true)) / np.asarray(true) * 100.0
    return {"n": int(len(e)), "mae": float(np.mean(np.abs(e))), "bias": float(np.mean(e)),
            "median_abs": float(np.median(np.abs(e))), "p90_abs": float(np.percentile(np.abs(e), 90))}

truths = {
    "A_centre_velo": lambda r: r["z"],
    "B_centre_cam": lambda r: r["z"] - CAM_FORWARD_OFFSET_M,
    "C_nearface_cam": lambda r: r["z"] - CAM_FORWARD_OFFSET_M - r["len"] / 2,
}
report = {"drive": DRIVE, "model": "yolo26m.pt", "device": DEVICE,
          "frames": info.frame_count, "matched_object_frames": len(rows),
          "distinct_objects": len({r["tid"] for r in rows}), "by_truth": {}}

for tname, tf in truths.items():
    block = {}
    for method in ("fused", "known_size", "ground_plane"):
        sel = [r for r in rows if r.get(method) is not None]
        block[method] = stats([r[method] for r in sel], [tf(r) for r in sel])
    fused = [r for r in rows if r["fused"] is not None]
    block["fused_by_class"] = {
        c: stats([r["fused"] for r in fused if r["cls"] == c], [tf(r) for r in fused if r["cls"] == c])
        for c in sorted({r["cls"] for r in fused})}
    bands = [(0, 10), (10, 20), (20, 30), (30, 50)]
    block["fused_by_band"] = {
        f"{lo}-{hi}m": stats([r["fused"] for r in fused if lo <= tf(r) < hi],
                             [tf(r) for r in fused if lo <= tf(r) < hi])
        for lo, hi in bands if any(lo <= tf(r) < hi for r in fused)}
    # One number per distinct object, so long-visible objects do not dominate.
    per_obj = defaultdict(list)
    for r in fused:
        per_obj[r["tid"]].append(abs(r["fused"] - tf(r)) / tf(r) * 100)
    block["fused_mae_per_object_mean"] = float(np.mean([np.mean(v) for v in per_obj.values()]))
    report["by_truth"][tname] = block

report["objects_per_class"] = {c: len({r["tid"] for r in rows if r["cls"] == c})
                               for c in sorted({r["cls"] for r in rows})}
REPORTS.mkdir(parents=True, exist_ok=True)
out = REPORTS / f"range_truth_audit_{DRIVE}.json"
open(out, "w", encoding="utf-8").write(json.dumps(report, indent=2))

print(f"drive {DRIVE}: {report['matched_object_frames']} matched object-frames, "
      f"{report['distinct_objects']} distinct objects {report['objects_per_class']}")
for tname, b in report["by_truth"].items():
    print(f"\n== truth {tname}")
    for m in ("fused", "known_size", "ground_plane"):
        s = b[m]
        print(f"  {m:<13} n={s['n']:5d} MAE={s['mae']:5.1f}% bias={s['bias']:+6.1f}% "
              f"median={s['median_abs']:5.1f}% p90={s['p90_abs']:5.1f}%")
    for c, s in b["fused_by_class"].items():
        print(f"  class {c:<8} n={s['n']:5d} MAE={s['mae']:5.1f}% bias={s['bias']:+6.1f}%")
    for k, s in b["fused_by_band"].items():
        print(f"  band {k:<7} n={s['n']:5d} MAE={s['mae']:5.1f}% bias={s['bias']:+6.1f}%")
    print(f"  per-object mean MAE: {b['fused_mae_per_object_mean']:.1f}%")
print(f"\nwrote {out}")

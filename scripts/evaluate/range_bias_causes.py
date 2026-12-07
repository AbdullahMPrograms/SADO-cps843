"""D9: why does the design read nearby objects too far away? (open item D8a)

Scores against truth C of D8 (near face, camera origin), on drives 0091 and 0005,
all candidate causes side by side. Writes data/outputs/reports/range_bias_causes.json.

Usage: python scripts/evaluate/range_bias_causes.py cuda   (.venv-rocm)
"""
import json
import sys

import numpy as np

from sado.core.pipeline import build_pipeline
from sado.datasets.kitti import KittiSequenceSource, load_camera, load_tracklets
from sado.depth.estimator import RangeConfig
from sado.detect.base import DetectorConfig
from sado.eval.matching import match_frame, relevant_truths
from sado.paths import REPORTS, kitti_drive

sys.stdout.reconfigure(encoding="utf-8")
DEVICE = sys.argv[1] if len(sys.argv) > 1 else "cuda"
CAM_OFFSET_M = 0.272
# Smoothing is pinned so the D9 rows stay as they were run; the default became 1.0 (off) in Session 9.
CONFIGS = {
    "design (fused, smoothing 0.45)": RangeConfig(distance_smoothing=0.45),
    "no smoothing": RangeConfig(distance_smoothing=1.0),
    "ground plane only": RangeConfig(use_known_size=False, distance_smoothing=0.45),
    "known size only": RangeConfig(use_ground_plane=False, distance_smoothing=0.45),
    "ground plane only, no smoothing": RangeConfig(use_known_size=False, distance_smoothing=1.0),
}


def run(drive, cfg):
    seq = kitti_drive(drive)
    camera = load_camera(seq.parent, camera_height_m=1.65, pitch_deg=0.0)
    source = KittiSequenceSource(seq)
    info = source.info
    if (camera.width, camera.height) != (info.width, info.height):
        camera = camera.scaled(info.width, info.height)
    gt = load_tracklets(seq / "tracklet_labels.xml")
    pipe = build_pipeline(source_width=info.width, source_height=info.height,
                          detector_cfg=DetectorConfig(model="yolo26m.pt", device=DEVICE),
                          camera=camera, range_cfg=cfg)
    pipe.detector.warmup(info.height, info.width)
    rows = []
    global brake_frames
    brake_frames = 0
    for frame, out in pipe.run(source):
        brake_frames += out.hazard.value == "brake"
        for m in match_frame(relevant_truths(gt.get(frame.index, [])), out.objects, camera).matches:
            o, t = m.reported, m.truth
            if o.distance_m is None:
                continue
            z = t.z_m - CAM_OFFSET_M - t.length_m / 2
            if z <= 0:
                continue
            b = o.track.bbox
            exp_v = camera.cy + camera.fy * camera.height_m / z
            rows.append({"cls": t.coco_class, "tid": t.track_id, "z": z, "est": o.distance_m,
                         "ks": o.distance_by_method.get("known_size"),
                         "gp": o.distance_by_method.get("ground_plane"),
                         "H_true": t.height_m, "h_px": b.height, "h_exp": camera.fy * t.height_m / z,
                         "bottom_short_px": exp_v - b.y2, "coast": o.track.is_coasting})
    return rows


def err(est, z):
    if not len(est):
        return None
    e = (np.asarray(est, float) - np.asarray(z, float)) / np.asarray(z, float) * 100
    return {"n": int(len(e)), "mae": round(float(np.abs(e).mean()), 1), "bias": round(float(e.mean()), 1)}


def bands(rows):
    return {f"{a}-{b}m": err([r["est"] for r in rows if a <= r["z"] < b], [r["z"] for r in rows if a <= r["z"] < b])
            for a, b in ((0, 10), (10, 20), (20, 50))}


report = {}
for drive in ("0091", "0005"):
    block = {}
    for name, cfg in CONFIGS.items():
        rows = run(drive, cfg)
        block[name] = {"all": err([r["est"] for r in rows], [r["z"] for r in rows]), "bands": bands(rows),
                       "brake_frames": brake_frames}
        if name.startswith("design"):
            base = rows
    # Causes, on the design's own matches.
    near = [r for r in base if r["z"] < 10 and r["cls"] == "person" and not r["coast"]]
    ks = [r for r in near if r["ks"] is not None]
    gp = [r for r in near if r["gp"] is not None]
    allp = [r for r in base if r["cls"] == "person" and not r["coast"] and r["ks"] is not None]
    block["causes_person_under_10m"] = {
        "n": len(near), "objects": len({r["tid"] for r in near}),
        "known_size_prior_1p70": err([r["ks"] for r in ks], [r["z"] for r in ks]),
        "known_size_true_height": err([r["ks"] * r["H_true"] / 1.70 for r in ks], [r["z"] for r in ks]),
        "ground_plane": err([r["gp"] for r in gp], [r["z"] for r in gp]),
        "mean_true_height_m": round(float(np.mean([r["H_true"] for r in near])), 3) if near else None,
        "box_h_over_expected": round(float(np.median([r["h_px"] / r["h_exp"] for r in near])), 3) if near else None,
        "bottom_edge_above_expected_px_median": round(float(np.median([r["bottom_short_px"] for r in near])), 1) if near else None,
    }
    block["causes_person_all_ranges"] = {
        "n": len(allp), "box_h_over_expected": round(float(np.median([r["h_px"] / r["h_exp"] for r in allp])), 3),
        "known_size_prior": err([r["ks"] for r in allp], [r["z"] for r in allp]),
        "known_size_true_height": err([r["ks"] * r["H_true"] / 1.70 for r in allp], [r["z"] for r in allp]),
    }
    block["objects"] = {c: len({r["tid"] for r in base if r["cls"] == c}) for c in {r["cls"] for r in base}}
    report[drive] = block

REPORTS.mkdir(parents=True, exist_ok=True)
with open(REPORTS / "range_bias_causes.json", "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)
print(json.dumps(report, indent=1))

"""Measure SADO against KITTI real footage and real 3D labels.

This is the first honest test of the whole system. The synthetic clips test
geometry with perfect detections. This tests detection AND geometry on real
images, against distances measured by a lidar.

It reports three things:

  DETECTION  -- recall and false positives, by class and by distance band.
                This is where the system is weakest.
  RANGE      -- distance error against lidar truth, per estimator, so
                known-size, ground-plane and the fused result can be compared.
  LATENCY    -- per stage, which feeds the stopping-distance budget.

Usage:
    python scripts/evaluate/evaluate_kitti.py --sequence data/datasets/kitti/2011_09_26/2011_09_26_drive_0005_sync
    python scripts/evaluate/evaluate_kitti.py --model yolo26s.pt --device cuda
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

from sado import paths
from sado.core.pipeline import build_pipeline
from sado.datasets.kitti import KittiSequenceSource, load_camera, load_tracklets
from sado.detect.base import DetectorConfig
from sado.eval.matching import match_frame, relevant_truths

# Objects nearer than this are what a collision system must get right.
BANDS = [(0, 10), (10, 20), (20, 30), (30, 50), (50, 1000)]


def band_of(z: float) -> str:
    for lo, hi in BANDS:
        if lo <= z < hi:
            return f"{lo}-{hi}m" if hi < 1000 else f"{lo}m+"
    return "?"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sequence", type=Path,
                    default=paths.kitti_drive("0005"))
    ap.add_argument("--calib", type=Path, default=None)
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--cam-height", type=float, default=1.65)
    ap.add_argument("--cam-pitch", type=float, default=0.0)
    ap.add_argument("--config", type=Path, default=None,
                    help="JSON from calibrate_kitti.py: fitted priors and camera geometry")
    ap.add_argument("--json-out", type=Path, default=None)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    cam_height, cam_pitch = args.cam_height, args.cam_pitch
    fitted_priors: dict[str, float] | None = None
    if args.config:
        cfg = json.loads(args.config.read_text(encoding="utf-8"))
        cam_height = cfg.get("camera_height_m", cam_height)
        cam_pitch = cfg.get("camera_pitch_deg", cam_pitch)
        fitted_priors = cfg.get("height_priors_m") or None
        print(f"using calibration from {args.config}")
        if args.sequence.name in str(cfg.get("_source", "")):
            print("  [!] WARNING: evaluating on the SAME sequence this was fitted on.")
            print("      These numbers are optimistic. Use a held-out sequence.")

    calib_dir = args.calib or args.sequence.parent
    camera = load_camera(calib_dir, camera_height_m=cam_height, pitch_deg=cam_pitch)
    source = KittiSequenceSource(args.sequence, max_frames=args.max_frames)
    info = source.info

    if (camera.width, camera.height) != (info.width, info.height):
        camera = camera.scaled(info.width, info.height)

    gt_by_frame = load_tracklets(args.sequence / "tracklet_labels.xml")

    pipeline = build_pipeline(
        source_width=info.width,
        source_height=info.height,
        detector_cfg=DetectorConfig(
            model=args.model, imgsz=args.imgsz, conf=args.conf, device=args.device
        ),
        camera=camera,
    )
    if fitted_priors:
        pipeline.estimator.heights_m.update(fitted_priors)
    warnings = pipeline.policy.check_geometry(camera)
    for w in warnings:
        print(f"  [config warning] {w}")

    pipeline.detector.warmup(info.height, info.width)

    matched = defaultdict(int)
    total_gt = defaultdict(int)
    range_err: dict[str, list[float]] = defaultdict(list)
    band_err: dict[str, list[float]] = defaultdict(list)
    n_det_total = 0
    n_matched_total = 0
    stage_ms: dict[str, list[float]] = defaultdict(list)

    for frame, out in pipeline.run(source):
        for k, v in out.stage_ms.items():
            stage_ms[k].append(v)

        gts = relevant_truths(gt_by_frame.get(frame.index, []))
        result = match_frame(gts, out.objects, camera)
        n_det_total += result.n_reported

        for g in gts:
            total_gt[g.coco_class] += 1
        for m in result.matches:
            matched[m.truth.coco_class] += 1
            n_matched_total += 1
            obj, true_z = m.reported, m.truth.z_m
            if obj.distance_m is not None:
                e = (obj.distance_m - true_z) / true_z * 100.0
                range_err["fused"].append(e)
                band_err[band_of(true_z)].append(e)
            for name, d in obj.distance_by_method.items():
                range_err[name].append((d - true_z) / true_z * 100.0)

    # ---------------------------------------------------------------- report
    n_frames = len(stage_ms.get("total", []))
    print(f"\n=== {args.sequence.name} | {args.model} | imgsz={args.imgsz} | {args.device} ===")
    print(f"{n_frames} frames, {info.width}x{info.height} @ {info.fps:.1f} fps")
    print(f"camera: fx={camera.fx:.1f} cy={camera.cy:.1f} "
          f"min visible ground {camera.min_ground_range_m():.1f} m\n")

    print("DETECTION RECALL (matched ground-truth objects)")
    all_gt = sum(total_gt.values())
    for cls in sorted(total_gt):
        n, t = matched[cls], total_gt[cls]
        print(f"  {cls:<10} {n:5d}/{t:<5d}  {100 * n / t:5.1f}%")
    if all_gt:
        print(f"  {'TOTAL':<10} {n_matched_total:5d}/{all_gt:<5d}  "
              f"{100 * n_matched_total / all_gt:5.1f}%")
    extra = n_det_total - n_matched_total
    print(f"  reported objects not matched to truth: {extra} "
          f"({extra / max(n_frames, 1):.2f} per frame)")
    print("  note: unmatched reports include real objects KITTI did not label,")
    print("        so this is an upper bound on false positives, not a count.\n")

    print("RANGE ERROR vs lidar truth (signed %, + means estimated too far)")
    for name in ("known_size", "ground_plane", "fused"):
        v = range_err.get(name)
        if not v:
            continue
        a = np.abs(v)
        print(f"  {name:<14} n={len(v):5d}  mean={np.mean(v):+7.1f}%  "
              f"MAE={np.mean(a):6.1f}%  median={np.median(a):6.1f}%  p90={np.percentile(a, 90):6.1f}%")

    print("\nFUSED RANGE ERROR by distance band")
    for lo, hi in BANDS:
        key = f"{lo}-{hi}m" if hi < 1000 else f"{lo}m+"
        v = band_err.get(key)
        if v:
            print(f"  {key:<10} n={len(v):5d}  mean={np.mean(v):+7.1f}%  "
                  f"MAE={np.mean(np.abs(v)):6.1f}%")

    print("\nLATENCY")
    for name in ("detect", "track", "range", "decide", "total"):
        v = stage_ms.get(name)
        if v:
            print(f"  {name:<8} mean={statistics.mean(v):6.1f} ms  "
                  f"p95={np.percentile(v, 95):6.1f} ms")
    tot = stage_ms.get("total")
    if tot:
        print(f"  throughput: {1000 / statistics.mean(tot):.1f} fps")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(
                {
                    "sequence": args.sequence.name,
                    "model": args.model,
                    "imgsz": args.imgsz,
                    "device": args.device,
                    "frames": n_frames,
                    "recall": {k: {"matched": matched[k], "total": total_gt[k]} for k in total_gt},
                    "range_mae_pct": {
                        k: float(np.mean(np.abs(v))) for k, v in range_err.items() if v
                    },
                    "range_mean_pct": {k: float(np.mean(v)) for k, v in range_err.items() if v},
                    "latency_ms": {
                        k: float(statistics.mean(v)) for k, v in stage_ms.items() if v
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\nwrote {args.json_out}")


if __name__ == "__main__":
    main()

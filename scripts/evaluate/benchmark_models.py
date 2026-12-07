"""Compare detector models on real footage: accuracy against speed.

Detection range is SADO's binding constraint. The depth maths is accurate to
a few percent, but the system cannot act on an object it never saw. This
script measures what a bigger or newer model buys, and what it costs.

It reports recall against KITTI lidar labels, split by distance band, plus
latency. Recall in the far bands is the number that matters: that is warning
time.

Two recalls (EXPERIMENTS.md M5): "recall" needs the exact class; "recall_same_kind"
also counts a label found under another class of the same kind of road user (a
cyclist boxed as a person, a van as a truck). Range error uses exact matches only.

Usage:
    python scripts/evaluate/benchmark_models.py --models yolo11n.pt yolo26n.pt yolo26s.pt
    python scripts/evaluate/benchmark_models.py --device cuda --models yolo26m.pt
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from sado import paths
from sado.core.pipeline import build_pipeline
from sado.datasets.kitti import KittiSequenceSource, load_camera, load_tracklets
from sado.detect.base import DetectorConfig
from sado.eval.matching import match_frame, rematch_same_kind, relevant_truths

BANDS = [(0, 15), (15, 30), (30, 50)]


def band_of(z: float) -> str | None:
    for lo, hi in BANDS:
        if lo <= z < hi:
            return f"{lo}-{hi}m"
    return None


def run_one(seq: Path, model: str, imgsz: int, device: str, max_frames: int | None) -> dict:
    camera = load_camera(seq.parent, camera_height_m=1.65)
    source = KittiSequenceSource(seq, max_frames=max_frames)
    info = source.info
    if (camera.width, camera.height) != (info.width, info.height):
        camera = camera.scaled(info.width, info.height)

    gt_by_frame = load_tracklets(seq / "tracklet_labels.xml")
    pipeline = build_pipeline(
        source_width=info.width,
        source_height=info.height,
        detector_cfg=DetectorConfig(model=model, imgsz=imgsz, device=device),
        camera=camera,
    )
    pipeline.detector.warmup(info.height, info.width)

    matched = defaultdict(int)
    matched_kind = defaultdict(int)  # exact matches plus the same-kind second pass
    total = defaultdict(int)
    range_err: list[float] = []
    lat: list[float] = []
    n_reported = 0
    t0 = time.perf_counter()

    for frame, out in pipeline.run(source):
        lat.append(out.stage_ms.get("total", 0.0))
        n_reported += len(out.objects)
        gts = [g for g in relevant_truths(gt_by_frame.get(frame.index, []))
               if band_of(g.z_m) is not None]
        result = match_frame(gts, out.objects, camera)

        for g in gts:
            total[band_of(g.z_m)] += 1
        for m in rematch_same_kind(result, out.objects, camera):
            matched_kind[band_of(m.truth.z_m)] += 1
        for m in result.matches:
            matched[band_of(m.truth.z_m)] += 1
            matched_kind[band_of(m.truth.z_m)] += 1
            if m.reported.distance_m is not None:
                range_err.append(
                    abs(m.reported.distance_m - m.truth.z_m) / m.truth.z_m * 100.0
                )

    wall = time.perf_counter() - t0
    return {
        "model": model,
        "imgsz": imgsz,
        "device": device,
        "frames": len(lat),
        "wall_s": round(wall, 1),
        "mean_ms": round(statistics.mean(lat), 1) if lat else None,
        "p95_ms": round(float(np.percentile(lat, 95)), 1) if lat else None,
        "fps": round(1000 / statistics.mean(lat), 1) if lat else None,
        "recall": {b: (matched[b], total[b]) for b in (f"{lo}-{hi}m" for lo, hi in BANDS)},
        "recall_same_kind": {b: (matched_kind[b], total[b]) for b in (f"{lo}-{hi}m" for lo, hi in BANDS)},
        "range_mae_pct": round(float(np.mean(range_err)), 1) if range_err else None,
        "reported_per_frame": round(n_reported / max(len(lat), 1), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sequence", type=Path,
                    default=paths.kitti_drive("0091"))
    ap.add_argument("--models", nargs="+",
                    default=["yolo11n.pt", "yolo11s.pt", "yolo26n.pt", "yolo26s.pt"])
    ap.add_argument("--imgsz", nargs="+", type=int, default=[640])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-frames", type=int, default=120)
    ap.add_argument("--out", type=Path, default=paths.REPORTS / "model_benchmark.json")
    args = ap.parse_args()

    results = []
    for model in args.models:
        for imgsz in args.imgsz:
            print(f"running {model} imgsz={imgsz} on {args.device} ...", flush=True)
            try:
                r = run_one(args.sequence, model, imgsz, args.device, args.max_frames)
            except Exception as e:  # noqa: BLE001 - keep going, report at the end
                print(f"  FAILED: {type(e).__name__}: {str(e)[:120]}")
                continue
            results.append(r)

    if not results:
        print("no results")
        return

    hdr = f"{'model':<14}{'sz':>5}{'dev':>6}{'ms':>7}{'fps':>7}{'MAE%':>7}"
    for lo, hi in BANDS:
        hdr += f"{lo}-{hi}m".rjust(10)
    hdr += f"{'extra/fr':>10}"
    print(f"\n=== {args.sequence.name} ===")
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        line = (f"{r['model']:<14}{r['imgsz']:>5}{r['device']:>6}"
                f"{r['mean_ms']:>7}{r['fps']:>7}{str(r['range_mae_pct']):>7}")
        for lo, hi in BANDS:
            m, t = r["recall"][f"{lo}-{hi}m"]
            line += f"{(100 * m / t if t else 0):9.1f}%"
        line += f"{r['reported_per_frame']:>10}"
        print(line)
        kind = f"{'  same kind':<46}"  # under the recall columns
        for lo, hi in BANDS:
            m, t = r["recall_same_kind"][f"{lo}-{hi}m"]
            kind += f"{(100 * m / t if t else 0):9.1f}%"
        print(kind)

    print("\nrecall columns are by true distance. The far band is warning time.")
    print("'same kind' rows also count a label found under another class of the same kind (M5).")
    print("'extra/fr' counts reported objects with no matching label, per frame.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()

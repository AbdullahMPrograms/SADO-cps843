"""Score predicted driving paths against the path the car really drove (KITTI GPS/IMU).

For every frame of a decision log (`sado.cli kitti ... --jsonl`):
    predicted  LaneEstimate.path_x_at(z), the path the brake policy uses,
               or a straight path when there is no lane (what the policy does then)
    truth      where the car really was, z metres further on (sado/eval/path_truth.py)

Reported per log, at 10, 20 and 30 m ahead:
    MAE        mean absolute sideways error, metres (lower is better)
    p95        95th percentile error, the bad frames
    bias       mean signed error (+ = predicted path right of the truth); a large
               bias means a systematic fault, not noise
    lane%      frames where a lane (not the straight fallback) made the prediction
A "straight" row is the baseline: no lane detection at all.

    python scripts/evaluate/evaluate_paths.py data/outputs/logs/kitti_0028_classical.jsonl data/outputs/logs/kitti_0028_twinlite.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from sado import paths
from sado.eval.lane_metrics import DISTANCES, path_x, score_paths
from sado.eval.path_truth import PathTruth

def sequence_of(log: Path) -> str:
    m = re.search(r"kitti_(\d{4})_", log.name)
    if not m:
        raise SystemExit(f"cannot tell the KITTI drive from the file name {log.name}")
    return m.group(1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+", type=Path)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    results, truths, done_baseline = [], {}, set()
    for log in args.logs:
        seq = sequence_of(log)
        if seq not in truths:
            truths[seq] = PathTruth(paths.kitti_drive(seq))
        rows = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines() if x.strip()]
        if seq not in done_baseline:
            results.append({"drive": seq, "detector": "straight", "lane_pct": 0.0,
                            **score_paths(rows, truths[seq], lambda r, z: 0.0)})
            done_baseline.add(seq)
        name = log.stem.split(f"kitti_{seq}_", 1)[1]
        lane_pct = round(100.0 * sum(r["lanes"] is not None for r in rows) / len(rows), 1)
        results.append({"drive": seq, "detector": name, "lane_pct": lane_pct,
                        **score_paths(rows, truths[seq], lambda r, z: path_x(r["lanes"], z))})

    print(f"{'drive':>5} {'detector':>12} {'lane%':>6} | " + " | ".join(
        f"{z:.0f} m: MAE  p95  bias" for z in DISTANCES))
    for r in results:
        cells = " | ".join(f"{r[f'{z:.0f}m']['mae']:7.3f} {r[f'{z:.0f}m']['p95']:5.2f} {r[f'{z:.0f}m']['bias']:+5.2f}"
                           for z in DISTANCES)
        print(f"{r['drive']:>5} {r['detector']:>12} {r['lane_pct']:6.1f} | {cells}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

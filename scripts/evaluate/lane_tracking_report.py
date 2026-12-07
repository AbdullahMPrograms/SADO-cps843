"""Measure how well lanes are TRACKED over time, from decision logs (.jsonl).

KITTI Road scores single images. Driving needs more: a lane that is there in
every frame and does not jump around. This tool reads the logs written by
`sado.cli kitti ... --jsonl` and reports, per log:

    measured   frames where paint (or a road edge) was really seen this frame
    coasting   frames where the lane is kept from earlier frames
    none       frames with no lane (the straight corridor is used)
    both       frames where BOTH lines were seen (no line copied from a width guess)
    gaps       runs of frames without a measured lane: how many, mean and longest
    jitter     frame-to-frame change between measured frames, at 10 m ahead:
               lane centre (m) and path direction (deg). Real roads change slowly,
               so a large jitter means a noisy detector.

    python scripts/evaluate/lane_tracking_report.py data/outputs/logs/kitti_0101_twinlite.jsonl data/outputs/logs/kitti_0101_classical.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sado.eval.lane_metrics import analyse_tracking

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+", type=Path)
    ap.add_argument("--json", type=Path, help="also write the table as JSON")
    args = ap.parse_args()
    results = [analyse_tracking(p) for p in args.logs]

    cols = [
        ("log", "log", 28), ("frames", "frames", 6), ("measured_pct", "meas%", 6), ("coasting_pct", "coast%", 6),
        ("none_pct", "none%", 6), ("both_lines_pct", "both%", 6), ("gap_max_frames", "maxgap", 6),
        ("jitter_centre_m_median", "dC m", 6), ("jitter_centre_m_p95", "dC p95", 6),
        ("jitter_angle_deg_median", "dA deg", 6), ("jitter_angle_deg_p95", "dA p95", 6), ("lanes_ms_median", "ms", 5),
    ]
    print(" ".join(f"{h:>{w}}" for _, h, w in cols))
    for r in results:
        print(" ".join(f"{str(r[k]) if r[k] is not None else '-':>{w}}" for k, _, w in cols))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())

"""One table per driving scenario: which lane detector is best, and how sure are we?

For every KITTI drive in SCENARIOS and every detector that has a log
(data/outputs/logs/kitti_<drive>_<detector>.jsonl, made by `sado.cli kitti --jsonl`):

    path error   predicted path vs the path the car really drove (scripts/evaluate/evaluate_paths.py)
                 at 10 / 20 / 30 m ahead, MAE in metres. "straight" = no lane detection.
    tracking     % frames with a measured lane, % with both lines measured,
                 centre jitter at 10 m (scripts/evaluate/lane_tracking_report.py)
    brakes       frames where the policy said brake (should be 0 on these drives)

The best path error per column is marked with *. A difference below about 0.03 m
is inside the noise of the truth (EXPERIMENTS.md P1), so treat it as a tie.

    python scripts/evaluate/scenario_report.py
    python scripts/evaluate/scenario_report.py --json data/outputs/reports/scenarios.json --markdown data/outputs/reports/scenarios.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sado import paths
from sado.eval.lane_metrics import DISTANCES, analyse_tracking, path_x, score_paths
from sado.eval.path_truth import PathTruth

SCENARIOS = {
    "0015": "road, clear lane paint, traffic",
    "0028": "rural road, curves",
    "0101": "motorway, curves, lane changes",
    "0005": "city, parked cars, worn paint",
    "0091": "city, pedestrians, little paint",
}
DETECTORS = ("classical", "twinlite", "yolopv2", "hybrid")
MIN_FRAMES_TO_RANK = 50


def evaluate(drive: str) -> list[dict]:
    truth = PathTruth(paths.kitti_drive(drive))
    out = []
    for det in DETECTORS:
        log = paths.run_log(drive, det)
        if not log.exists():
            continue
        rows = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines() if x.strip()]
        if not out:  # the straight baseline needs no log of its own; any log gives the frame list
            out.append({"detector": "straight", **score_paths(rows, truth, lambda r, z: 0.0)})
        track = analyse_tracking(log)
        out.append({
            "detector": det,
            **score_paths(rows, truth, lambda r, z: path_x(r["lanes"], z)),
            "measured_pct": track["measured_pct"],
            "both_lines_pct": track["both_lines_pct"],
            "jitter_m": track["jitter_centre_m_median"],
            "brake_frames": sum(r["action"] == "brake" for r in rows),
            "lanes_ms": track["lanes_ms_median"],
        })
    return out


def table(drive: str, rows: list[dict]) -> str:
    keys = [f"{z:.0f}m" for z in DISTANCES]
    if rows[0][keys[0]]["n"] == 0:
        lines = [
            f"### {drive}: {SCENARIOS[drive]}",
            "",
            "No frame has path truth: the car is stopped or turning at an intersection in every frame.",
            "Tracking only:",
            "",
            "| detector | measured % | both lines % | jitter m | brakes |",
            "|---|---|---|---|---|",
        ]
        lines += [f"| {r['detector']} | {r['measured_pct']} | {r['both_lines_pct']} | {r['jitter_m']} | "
                  f"{r['brake_frames']} |" for r in rows[1:]]
        return "\n".join(lines)
    best = {k: min((r[k]["mae"] for r in rows if r[k]["mae"] is not None), default=None) for k in keys}
    lines = [
        f"### {drive}: {SCENARIOS[drive]}  (frames with truth at 10 / 20 / 30 m: "
        + " / ".join(str(rows[0][k]["n"]) for k in keys) + ")",
        "",
        "| detector | MAE 10 m | MAE 20 m | MAE 30 m | p95 30 m | measured % | both lines % | jitter m | brakes | lanes ms |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        cells = ["-" if r[k]["mae"] is None else f"{r[k]['mae']:.3f}{' *' if r[k]['mae'] == best[k] else ''}"
                 for k in keys]
        extra = (["-"] * 5 if r["detector"] == "straight" else
                 [r["measured_pct"], r["both_lines_pct"], r["jitter_m"], r["brake_frames"], r["lanes_ms"]])
        p95 = "-" if r["30m"]["p95"] is None else f"{r['30m']['p95']:.2f}"
        lines.append(f"| {r['detector']} | " + " | ".join(cells + [p95] + [str(e) for e in extra]) + " |")
    if rows[0][keys[0]]["n"] < MIN_FRAMES_TO_RANK:
        lines += ["", f"Only {rows[0][keys[0]]['n']} frames have truth (the rest are stops or turns): "
                  "too few to rank the detectors."]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--markdown", type=Path)
    args = ap.parse_args()

    results = {d: evaluate(d) for d in SCENARIOS}
    results = {d: r for d, r in results.items() if r}
    text = "\n\n".join(table(d, r) for d, r in results.items())
    print(text)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

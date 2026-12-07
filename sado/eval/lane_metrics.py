"""Lane metrics computed from decision logs (`sado kitti --jsonl`), shared by the evaluation scripts.

    path_x / score_paths   predicted path against the GPS/IMU path (sado/eval/path_truth.py)
    analyse_tracking       how well a lane is tracked over time: availability, gaps, jitter
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np

from sado.eval.path_truth import PathTruth


DISTANCES = (10.0, 20.0, 30.0)


def path_x(lanes: dict | None, z: float) -> float:
    """Same as LaneEstimate.path_x_at, from the logged coefficients. No lane -> straight ahead."""
    if lanes is None:
        return 0.0
    (al, bl, cl), (ar, br, cr) = lanes["left"], lanes["right"]
    centre_z = ((al + ar) * z + (bl + br)) * z / 2.0 + (cl + cr) / 2.0
    return centre_z - (cl + cr) / 2.0


def score_paths(rows: list[dict], truth: PathTruth, predict: Callable[[dict, float], float]) -> dict:
    """MAE, p95 and bias (metres) of predict(row, z) - truth, at each of DISTANCES."""
    out: dict = {}
    for z in DISTANCES:
        err = []
        for r in rows:
            t = truth.lateral_at(r["frame_index"], (z,))[0]
            if t is not None:
                err.append(predict(r, z) - t)
        e = np.array(err)
        if e.size == 0:  # every frame was a stop or a turn: nothing to score
            out[f"{z:.0f}m"] = {"mae": None, "p95": None, "bias": None, "n": 0}
            continue
        out[f"{z:.0f}m"] = {
            "mae": round(float(np.mean(np.abs(e))), 3),
            "p95": round(float(np.percentile(np.abs(e), 95)), 3),
            "bias": round(float(np.mean(e)), 3),
            "n": len(e),
        }
    return out


Z_CHECK = 10.0  # metres ahead where jitter is measured


def _x(coeffs: list[float], z: float) -> float:
    a, b, c = coeffs
    return (a * z + b) * z + c


def _slope(coeffs: list[float], z: float) -> float:
    a, b, _ = coeffs
    return 2 * a * z + b


def analyse_tracking(path: Path) -> dict:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    n = len(rows)
    measured = [r["lanes"] is not None and r["lanes"]["coasting"] == 0 for r in rows]
    coasting = sum(r["lanes"] is not None and r["lanes"]["coasting"] > 0 for r in rows)
    both = sum(m and min(r["lanes"]["confidence"]) > 0 for m, r in zip(measured, rows, strict=True))

    # gaps: runs of consecutive frames without a measured lane
    gaps, run = [], 0
    for m in measured:
        if m:
            if run:
                gaps.append(run)
            run = 0
        else:
            run += 1
    if run:
        gaps.append(run)

    # jitter between consecutive measured frames
    d_centre, d_angle = [], []
    for prev, cur, mp, mc in zip(rows, rows[1:], measured, measured[1:]):
        if not (mp and mc):
            continue
        lp, lc = prev["lanes"], cur["lanes"]
        cp = (_x(lp["left"], Z_CHECK) + _x(lp["right"], Z_CHECK)) / 2
        cc = (_x(lc["left"], Z_CHECK) + _x(lc["right"], Z_CHECK)) / 2
        d_centre.append(abs(cc - cp))
        ap = math.degrees(math.atan((_slope(lp["left"], Z_CHECK) + _slope(lp["right"], Z_CHECK)) / 2))
        ac = math.degrees(math.atan((_slope(lc["left"], Z_CHECK) + _slope(lc["right"], Z_CHECK)) / 2))
        d_angle.append(abs(ac - ap))

    def pct(k: int) -> float:
        return round(100.0 * k / n, 1) if n else 0.0

    def q(v: list[float], p: float) -> float | None:
        return round(float(np.percentile(v, p)), 3) if v else None

    return {
        "log": path.name,
        "frames": n,
        "measured_pct": pct(sum(measured)),
        "coasting_pct": pct(coasting),
        "none_pct": pct(n - sum(measured) - coasting),
        "both_lines_pct": pct(both),
        "gaps": len(gaps),
        "gap_mean_frames": round(float(np.mean(gaps)), 1) if gaps else 0.0,
        "gap_max_frames": max(gaps) if gaps else 0,
        "jitter_centre_m_median": q(d_centre, 50),
        "jitter_centre_m_p95": q(d_centre, 95),
        "jitter_angle_deg_median": q(d_angle, 50),
        "jitter_angle_deg_p95": q(d_angle, 95),
        "lanes_ms_median": round(float(np.median([r["stage_ms"].get("lanes", 0.0) for r in rows])), 1),
    }

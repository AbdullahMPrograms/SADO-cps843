"""Time to collision on real footage, against lidar truth.

The inverse-height TTC (EXPERIMENTS.md D1) was verified only on synthetic
approaches. This script measures it on the KITTI drives that have lidar labels,
next to the two alternatives it replaced.

Truth
-----
KITTI tracklets give every labelled object's position in every frame.
  * Range: near face of the box, camera origin (truth C, EXPERIMENTS.md D8):
    Z = x_velo - 0.272 m - length / 2.
  * Closing speed: least-squares slope of Z over a centred window of
    2 * TRUTH_HALF_WINDOW + 1 frames (0.4 s at KITTI's 10 Hz).
  * True TTC = Z / closing speed, defined only when the object closes at
    MIN_CLOSING_MPS or faster.
TTC here is the time until the camera reaches the object's depth plane. An
object beside the road has one too; whether it is in the path is the decision
layer's job, not the estimator's.

Estimators, all on the SAME tracked boxes from one pipeline run
----------------------------------------------------------------
  inverse     fit 1/h against time, TTC = -g / (dg/dt)   (SADO, as shipped)
  direct      fit h against time,  TTC = h / (dh/dt)     (the naive version D1 rejects)
  range_rate  reported fused distance / closing speed     (the fallback removed in Session 2;
              the D10 run used the smoothed distance, the default until Session 9)

Both scale fits are recomputed here from the box heights the range estimator
receives, with the estimator's own rules (window, gap restart, smallest box,
t-statistic gate, 30 s cap). The recomputed inverse fit at the shipped settings
is checked against the pipeline's own TTC, so the comparison is like for like.
Nothing is tuned on these drives.

Usage:
    python scripts/evaluate/ttc_real.py --device cuda          (.venv-rocm, the reported run)
    python scripts/evaluate/ttc_real.py --device cpu --model yolo26n.pt --max-frames 80
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from sado import paths
from sado.core.pipeline import build_pipeline
from sado.datasets.kitti import GtObject, KittiSequenceSource, load_camera, load_tracklets
from sado.depth.estimator import RangeConfig, fit_slope
from sado.detect.base import DetectorConfig
from sado.eval.matching import match_frame, relevant_truths

DRIVES = ["0005", "0015", "0028", "0091"]  # the drives with lidar tracklets
CAM_FORWARD_OFFSET_M = 0.272  # calib_velo_to_cam.txt, T[2]
TRUTH_HALF_WINDOW = 2  # frames each side of the scored frame
MIN_CLOSING_MPS = 0.5  # slower than this, true TTC is undefined (not approaching)
MAX_TRUE_TTC_S = 20.0  # score only approaches due within this time
WARN_S = 4.0  # the policy's longest caution threshold (pedestrians)
LATE_FACTOR = 1.25  # an estimate this much above the truth warns late
FAR_TTC_S = 10.0  # truth beyond this counts as "no hazard soon" for false alarms

BANDS = [(0.0, 2.0), (2.0, 4.0), (4.0, 8.0), (8.0, 20.0)]
WINDOWS = [5, 10, 15, 20]  # window sweep for both scale fits
TSTATS = [0.0, 2.0, 4.0, 6.0]  # gate sweep for the inverse fit at the shipped window

CFG = RangeConfig()
SHIPPED = f"inverse_w{CFG.history_frames}"


def near_face_range(g: GtObject) -> float:
    return g.z_m - CAM_FORWARD_OFFSET_M - g.length_m / 2.0


def truth_table(
    gt_by_frame: dict[int, list[GtObject]], times: list[float]
) -> dict[tuple[int, int], tuple[float, float, float | None]]:
    """Map (gt track, frame) to (range, closing speed, true TTC or None)."""
    series: dict[int, dict[int, float]] = defaultdict(dict)
    for f, objs in gt_by_frame.items():
        if f < len(times):
            for g in objs:
                series[g.track_id][f] = near_face_range(g)

    table: dict[tuple[int, int], tuple[float, float, float | None]] = {}
    k = TRUTH_HALF_WINDOW
    for tid, zs in series.items():
        for f, z in zs.items():
            window = range(f - k, f + k + 1)
            if not all(x in zs for x in window):
                continue  # too near the start or end of the label to differentiate
            ts = np.array([times[x] for x in window])
            ys = np.array([zs[x] for x in window])
            closing = -float(np.polyfit(ts, ys, 1)[0])
            ttc = z / closing if (closing >= MIN_CLOSING_MPS and z > 0) else None
            table[(tid, f)] = (z, closing, ttc)
    return table


def scale_ttc(
    samples: list[tuple[float, float]], window: int, tstat_min: float, *, inverse: bool
) -> float | None:
    """TTC from box growth, with the range estimator's rules.

    `samples` holds (time, box height) for every frame the track was really
    seen, up to and including now. Mirrors RangeEstimator._ttc_from_scale, with
    the fit target switchable between 1/h (inverse) and h (direct).
    """
    if len(samples) < CFG.min_history:
        return None
    ts = np.array([s[0] for s in samples[-window:]], dtype=np.float64)
    hs = np.array([s[1] for s in samples[-window:]], dtype=np.float64)
    gaps = np.flatnonzero(np.diff(ts) > CFG.max_history_gap_s)
    if gaps.size:
        ts, hs = ts[gaps[-1] + 1:], hs[gaps[-1] + 1:]
    if len(ts) < CFG.min_history or ts[-1] - ts[0] <= 1e-6:
        return None
    if hs[-1] < CFG.min_box_height_px or np.any(hs <= 1e-6):
        return None

    if inverse:
        gs = 1.0 / hs
        fit = fit_slope(ts, gs)
        if fit is None:
            return None
        slope, t_stat = fit
        if slope >= 0 or t_stat < tstat_min:
            return None
        ttc = -float(gs[-1]) / slope
    else:
        fit = fit_slope(ts, hs)
        if fit is None:
            return None
        slope, t_stat = fit
        if slope <= 0 or t_stat < tstat_min:
            return None
        ttc = float(hs[-1]) / slope

    if not math.isfinite(ttc) or ttc <= 0 or ttc > CFG.max_ttc_s:
        return None
    return ttc


def estimator_keys() -> list[str]:
    keys = [f"{kind}_w{n}" for kind in ("inverse", "direct") for n in WINDOWS]
    keys += [f"{SHIPPED}_t{t:g}" for t in TSTATS]
    keys.append("range_rate")
    return keys


def run_drive(drive: str, model: str, device: str, max_frames: int | None) -> list[dict]:
    seq = paths.kitti_drive(drive)
    camera = load_camera(seq.parent, camera_height_m=1.65, pitch_deg=0.0)
    source = KittiSequenceSource(seq, max_frames=max_frames)
    info = source.info
    if (camera.width, camera.height) != (info.width, info.height):
        camera = camera.scaled(info.width, info.height)
    gt = load_tracklets(seq / "tracklet_labels.xml")
    truth = truth_table(gt, source.times)

    pipe = build_pipeline(
        source_width=info.width,
        source_height=info.height,
        detector_cfg=DetectorConfig(model=model, device=device),
        camera=camera,
        lanes=False,  # lanes do not touch detection, tracking or TTC
    )
    pipe.detector.warmup(info.height, info.width)

    # Record exactly what the range estimator receives: every really-seen box,
    # including tracks the output later withholds.
    samples: dict[int, list[tuple[float, float]]] = defaultdict(list)
    original_update = pipe.estimator.update

    def spy(tracks, t_capture):
        for trk in tracks:
            if not trk.is_coasting:
                samples[trk.track_id].append((t_capture, trk.bbox.height))
        return original_update(tracks, t_capture)

    pipe.estimator.update = spy  # type: ignore[method-assign]

    rows: list[dict] = []
    for frame, out in pipe.run(source):
        result = match_frame(relevant_truths(gt.get(frame.index, [])), out.objects, camera)
        for m in result.matches:
            o, g = m.reported, m.truth
            z, closing, ttc_true = truth.get((g.track_id, frame.index), (near_face_range(g), None, None))
            hist = samples[o.track.track_id]
            est: dict[str, float | None] = {}
            for n in WINDOWS:
                est[f"inverse_w{n}"] = scale_ttc(hist, n, CFG.min_slope_tstat, inverse=True)
                est[f"direct_w{n}"] = scale_ttc(hist, n, CFG.min_slope_tstat, inverse=False)
            for t in TSTATS:
                est[f"{SHIPPED}_t{t:g}"] = scale_ttc(hist, CFG.history_frames, t, inverse=True)
            rr = None
            if o.distance_m is not None and o.closing_speed_mps is not None and o.closing_speed_mps > 0:
                rr = o.distance_m / o.closing_speed_mps
                rr = rr if rr <= CFG.max_ttc_s else None
            est["range_rate"] = rr
            rows.append({
                "drive": drive,
                "frame": frame.index,
                "gt_id": g.track_id,
                "cls": g.coco_class,
                "x_m": round(g.x_m, 3),
                "z_m": round(z, 3),
                "closing_mps": None if closing is None else round(closing, 3),
                "ttc_true": None if ttc_true is None else round(ttc_true, 3),
                "coasting": o.track.is_coasting,
                "box_h": round(o.track.bbox.height, 1),
                "pipeline_ttc": o.ttc_s,
                "est": {k: None if v is None else round(v, 3) for k, v in est.items()},
            })
    return rows


def pct(x: float) -> float:
    return round(100.0 * x, 1)


def summarize(rows: list[dict], key: str) -> dict:
    """Accuracy, coverage and safety rates of one estimator over some rows."""
    scored = [r for r in rows if r["ttc_true"] is not None and r["ttc_true"] <= MAX_TRUE_TTC_S]
    have = [r for r in scored if r["est"][key] is not None]
    out: dict = {
        "truth_frames": len(scored),
        "truth_objects": len({(r["drive"], r["gt_id"]) for r in scored}),
        "estimated_frames": len(have),
        "coverage_pct": pct(len(have) / len(scored)) if scored else None,
    }
    if have:
        rel = np.array([(r["est"][key] - r["ttc_true"]) / r["ttc_true"] for r in have])
        out["median_abs_err_pct"] = pct(float(np.median(np.abs(rel))))
        out["p90_abs_err_pct"] = pct(float(np.percentile(np.abs(rel), 90)))
        out["median_signed_err_pct"] = pct(float(np.median(rel)))  # + = too long = warns late
        per_obj = defaultdict(list)
        for r, e in zip(have, rel):
            per_obj[(r["drive"], r["gt_id"])].append(abs(e))
        out["per_object_median_abs_err_pct"] = pct(float(np.median([np.median(v) for v in per_obj.values()])))

    soon = [r for r in scored if r["ttc_true"] <= WARN_S]
    soon_have = [r for r in soon if r["est"][key] is not None]
    out["soon_frames"] = len(soon)
    out["soon_coverage_pct"] = pct(len(soon_have) / len(soon)) if soon else None
    out["late_pct"] = (pct(sum(r["est"][key] > LATE_FACTOR * r["ttc_true"] for r in soon_have) / len(soon_have))
                       if soon_have else None)

    calm = [r for r in rows if r["closing_mps"] is not None
            and (r["ttc_true"] is None or r["ttc_true"] > FAR_TTC_S)]
    out["calm_frames"] = len(calm)
    out["false_alarm_pct"] = (pct(sum(r["est"][key] is not None and r["est"][key] <= WARN_S for r in calm) / len(calm))
                              if calm else None)

    out["by_band"] = {}
    for lo, hi in BANDS:
        band = [r for r in scored if lo <= r["ttc_true"] < hi]
        bh = [r for r in band if r["est"][key] is not None]
        b: dict = {"truth_frames": len(band), "coverage_pct": pct(len(bh) / len(band)) if band else None}
        if bh:
            rel = np.array([(r["est"][key] - r["ttc_true"]) / r["ttc_true"] for r in bh])
            b["median_abs_err_pct"] = pct(float(np.median(np.abs(rel))))
            b["median_signed_err_pct"] = pct(float(np.median(rel)))
        out["by_band"][f"{lo:g}-{hi:g}s"] = b
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drives", nargs="+", default=DRIVES)
    ap.add_argument("--model", default="yolo26m.pt")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--out-dir", type=Path, default=paths.REPORTS)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    rows: list[dict] = []
    for drive in args.drives:
        print(f"running drive {drive} ({args.model} on {args.device}) ...", flush=True)
        rows += run_drive(drive, args.model, args.device, args.max_frames)

    # Self-check: the recomputed shipped fit must equal the pipeline's own TTC.
    agree = sum(
        (r["pipeline_ttc"] is None and r["est"][SHIPPED] is None)
        or (r["pipeline_ttc"] is not None and r["est"][SHIPPED] is not None
            and abs(r["pipeline_ttc"] - r["est"][SHIPPED]) <= 1e-3)
        for r in rows
    )

    keys = estimator_keys()
    report = {
        "model": args.model,
        "device": args.device,
        "drives": args.drives,
        "max_frames": args.max_frames,
        "settings": {
            "truth": "near face, camera origin (D8 truth C)",
            "truth_window_frames": 2 * TRUTH_HALF_WINDOW + 1,
            "min_closing_mps": MIN_CLOSING_MPS,
            "max_true_ttc_s": MAX_TRUE_TTC_S,
            "warn_s": WARN_S,
            "late_factor": LATE_FACTOR,
            "far_ttc_s": FAR_TTC_S,
            "shipped": SHIPPED,
            "range_config": {"history_frames": CFG.history_frames, "min_history": CFG.min_history,
                             "min_slope_tstat": CFG.min_slope_tstat, "max_ttc_s": CFG.max_ttc_s,
                             "max_history_gap_s": CFG.max_history_gap_s,
                             "min_box_height_px": CFG.min_box_height_px},
        },
        "matched_object_frames": len(rows),
        "self_check": {"agree": agree, "of": len(rows)},
        "pooled": {k: summarize(rows, k) for k in keys},
        "by_drive": {d: {k: summarize([r for r in rows if r["drive"] == d], k)
                         for k in (SHIPPED, f"direct_w{CFG.history_frames}", "range_rate")}
                     for d in args.drives},
        "by_class": {c: {k: summarize([r for r in rows if r["cls"] == c], k)
                         for k in (SHIPPED, f"direct_w{CFG.history_frames}", "range_rate")}
                     for c in sorted({r["cls"] for r in rows})},
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "ttc_real.json"
    rows_path = args.out_dir / "ttc_real_rows.jsonl"
    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    with rows_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    print(f"\n{len(rows)} matched object-frames; self-check {agree}/{len(rows)} agree with the pipeline")
    head = (f"{'estimator':<16}{'cover':>7}{'med|e|':>8}{'p90|e|':>8}{'bias':>8}"
            f"{'perobj':>8}{'<=4s cov':>9}{'late':>7}{'false':>7}")
    print(head)
    print("-" * len(head))

    def fmt(v):
        return "   -" if v is None else f"{v:.1f}"

    for k in keys:
        s = report["pooled"][k]
        print(f"{k:<16}{fmt(s['coverage_pct']):>7}{fmt(s.get('median_abs_err_pct')):>8}"
              f"{fmt(s.get('p90_abs_err_pct')):>8}{fmt(s.get('median_signed_err_pct')):>8}"
              f"{fmt(s.get('per_object_median_abs_err_pct')):>8}{fmt(s['soon_coverage_pct']):>9}"
              f"{fmt(s['late_pct']):>7}{fmt(s['false_alarm_pct']):>7}")
    s = report["pooled"][SHIPPED]
    print(f"\nscored: {s['truth_frames']} object-frames, {s['truth_objects']} objects; "
          f"{s['soon_frames']} due within {WARN_S:g} s; {s['calm_frames']} calm frames for false alarms")
    print("bias: median signed error, + = estimate too long (warns late). "
          f"late: estimate > {LATE_FACTOR:g} x truth, among estimates due within {WARN_S:g} s.")
    print(f"false: estimate <= {WARN_S:g} s while truth says not closing or > {FAR_TTC_S:g} s.")
    for k in (SHIPPED, f"direct_w{CFG.history_frames}", "range_rate"):
        bands = report["pooled"][k]["by_band"]
        print(f"  {k:<14}" + "  ".join(
            f"{b}: n={v['truth_frames']} cov={fmt(v['coverage_pct'])} |e|={fmt(v.get('median_abs_err_pct'))}"
            for b, v in bands.items()))
    print(f"\nwrote {summary_path}\nwrote {rows_path}")


if __name__ == "__main__":
    main()

"""Print every results table of the CPS843 report from the result files.

Reads the JSON files that the evaluation scripts write to data/outputs/reports/.
Nothing here runs a model; it only reads JSON and prints Markdown tables.

    python scripts/evaluate/report_tables.py
    python scripts/evaluate/report_tables.py --dir data/outputs/reports --latex <report folder>/tables
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sado import paths

DRIVES = ["0005", "0015", "0028", "0091"]
HELD_OUT = ["0015", "0028"]  # never used to tune anything
MODELS = ["yolo11n.pt", "yolo11s.pt", "yolo26n.pt", "yolo26s.pt", "yolo26m.pt"]
LANE_MODELS = ["classical", "yolopv2", "twinlite", "hybrid"]
BANDS = ["0-15m", "15-30m", "30-50m"]


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def pct(a: int, b: int) -> str:
    return f"{100.0 * a / b:.1f}%" if b else "-"


def detection(d: Path) -> None:
    print("## Detection recall by true distance (all frames, 4 drives pooled)\n")
    keys = ("recall", "recall_same_kind")  # exact class; same kind of road user (EXPERIMENTS.md M5)
    pooled = {k: {m: {b: [0, 0] for b in BANDS} for m in MODELS} for k in keys}
    frames = 0
    for drive in DRIVES:
        runs = load(d / f"bench_{drive}.json") or []
        for r in runs:
            if r["model"] not in MODELS:
                continue
            for k in keys:
                if k not in r:
                    continue  # result files from before M5 have the exact recall only
                for b in BANDS:
                    hit, tot = r[k][b]
                    pooled[k][r["model"]][b][0] += hit
                    pooled[k][r["model"]][b][1] += tot
        frames += max((r["frames"] for r in runs), default=0)
    print(f"Frames: {frames}. Labels per band: "
          + ", ".join(f"{b} {pooled['recall'][MODELS[0]][b][1]}" for b in BANDS) + "\n")
    print("Exact: the detected class must equal the label's. Same kind: a label found under another class of the\n"
          "same kind of road user also counts (a cyclist boxed as a person, a van as a truck).\n")
    print("| Model | " + " | ".join(f"{b} exact | {b} same kind" for b in BANDS) + " |")
    print("|---|" + "---|---|" * len(BANDS))
    for m in MODELS:
        cells = []
        for b in BANDS:
            cells += [pct(*pooled["recall"][m][b]), pct(*pooled["recall_same_kind"][m][b])]
        print(f"| {m.removesuffix('.pt')} | " + " | ".join(cells) + " |")
    print()


def range_table(d: Path) -> None:
    print("## Range error against near-face truth (D8 truth C), fused and per method\n")
    print("| Drive | Objects | Matches | Fused MAE | Fused bias | Fused median | Known size MAE | Ground plane MAE | Per object |")
    print("|---|---|---|---|---|---|---|---|---|")
    pool = {"fused": [0.0, 0.0, 0], "known_size": [0.0, 0.0, 0], "ground_plane": [0.0, 0.0, 0]}
    for drive in DRIVES:
        r = load(d / f"range_truth_audit_{drive}.json")
        if r is None:
            continue
        c = r["by_truth"]["C_nearface_cam"]
        tag = f"{drive} (held out)" if drive in HELD_OUT else drive
        print(f"| {tag} | {r['distinct_objects']} | {r['matched_object_frames']} | {c['fused']['mae']:.1f}% | "
              f"{c['fused']['bias']:+.1f}% | {c['fused']['median_abs']:.1f}% | {c['known_size']['mae']:.1f}% | "
              f"{c['ground_plane']['mae']:.1f}% | {c['fused_mae_per_object_mean']:.1f}% |")
        if drive in HELD_OUT:
            for k in pool:
                pool[k][0] += c[k]["mae"] * c[k]["n"]
                pool[k][1] += c[k]["bias"] * c[k]["n"]
                pool[k][2] += c[k]["n"]
    if pool["fused"][2]:
        f, ks, gp = (pool[k] for k in ("fused", "known_size", "ground_plane"))
        print(f"| **Held out, pooled** | | {f[2]} | **{f[0] / f[2]:.1f}%** | {f[1] / f[2]:+.1f}% | - | "
              f"{ks[0] / ks[2]:.1f}% | {gp[0] / gp[2]:.1f}% | - |")
    print("\nFused MAE by distance band:\n")
    print("| Drive | 0-10 m | 10-20 m | 20-30 m | 30-50 m |")
    print("|---|---|---|---|---|")
    for drive in DRIVES:
        r = load(d / f"range_truth_audit_{drive}.json")
        if r is None:
            continue
        bands = r["by_truth"]["C_nearface_cam"]["fused_by_band"]
        cells = [f"{bands[b]['mae']:.1f}% (n={bands[b]['n']})" if b in bands else "-"
                 for b in ("0-10m", "10-20m", "20-30m", "30-50m")]
        print(f"| {drive} | " + " | ".join(cells) + " |")
    print()


def ttc_table(d: Path) -> None:
    r = load(d / "ttc_real.json")
    if r is None:
        return
    p = r["pooled"]
    s = p[r["settings"]["shipped"]]
    print(f"## Time to collision against lidar truth ({s['truth_frames']} object-frames, "
          f"{s['truth_objects']} objects; self-check {r['self_check']['agree']}/{r['self_check']['of']})\n")
    print("| Estimator | Coverage | Median abs err | p90 abs err | Bias | Late (due <= 4 s) | False alarm |")
    print("|---|---|---|---|---|---|---|")
    w = r["settings"]["range_config"]["history_frames"]
    for key, name in ((f"inverse_w{w}", "Inverse height (SADO)"), (f"direct_w{w}", "Direct height"),
                      ("range_rate", "Range / range rate")):
        e = p[key]
        print(f"| {name} | {e['coverage_pct']}% | {e['median_abs_err_pct']}% | {e['p90_abs_err_pct']}% | "
              f"{e['median_signed_err_pct']:+}% | {e['late_pct']}% | {e['false_alarm_pct']}% |")
    print("\nMedian abs error by true TTC band (coverage):\n")
    bands = list(p[f"inverse_w{w}"]["by_band"])
    print("| Estimator | " + " | ".join(bands) + " |")
    print("|---|" + "---|" * len(bands))
    for key in (f"inverse_w{w}", f"direct_w{w}", "range_rate"):
        cells = []
        for b in bands:
            v = p[key]["by_band"][b]
            cells.append(f"{v.get('median_abs_err_pct', '-')}% ({v['coverage_pct']}%)")
        print(f"| {key} | " + " | ".join(cells) + " |")
    print("\nWindow sweep (median abs err / bias):\n")
    print("| Window (frames) | Inverse | Direct |")
    print("|---|---|---|")
    for n in (5, 10, 15, 20):
        i, dd = p[f"inverse_w{n}"], p[f"direct_w{n}"]
        print(f"| {n} | {i['median_abs_err_pct']}% / {i['median_signed_err_pct']:+}% | "
              f"{dd['median_abs_err_pct']}% / {dd['median_signed_err_pct']:+}% |")
    print()


def lanes_table(d: Path) -> None:
    print("## Ego-lane accuracy on KITTI Road um_lane (95 images)\n")
    print("| Method | BEV F1 | BEV F1 (odd half) | Image F1 | Lane found | ms/image |")
    print("|---|---|---|---|---|---|")
    base_done = False
    for m in LANE_MODELS:
        r = load(d / f"lanes_kitti_road_{m}.json")
        if r is None:
            continue
        if not base_done:
            print(f"| Straight 3.5 m lane | {r['baseline/bev/all']['f1']:.3f} | {r['baseline/bev/odd']['f1']:.3f} | "
                  f"{r['baseline/img/all']['f1']:.3f} | - | - |")
            base_done = True
        print(f"| {m} | {r['sado/bev/all']['f1']:.3f} | {r['sado/bev/odd']['f1']:.3f} | {r['sado/img/all']['f1']:.3f} | "
              f"{100 * r['found_rate']['all']:.1f}% | {r['ms_per_image']:.0f} |")
    s = load(d / "scenarios.json")
    if s:
        print("\n## Path error at 30 m against the GPS/IMU path (MAE, metres)\n")
        dets = ["straight"] + LANE_MODELS
        print("| Drive | " + " | ".join(dets) + " |")
        print("|---|" + "---|" * len(dets))
        for drive, rows in s.items():
            by = {row["detector"]: row for row in rows}
            cells = []
            for det in dets:
                v = by.get(det, {}).get("30m", {})
                cells.append("-" if v.get("mae") is None else f"{v['mae']:.3f} (n={v['n']})")
            print(f"| {drive} | " + " | ".join(cells) + " |")
    print()


def speed_table(d: Path) -> None:
    p = load(d / "pipeline_speed.json")
    b = load(d / "bench_speed_interactive.json")
    if not (p or b):
        return
    print("## Speed on the laptop GPU (Radeon 8060S, ROCm), run on the laptop itself, plugged in, Energy Saver off\n")
    if p:
        print("YOLO26m plus each lane method, drive 0028, median per frame:\n")
        print("| Lanes | Detect ms | Lanes ms | Total ms | fps |")
        print("|---|---|---|---|---|")
        for name, v in p.items():
            print(f"| {name} | {v['detect_ms']} | {v['lanes_ms']} | {v['total_ms']} | {v['fps']} |")
    if b:
        print("\nEach detector with classical lanes, drive 0091, first 120 frames, mean per frame:\n")
        print("| Model | ms | fps |")
        print("|---|---|---|")
        for r in b:
            print(f"| {r['model'].removesuffix('.pt')} | {r['mean_ms']} | {r['fps']} |")
    print()


# ---------------------------------------------------------------- LaTeX (the report's tables, same numbers)

NAMES = {"yolo11n.pt": "YOLO11n", "yolo11s.pt": "YOLO11s", "yolo26n.pt": "YOLO26n", "yolo26s.pt": "YOLO26s",
         "yolo26m.pt": "YOLO26m", "classical": "Classical", "yolopv2": "YOLOPv2", "twinlite": "TwinLiteNet+",
         "hybrid": "Hybrid"}
LANE_SPEED_KEY = {"classical": "Classical", "yolopv2": "YOLOPv2", "twinlite": "TwinLiteNet+", "hybrid": "Hybrid"}


def _bold_best(values: list[float | None], best=min) -> list[str]:
    """Format to one decimal, bold the best (ties all bold). None prints as a dash."""
    real = [v for v in values if v is not None]
    target = best(real) if real else None
    return ["--" if v is None else (rf"\textbf{{{v:.1f}}}" if v == target else f"{v:.1f}") for v in values]


def _signed(v: float, bold: bool = False) -> str:
    """+1.3 / −1.5 with a real minus sign (a hyphen looks wrong in a table)."""
    s = f"{v:+.1f}".replace("-", r"\textminus{}")
    return rf"\textbf{{{s}}}" if bold else s


def _tabular(spec: str, header: list[str], rows: list[list[str]], groups: list[int] | None = None) -> str:
    """booktabs tabular; `groups` are row indices that start a new block (a \\midrule above them)."""
    lines = [rf"\begin{{tabular}}{{{spec}}}", r"\toprule", *header, r"\midrule"]
    for i, row in enumerate(rows):
        if groups and i in groups:
            lines.append(r"\midrule")
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def latex_detection(d: Path) -> str:
    keys = ("recall", "recall_same_kind")
    pooled = {k: {m: {b: [0, 0] for b in BANDS} for m in MODELS} for k in keys}
    for drive in DRIVES:
        for r in load(d / f"bench_{drive}.json") or []:
            if r["model"] in MODELS:
                for k in keys:
                    for b in BANDS:
                        pooled[k][r["model"]][b][0] += r[k][b][0]
                        pooled[k][r["model"]][b][1] += r[k][b][1]
    speed = {r["model"]: r["mean_ms"] for r in load(d / "bench_speed_interactive.json") or []}
    rate = {k: {b: [100.0 * pooled[k][m][b][0] / pooled[k][m][b][1] for m in MODELS] for b in BANDS} for k in keys}
    cells = {k: {b: _bold_best([round(v, 1) for v in rate[k][b]], best=max) for b in BANDS} for k in keys}
    ms = _bold_best([speed.get(m) for m in MODELS])
    rows = [[NAMES[m]] + [f"{cells['recall'][b][i]} / {cells['recall_same_kind'][b][i]}" for b in BANDS] + [ms[i]]
            for i, m in enumerate(MODELS)]
    header = [r" & \multicolumn{3}{c}{Recall, exact / same kind (\%)} & \\", r"\cmidrule(lr){2-4}",
              r"Model & 0--15 m & 15--30 m & 30--50 m & ms \\"]
    return _tabular("@{}lcccc@{}", header, rows)


def latex_range(d: Path) -> str:
    rows, pool = [], {k: [0.0, 0.0, 0] for k in ("fused", "known_size", "ground_plane")}
    order = HELD_OUT + [x for x in DRIVES if x not in HELD_OUT]
    objects = 0
    for drive in order:
        r = load(d / f"range_truth_audit_{drive}.json")
        c = r["by_truth"]["C_nearface_cam"]
        maes = _bold_best([round(c[k]["mae"], 1) for k in ("fused", "known_size", "ground_plane")])
        name = f"{drive} (held out)" if drive in HELD_OUT else drive
        rows.append([name, str(r["distinct_objects"]), str(r["matched_object_frames"]), maes[0],
                     _signed(c["fused"]["bias"]), maes[1], maes[2]])
        if drive in HELD_OUT:
            objects += r["distinct_objects"]
            for k in pool:
                pool[k][0] += c[k]["mae"] * c[k]["n"]
                pool[k][1] += c[k]["bias"] * c[k]["n"]
                pool[k][2] += c[k]["n"]
        if drive == HELD_OUT[-1]:
            pm = _bold_best([round(pool[k][0] / pool[k][2], 1) for k in ("fused", "known_size", "ground_plane")])
            rows.append([r"\textit{Held out, pooled}", str(objects), str(pool["fused"][2]), pm[0],
                         _signed(pool["fused"][1] / pool["fused"][2]), pm[1], pm[2]])
    header = [r" & & & \multicolumn{2}{c}{Fused (\%)} & \multicolumn{2}{c}{MAE (\%)} \\",
              r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
              r"Drive & Obj. & Pairs & MAE & Bias & Size & Ground \\"]
    return _tabular("@{}lrrrrrr@{}", header, rows, groups=[3])


def latex_ttc(d: Path) -> str:
    r = load(d / "ttc_real.json")
    p, w = r["pooled"], r["settings"]["range_config"]["history_frames"]
    keys = [(f"inverse_w{w}", r"Inverse $1/h$ (SADO)"), (f"direct_w{w}", r"Direct $h$"),
            ("range_rate", r"Range / range rate")]
    est = [p[k] for k, _ in keys]
    cov = _bold_best([e["coverage_pct"] for e in est], best=max)
    med = _bold_best([e["median_abs_err_pct"] for e in est])
    p90 = _bold_best([e["p90_abs_err_pct"] for e in est])
    bias_best = min(abs(e["median_signed_err_pct"]) for e in est)
    bias = [_signed(e["median_signed_err_pct"], bold=abs(e["median_signed_err_pct"]) == bias_best) for e in est]
    late = _bold_best([e["late_pct"] for e in est])
    fa = _bold_best([e["false_alarm_pct"] for e in est])
    rows = [[name, cov[i], med[i], p90[i], bias[i], late[i], fa[i]] for i, (_, name) in enumerate(keys)]
    header = [r"Estimator & Cover. & Med.\ $|e|$ & p90 $|e|$ & Bias & Late & F.A. \\"]
    return _tabular("@{}lrrrrrr@{}", header, rows)


def latex_lanes(d: Path) -> str:
    speed = load(d / "pipeline_speed.json") or {}
    scen = load(d / "scenarios.json") or {}
    drives = [x for x in ("0015", "0028", "0091", "0101") if x in scen]
    methods = ["straight"] + LANE_MODELS
    road = {m: load(d / f"lanes_kitti_road_{m}.json") for m in LANE_MODELS}
    base = road[LANE_MODELS[0]]

    def f1(m: str, key: str) -> float:
        src = base if m == "straight" else road[m]
        return round(src[("baseline" if m == "straight" else "sado") + key]["f1"], 3)

    def col3(values: list[float]) -> list[str]:
        top = max(values)
        return [rf"\textbf{{{v:.3f}}}" if v == top else f"{v:.3f}" for v in values]

    bev, odd, img = (col3([f1(m, k) for m in methods]) for k in ("/bev/all", "/bev/odd", "/img/all"))
    path = {}
    for drive in drives:
        by = {row["detector"]: row["30m"]["mae"] for row in scen[drive]}
        vals = [by.get(m) for m in methods]
        top = min(v for v in vals if v is not None)
        path[drive] = ["--" if v is None else (rf"\textbf{{{v:.3f}}}" if v == top else f"{v:.3f}") for v in vals]
    ms = _bold_best([None] + [speed.get(LANE_SPEED_KEY[m], {}).get("lanes_ms") for m in LANE_MODELS])
    rows = []
    for i, m in enumerate(methods):
        name = r"Straight 3.5 m (baseline)" if m == "straight" else NAMES[m]
        rows.append([name, bev[i], odd[i], img[i]] + [path[x][i] for x in drives] + [ms[i]])
    header = [r" & \multicolumn{3}{c}{KITTI Road F1} & \multicolumn{" + str(len(drives))
              + r"}{c}{Path error at 30 m (m)} & \\",
              r"\cmidrule(lr){2-4}\cmidrule(lr){5-" + str(4 + len(drives)) + "}",
              r"Method & BEV & BEV, odd & Image & " + " & ".join(drives) + r" & ms \\"]
    return _tabular("@{}l" + "c" * (3 + len(drives) + 1) + "@{}", header, rows, groups=[1])


def write_latex(d: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    stamp = "% Generated by scripts/evaluate/report_tables.py --latex from data/outputs/reports/. Do not edit by hand.\n"
    for name, fn in (("detection", latex_detection), ("range", latex_range), ("ttc", latex_ttc),
                     ("lanes", latex_lanes)):
        (out / f"{name}.tex").write_text(stamp + fn(d), encoding="utf-8")
        print(f"wrote {out / name}.tex")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=paths.REPORTS)
    ap.add_argument("--latex", type=Path, metavar="OUT_DIR", help="also write the report's LaTeX tables here")
    args = ap.parse_args()
    log = args.dir / "freeze_log.txt"
    if log.exists():
        print(f"Source: {log.read_text(encoding='utf-8').splitlines()[0]}\n")
    detection(args.dir)
    range_table(args.dir)
    ttc_table(args.dir)
    lanes_table(args.dir)
    speed_table(args.dir)
    if args.latex:
        write_latex(args.dir, args.latex)


if __name__ == "__main__":
    main()

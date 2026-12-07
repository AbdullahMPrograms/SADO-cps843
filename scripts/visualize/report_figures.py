"""Draw the figures of the CPS843 report.

Charts read only the result files in data/outputs/reports/ (no model runs).
Image figures (lanes, example frames) run the models on a few frames; CPU is enough.
Each figure is saved as a PDF for LaTeX (vector, photos embedded) and a PNG preview.

    python scripts/visualize/report_figures.py              # every figure
    python scripts/visualize/report_figures.py --only ttc   # one figure
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sado import paths  # noqa: E402

RESULTS = paths.REPORTS
OUT = paths.ROOT / "data" / "outputs" / "images" / "report"

# IEEE two-column page: one column is 3.5 in wide, the full page 7.16 in.
COLUMN_IN = 3.5
PAGE_IN = 7.16

# Series colours (validated as a set, all pairs, colour-blind safe). Text never wears them.
BLUE = "#2a78d6"    # inverse-height TTC (SADO)
ORANGE = "#eb6834"  # direct-height TTC
AQUA = "#1baf7a"    # range / range rate
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK_2,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "pdf.fonttype": 42,  # embed TrueType fonts (IEEE PDF eXpress wants embedded fonts)
    "savefig.dpi": 300,
})


def load(name: str):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"wrote {OUT / name}.pdf (+ .png)")


def fig_ttc() -> None:
    """(a) Bias of the two height fits as the window grows. (b) Error by true TTC, inverse vs range rate."""
    r = load("ttc_real.json")
    p = r["pooled"]
    windows = [5, 10, 15, 20]
    shipped = r["settings"]["range_config"]["history_frames"]

    fig, (a, b) = plt.subplots(1, 2, figsize=(COLUMN_IN, 1.75), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.42})

    # (a) median signed error vs window: the direct fit drifts late, the inverse fit stays at zero.
    a.axhline(0, color=INK_2, linewidth=0.6, zorder=1)
    series = (("direct", "Direct $h$", ORANGE, "s"), ("inverse", "Inverse $1/h$", BLUE, "o"))
    for key, label, color, marker in series:
        y = [p[f"{key}_w{n}"]["median_signed_err_pct"] for n in windows]
        a.plot(windows, y, color=color, linewidth=1.2, marker=marker, markersize=3.2, zorder=3)
        # Direct: label above-left of the rising line (clear space). Inverse: above the flat line's end.
        i = 1 if key == "direct" else -1
        a.annotate(label, (windows[i], y[i]), xytext=(-3, 5) if key == "direct" else (0, 5),
                   textcoords="offset points", ha="right", va="bottom", fontsize=7, color=INK)
    a.set_xticks(windows)
    a.set_xlim(3.5, 21.5)
    a.set_ylim(-10, 95)
    a.set_xlabel("Fit window (frames)")
    a.set_ylabel("Median signed error (%)")
    a.set_title("(a) Bias vs. window", loc="left", pad=3)
    a.axvline(shipped, color=INK_2, linewidth=0.6, linestyle=(0, (2, 2)), zorder=1)
    a.text(shipped + 0.6, 92, "used", fontsize=6.5, color=INK_2, ha="left", va="top")

    # (b) median abs error by true-TTC band: SADO's inverse fit vs differentiating the range.
    bands = list(p[f"inverse_w{shipped}"]["by_band"])
    x = list(range(len(bands)))
    width = 0.36
    gap = 0.03
    for offset, key, label, color in ((-1, f"inverse_w{shipped}", "Inverse $1/h$", BLUE),
                                      (1, "range_rate", "Range / range rate", AQUA)):
        vals = [p[key]["by_band"][band]["median_abs_err_pct"] for band in bands]
        xs = [i + offset * (width + gap) / 2 for i in x]
        b.bar(xs, vals, width=width, color=color, label=label, zorder=3, linewidth=0)
    b.set_xticks(x, [band.replace("-", "–").replace("s", " s") for band in bands])
    b.set_ylim(0, 45)
    b.set_xlabel("True time to collision")
    b.set_ylabel("Median abs. error (%)")
    b.set_title("(b) Error by true TTC", loc="left", pad=3)
    b.legend(loc="upper left", frameon=False, handlelength=1.0, handletextpad=0.4, borderaxespad=0.1)

    save(fig, "fig_ttc")


def fig_pipeline() -> None:
    """Block diagram of the perception pipeline: an object row and a lane row, joined at the output."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    W, H = PAGE_IN, 1.42
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    box_w, box_h, gap = 1.0, 0.56, 0.2
    cols = [0.02 + k * (box_w + gap) for k in range(6)]
    top_y, bot_y = 0.78, 0.08          # bottom edge of each row
    mid_y = (bot_y + top_y + box_h) / 2  # centre of a box that spans both rows
    fill, edge = "#f4f3ef", "#b9b8b2"
    accent_fill = "#e8f0fb"            # the stages this report evaluates in depth

    def block(x, y, h, title, detail, accent=False):
        ax.add_patch(FancyBboxPatch((x, y), box_w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                    facecolor=accent_fill if accent else fill,
                                    edgecolor=BLUE if accent else edge, linewidth=0.7))
        cx, cy = x + box_w / 2, y + h / 2
        ax.text(cx, cy + 0.13, title, ha="center", va="center", fontsize=7.5, fontweight="bold", color=INK)
        ax.text(cx, cy - 0.07, detail, ha="center", va="center", fontsize=6.5, color=INK_2, linespacing=1.15)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6,
                                     color=INK_2, linewidth=0.7, shrinkA=0, shrinkB=0))

    span_h = top_y + box_h - bot_y
    block(cols[0], bot_y, span_h, "Camera frame", "one forward camera\n10 Hz, 1242×375\n(KITTI raw)")
    block(cols[5], bot_y, span_h, "Output", "per object:\ndistance, TTC,\nin the ego lane?")

    objects = [("Detect", "YOLO26m, 640 px\ncars, trucks,\npeople, cyclists", False),
               ("Track", "IoU + Hungarian\nmatching, constant-\nvelocity coasting", False),
               ("Range", "known size $Z=f_yH/h$\n+ ground plane,\ninverse-variance fusion", True),
               ("Looming TTC", "fit $g=1/h$ over 15\nframes, $\\mathrm{TTC}=-g/\\dot g$,\nslope t-test gate", True)]
    lanes = [("Bird's-eye view", "flat-road warp\nfrom the camera\nmodel", False),
             ("Paint mask", "brightness test, or\nTwinLiteNet+ /\nYOLOPv2 masks", True),
             ("Lane lines", "sliding windows,\nfit $x=az^2+bz+c$\nin metres", False),
             ("Lane tracker", "search near last\nlane, smooth\nover time", False)]
    for row_y, row in ((top_y, objects), (bot_y, lanes)):
        for k, (title, detail, accent) in enumerate(row, start=1):
            block(cols[k], row_y, box_h, title, detail, accent)
        cy = row_y + box_h / 2
        for k in range(5):  # camera -> 1 -> 2 -> 3 -> 4 -> output
            arrow(cols[k] + box_w, cy, cols[k + 1], cy)

    ax.text(cols[1], top_y + box_h + 0.04, "Objects", fontsize=7, color=INK_2, ha="left", va="bottom", style="italic")
    ax.text(cols[1], bot_y + box_h + 0.04, "Lanes", fontsize=7, color=INK_2, ha="left", va="bottom", style="italic")
    save(fig, "fig_pipeline")


def _evaluate_lanes_module():
    """scripts/evaluate/evaluate_lanes.py, loaded by path: its scoring and camera loading are reused as-is."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("evaluate_lanes", paths.ROOT / "scripts" / "evaluate" / "evaluate_lanes.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _polyline(img, pts, colour, thickness, dashed=False, dash=22, gap=14):
    import cv2
    import numpy as np

    pts = np.asarray(pts, dtype=float)
    if len(pts) < 2:
        return
    if not dashed:
        cv2.polylines(img, [pts.astype(np.int32)], False, colour, thickness, cv2.LINE_AA)
        return
    # Walk along the line and draw every other stretch: dash, gap, dash, ...
    seg = np.diff(pts, axis=0)
    lengths = np.hypot(seg[:, 0], seg[:, 1])
    s = np.concatenate([[0.0], np.cumsum(lengths)])
    start = 0.0
    while start < s[-1]:
        stop = min(start + dash, s[-1])
        ts = np.linspace(start, stop, 6)
        xs = np.interp(ts, s, pts[:, 0])
        ys = np.interp(ts, s, pts[:, 1])
        cv2.polylines(img, [np.stack([xs, ys], axis=1).astype(np.int32)], False, colour, thickness, cv2.LINE_AA)
        start = stop + gap


def fig_lanes() -> None:
    """Two KITTI Road scenes, each lane method's ego lane over the labelled one. Runs the lane models (CPU is fine)."""
    import cv2
    import numpy as np

    from sado.lanes.classical import LaneConfig
    from sado.lanes.learned import build_lane_detector, build_segmenter

    ev = _evaluate_lanes_module()
    # Chosen from a per-image scan of all 95 images: each method wins one scene and loses another.
    scenes = [("000044", "(a) Unpainted path, grass edges"),
              ("000087", "(b) No paint, parked cars on the right"),
              ("000084", "(c) Cobblestone verges, dashed centre line")]
    methods = [("classical", "Classical (brightness test)"), ("twinlite", "TwinLiteNet+ masks"), ("hybrid", "Hybrid")]
    segmenter = build_segmenter("twinlite", device="cpu", width=640)  # hybrid uses the same network

    # Height fitted to the tiles (cropped KITTI frames are about 4.5:1), so rows sit close with room for the label.
    fig, axes = plt.subplots(len(scenes), len(methods), figsize=(PAGE_IN, 1.9),
                             gridspec_kw={"wspace": 0.03, "hspace": 0.3})
    for r, (idx, scene_label) in enumerate(scenes):
        image = cv2.imread(str(ev.DATA / "image_2" / f"um_{idx}.png"))
        gt = cv2.imread(str(ev.DATA / "gt_image_2" / f"um_lane_{idx}.png"))
        h, w = image.shape[:2]
        cam = ev.load_camera(ev.DATA / "calib" / f"um_{idx}.txt", w, h)
        top = int(0.27 * h)  # the top quarter is sky and buildings
        for c, (model, title) in enumerate(methods):
            lane = build_lane_detector(model, cam, cfg=LaneConfig(), segmenter=None if model == "classical" else segmenter).detect(image)
            # Both views of the table: BEV weighs every metre of road out to 46 m equally, the image view
            # is dominated by the near road. They can disagree, as in (a).
            bev, img = (ev.finish(x)["f1"] for x in ev.evaluate_image(lane, cam, gt))
            tile = image.copy()
            ego = gt[:, :, 0] > 0  # KITTI Road label: magenta = ego lane
            tile[ego] = (0.55 * tile[ego] + 0.45 * np.array([255, 0, 255])).astype(np.uint8)
            if lane is not None:
                for line in (lane.left, lane.right):
                    pts = [p for z in np.linspace(lane.z_min, lane.z_max, 40)
                           if (p := cam.project_ground(line.x_at(z), z)) is not None]
                    measured = line.confidence > 0
                    # measured line: solid green; line inferred from the lane width: dashed orange
                    _polyline(tile, pts, (60, 230, 60) if measured else (0, 160, 255), 6, dashed=not measured)
            ax = axes[r, c]
            ax.imshow(cv2.cvtColor(tile[top:], cv2.COLOR_BGR2RGB), interpolation="lanczos")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for spine in ax.spines.values():
                spine.set_visible(False)
            f1_text = f"F1  BEV {bev:.2f}  image {img:.2f}" if lane is not None else "no lane found"
            ax.text(0.012, 0.95, f1_text, transform=ax.transAxes, ha="left", va="top", fontsize=6.5, color="white",
                    bbox={"boxstyle": "round,pad=0.18,rounding_size=0.15", "facecolor": "black", "alpha": 0.6, "linewidth": 0})
            if r == 0:
                ax.set_title(title, fontsize=7.5, pad=2.5)
            if c == 0:
                ax.text(0.0, -0.035, scene_label + f"  (um_{idx})", transform=ax.transAxes, ha="left", va="top",
                        fontsize=7, color=INK)
    save(fig, "fig_lanes")


def _load_script(name: str):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, paths.ROOT / "scripts" / "evaluate" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# (drive, frame, panel title, columns to label or None for all). Frames picked from a per-frame scan of the
# 4 tracklet drives (YOLO26m), not by eye: two typical frames and two failure types.
EXAMPLES: list[tuple[str, int, str, tuple[int, int] | None]] = [
    ("0091", 246, "(a) Pedestrians crossing", None),
    ("0005", 52, "(b) Cars and a cyclist", None),
    ("0028", 414, "(c) Cyclist found as person + motorcycle", None),
    ("0091", 114, "(d) Seated person, legs hidden by planters", (950, 1242)),
]
SHOW_TRUE_TTC_MAX_S = 10.0  # beyond this the true TTC is not a warning matter (ttc_real.FAR_TTC_S)


def _run_to_frames(drive: str, frames: set[int]):
    """Run the shipped pipeline from frame 0 (tracking and TTC need history); keep the wanted frames."""
    import cv2

    from sado.core.pipeline import build_pipeline
    from sado.datasets.kitti import KittiSequenceSource, load_camera, load_tracklets
    from sado.detect.base import DetectorConfig
    from sado.eval.matching import match_frame, relevant_truths

    ttc_real = _load_script("ttc_real")
    seq = paths.kitti_drive(drive)
    camera = load_camera(seq.parent, camera_height_m=1.65, pitch_deg=0.0)
    last = max(frames)
    # +3 frames past the last wanted one: the true TTC is a 5-frame fit centred on the frame
    source = KittiSequenceSource(seq, max_frames=last + 1 + ttc_real.TRUTH_HALF_WINDOW + 1)
    info = source.info
    if (camera.width, camera.height) != (info.width, info.height):
        camera = camera.scaled(info.width, info.height)
    gt = load_tracklets(seq / "tracklet_labels.xml")
    pipe = build_pipeline(source_width=info.width, source_height=info.height,
                          detector_cfg=DetectorConfig(model="yolo26m.pt", device="cpu"), camera=camera)
    times, kept = [], {}
    for frame, out in pipe.run(source):
        times.append(frame.t_capture)
        if frame.index in frames:
            res = match_frame(relevant_truths(gt.get(frame.index, [])), out.objects, camera)
            kept[frame.index] = (cv2.cvtColor(frame.image, cv2.COLOR_BGR2RGB), res, list(out.objects))
    truth = ttc_real.truth_table(gt, times)
    return camera, kept, truth, ttc_real.near_face_range


KITTI_NAMES = {"Cyclist": "cyclist", "Van": "van", "Person (sitting)": "seated person", "Pedestrian": "person"}


def _place_label(ax, renderer, placed, x, y, text, *, below=False, below_y=None, **kw):
    """Put a label at a box corner; if it hits another label or the frame edge, slide it and draw a leader.

    Labels go above the box (anchor y) and stack upward on a collision; with no room at the top they move under
    the box (below_y) and stack downward. The axes must already have their final shape (apply_aspect).
    """
    t = ax.text(x, y, text, ha="left", va="top" if below else "bottom", clip_on=False, **kw)
    anchor = (x, y)
    frame = ax.get_window_extent(renderer)
    to_data = ax.transData.inverted()
    for _ in range(30):
        bb = t.get_window_extent(renderer).padded(2)
        dx = min(0.0, frame.x1 - bb.x1) + max(0.0, frame.x0 - bb.x0)
        hit = next((q for q in placed if bb.overlaps(q)), None)
        dy = 0.0 if hit is None else (hit.y1 - bb.y0 + 1) if not below else (hit.y0 - bb.y1 - 1)  # display y is up
        if not below and bb.y1 + dy > frame.y1:  # no room above: restart under the box
            below = True
            t.set_va("top")
            t.set_position((x, below_y if below_y is not None else y))
            anchor = t.get_position()
            continue
        if bb.y0 + dy < frame.y0:
            dy = frame.y0 - bb.y0
        if dx == 0.0 and dy == 0.0:
            break
        pos = ax.transData.transform(t.get_position())
        t.set_position(to_data.transform((pos[0] + dx, pos[1] + dy)))
    placed.append(t.get_window_extent(renderer).padded(2))
    tx, ty = t.get_position()
    if abs(tx - anchor[0]) + abs(ty - anchor[1]) > 6:
        ax.plot([anchor[0], tx], [anchor[1], ty], color="white", linewidth=0.5, alpha=0.9, solid_capstyle="round")
    return t


def fig_examples() -> None:
    """Annotated KITTI frames.

    Blue: matched, SADO's distance and TTC above the lidar truth (in brackets). Grey: an unmatched detection that
    fits a missed label under another class of the same kind (EXPERIMENTS.md M5; every such box is drawn, where
    the metric counts one). Dashed: the missed label, drawn from its 3D box. Detections with no label in range are
    not drawn; in (d) only the bench area is labelled.
    """
    from dataclasses import replace

    from matplotlib.patches import Rectangle

    from sado.eval.matching import match_frame, same_kind

    by_drive: dict[str, set[int]] = {}
    for drive, frame, _, _ in EXAMPLES:
        by_drive.setdefault(drive, set()).add(frame)
    runs = {d: _run_to_frames(d, f) for d, f in by_drive.items()}

    fig, axes = plt.subplots(2, 2, figsize=(PAGE_IN, 2.5), gridspec_kw={"wspace": 0.03, "hspace": 0.2})
    renderer = fig.canvas.get_renderer()
    style = {"fontsize": 5.8, "color": "white", "linespacing": 1.1,
             "bbox": {"boxstyle": "round,pad=0.16,rounding_size=0.12", "facecolor": "black", "alpha": 0.62,
                      "linewidth": 0}}
    for ax, (drive, frame, title, cols) in zip(axes.flat, EXAMPLES, strict=True):
        camera, kept, truth, near_face = runs[drive]
        image, res, reported = kept[frame]
        ax.imshow(image, interpolation="lanczos")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(f"{title}  (drive {drive}, frame {frame})", fontsize=7, loc="left", pad=2.5)
        ax.apply_aspect()  # final axes shape now, so label collision checks use the real layout
        shown = (lambda u: True) if cols is None else (lambda u, c=cols: c[0] <= u <= c[1])
        placed: list = []

        # Matched objects, nearest first so their labels get the best spots.
        for m in sorted(res.matches, key=lambda m: near_face(m.truth)):
            o, t = m.reported, m.truth
            x1, y1, x2, y2 = o.track.bbox.as_tuple()
            if not shown((x1 + x2) / 2):
                continue
            ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=BLUE, linewidth=1.0))
            z_true, _, ttc_true = truth.get((t.track_id, frame), (near_face(t), None, None))
            est = "-" if o.distance_m is None else f"{o.distance_m:.1f} m"
            if o.ttc_s is not None:
                est += f", {o.ttc_s:.1f} s"
            show_ttc = ttc_true is not None and ttc_true <= SHOW_TRUE_TTC_MAX_S
            ref = f"({z_true:.1f} m" + (f", {ttc_true:.1f} s)" if show_ttc else ")")
            _place_label(ax, renderer, placed, x1, y1 - 3, est + "\n" + ref, below_y=y2 + 3, **style)

        used = {id(m.reported) for m in res.matches}
        for t in res.missed:
            z = near_face(t)
            base = camera.project_ground(t.x_m, z)
            if base is None or z <= 0 or not shown(base[0]):
                continue
            # Found under another class of the same kind? Same column and size rules as match_frame.
            for o in reported:
                if (id(o) in used or not same_kind(o.track.class_name, t.coco_class)
                        or not match_frame([replace(t, coco_class=o.track.class_name)], [o], camera).matches):
                    continue
                used.add(id(o))
                x1, y1, x2, y2 = o.track.bbox.as_tuple()
                ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="#d9d8d3", linewidth=1.0))
                est = f"{o.track.class_name}, " + ("-" if o.distance_m is None else f"{o.distance_m:.1f} m")
                _place_label(ax, renderer, placed, x2 + 2, y1 - 3, est, below_y=y2 + 3, **style)
            # The label's outline from its 3D box: base on the road at the near face, size by the pinhole model.
            h_px, w_px = camera.fy * t.height_m / z, camera.fx * t.width_m / z
            u, v = base
            ax.add_patch(Rectangle((u - w_px / 2, v - h_px), w_px, h_px, fill=False, edgecolor=ORANGE,
                                   linewidth=1.0, linestyle=(0, (2.5, 1.5))))
            name = KITTI_NAMES.get(t.kitti_class, t.kitti_class.lower())
            _place_label(ax, renderer, placed, u - w_px / 2, v + 3, f"label: {name}, {z:.1f} m", below=True, **style)
    save(fig, "fig_examples")


FIGURES = {"ttc": fig_ttc, "pipeline": fig_pipeline, "lanes": fig_lanes, "examples": fig_examples}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=sorted(FIGURES), action="append")
    args = ap.parse_args()
    for name in args.only or FIGURES:
        FIGURES[name]()


if __name__ == "__main__":
    main()

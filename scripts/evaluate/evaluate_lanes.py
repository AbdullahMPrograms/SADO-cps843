"""Score the lane detector against KITTI Road `um_lane` labels.

KITTI Road gives 95 urban images where a person painted the ego lane by hand.
Each image also has its own calibration, including the road plane, so camera
height and pitch are measured per image, not guessed.

Metrics (higher is better, 1.0 = perfect):
    F1   the KITTI Road benchmark's main metric (2*precision*recall / (precision+recall))
    IoU  overlap of predicted and labelled ego lane, same idea as box IoU

Both are computed in two views:
    BEV  bird's-eye view, x in [-10, 10] m, z in [6, 46] m: the official KITTI Road area.
         Every square metre of road counts the same, near or far.
    img  the camera image. Near road has many more pixels, so this view rewards near accuracy.

Baseline: a straight 3.5 m lane centred on the car. That is what SADO assumed
before lane detection. Lane detection must beat it to be worth its cost.

Splits: tune on even-numbered images, report odd-numbered images separately,
so the reported number is not just the result of tuning on the same images.

    python scripts/evaluate/evaluate_lanes.py                       # classical detector
    python scripts/evaluate/evaluate_lanes.py --model twinlite      # TwinLiteNet+ road and lane masks
    python scripts/evaluate/evaluate_lanes.py --model yolopv2 --save-images   # overlays -> data/outputs/images/kitti_road_<model>/
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from sado import paths
from sado.core.types import LaneEstimate, LaneLine
from sado.depth.camera import CameraModel
from sado.lanes.classical import LaneConfig
from sado.lanes.learned import LANE_MODELS, build_lane_detector, build_segmenter

DATA = paths.KITTI_ROAD
BEV_X = (-10.0, 10.0)
BEV_Z = (6.0, 46.0)
BEV_STEP = 0.1


def load_camera(calib_path: Path, width: int, height: int) -> CameraModel:
    """Camera from KITTI Road calibration: P2 for intrinsics, Tr_cam_to_road for height and pitch."""
    vals: dict[str, np.ndarray] = {}
    for line in calib_path.read_text(encoding="utf-8").splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            vals[k.strip()] = np.array([float(t) for t in v.split()])
    p2 = vals["P2"].reshape(3, 4)
    road = vals["Tr_cam_to_road"].reshape(3, 4)
    # Row 1 of Tr_cam_to_road gives the road "down" axis in camera coords, and its offset is
    # minus the camera height. Camera pitched down by theta has down axis (0, cos, sin).
    n = road[1, :3]
    height_m = -road[1, 3] / np.linalg.norm(n)
    pitch_deg = math.degrees(math.atan2(n[2], n[1]))
    return CameraModel(
        fx=p2[0, 0], fy=p2[1, 1], cx=p2[0, 2], cy=p2[1, 2],
        width=width, height=height, height_m=float(height_m), pitch_deg=pitch_deg,
    )


def straight_lane(width_m: float = 3.5) -> LaneEstimate:
    h = width_m / 2.0
    return LaneEstimate(LaneLine(0, 0, -h, 0.0), LaneLine(0, 0, h, 0.0), z_min=BEV_Z[0], z_max=BEV_Z[1])


def in_lane(lane: LaneEstimate | None, x: np.ndarray, z: np.ndarray) -> np.ndarray:
    if lane is None:
        return np.zeros(x.shape, dtype=bool)
    return (x >= lane.left.x_at(z)) & (x <= lane.right.x_at(z))  # type: ignore[arg-type]


def score(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    tp = float(np.count_nonzero(pred & gt))
    fp = float(np.count_nonzero(pred & ~gt))
    fn = float(np.count_nonzero(~pred & gt))
    return {"tp": tp, "fp": fp, "fn": fn}


def finish(c: dict[str, float]) -> dict[str, float]:
    p = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
    r = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    iou = c["tp"] / (c["tp"] + c["fp"] + c["fn"]) if c["tp"] + c["fp"] + c["fn"] else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4), "iou": round(iou, 4)}


def evaluate_image(lane, cam: CameraModel, gt_img: np.ndarray) -> tuple[dict, dict]:
    ego = gt_img[:, :, 0] > 0           # magenta (B channel set) = ego lane
    labelled = gt_img[:, :, 2] > 0      # red or magenta = labelled; black = do not care

    # --- BEV: sample a 0.1 m grid of road points, look up each one's label in the image
    xs = np.arange(BEV_X[0], BEV_X[1], BEV_STEP) + BEV_STEP / 2
    zs = np.arange(BEV_Z[0], BEV_Z[1], BEV_STEP) + BEV_STEP / 2
    X, Z = np.meshgrid(xs, zs)
    theta = math.radians(cam.pitch_deg)
    y_c = math.cos(theta) * cam.height_m - math.sin(theta) * Z
    z_c = math.sin(theta) * cam.height_m + math.cos(theta) * Z
    u = np.round(cam.cx + cam.fx * X / z_c).astype(int)
    v = np.round(cam.cy + cam.fy * y_c / z_c).astype(int)
    h, w = ego.shape
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    uu, vv = np.clip(u, 0, w - 1), np.clip(v, 0, h - 1)
    valid = inside & labelled[vv, uu]
    bev = score(in_lane(lane, X, Z)[valid], ego[vv, uu][valid])

    # --- image: every labelled pixel below the horizon, turned into a road point
    vs, us = np.nonzero(labelled)
    pred = np.zeros(len(vs), dtype=bool)
    if lane is not None:
        # same maths as CameraModel.ground_point, vectorised over all pixels
        dx = (us - cam.cx) / cam.fx
        dy = (vs - cam.cy) / cam.fy
        wy = math.cos(theta) * dy + math.sin(theta)
        wz = -math.sin(theta) * dy + math.cos(theta)
        ok = wy > 1e-6
        t = np.where(ok, cam.height_m / np.where(ok, wy, 1.0), 0.0)
        gx, gz = t * dx, t * wz
        pred = ok & in_lane(lane, gx, gz) & (gz <= BEV_Z[1])
    img = score(pred, ego[vs, us])
    return bev, img


def draw_lane(image: np.ndarray, lane: LaneEstimate | None, cam: CameraModel, gt_img: np.ndarray) -> np.ndarray:
    out = image.copy()
    ego = gt_img[:, :, 0] > 0
    out[ego] = (0.6 * out[ego] + 0.4 * np.array([255, 0, 255])).astype(np.uint8)
    if lane is not None:
        for line in (lane.left, lane.right):
            pts = []
            for z in np.linspace(lane.z_min, lane.z_max, 30):
                p = cam.project_ground(line.x_at(z), z)
                if p is not None:
                    pts.append((int(p[0]), int(p[1])))
            colour = (0, 255, 0) if line.confidence > 0 else (0, 200, 255)
            cv2.polylines(out, [np.array(pts, np.int32)], False, colour, 2, cv2.LINE_AA)
    return out


def run(
    cfg: LaneConfig,
    save_images: bool = False,
    verbose: bool = True,
    model: str = "classical",
    width: int = 640,
    device: str = "cpu",
) -> dict:
    gts = sorted(DATA.glob("gt_image_2/um_lane_*.png"))
    if not gts:
        raise SystemExit(f"no labels at {DATA}. Download data_road.zip into data/datasets/kitti_road/ first.")
    out_dir = paths.IMAGES / f"kitti_road_{model}"
    # the network is loaded once; only the camera changes from image to image
    segmenter = None if model == "classical" else build_segmenter("twinlite" if model == "hybrid" else model, device=device, width=width)
    times: list[float] = []
    if save_images:
        out_dir.mkdir(parents=True, exist_ok=True)

    totals: dict[str, dict[str, dict[str, float]]] = {}
    found = {"even": 0, "odd": 0}
    counts = {"even": 0, "odd": 0}
    for gt_path in gts:
        idx = gt_path.stem.split("_")[-1]
        split = "even" if int(idx) % 2 == 0 else "odd"
        image = cv2.imread(str(DATA / "image_2" / f"um_{idx}.png"))
        gt_img = cv2.imread(str(gt_path))
        h, w = image.shape[:2]
        cam = load_camera(DATA / "calib" / f"um_{idx}.txt", w, h)

        detector = build_lane_detector(model, cam, cfg=cfg, segmenter=segmenter)
        t0 = time.perf_counter()
        lane = detector.detect(image)
        times.append((time.perf_counter() - t0) * 1000.0)
        counts[split] += 1
        found[split] += lane is not None

        for name, est in (("sado", lane), ("baseline", straight_lane())):
            bev, img = evaluate_image(est, cam, gt_img)
            for view, c in (("bev", bev), ("img", img)):
                for key in (f"{split}", "all"):
                    acc = totals.setdefault(f"{name}/{view}/{key}", {"tp": 0.0, "fp": 0.0, "fn": 0.0})
                    for k in acc:
                        acc[k] += c[k]

        if save_images:
            cv2.imwrite(str(out_dir / f"um_{idx}.png"), draw_lane(image, lane, cam, gt_img))

    report = {k: finish(v) for k, v in sorted(totals.items())}
    report["found_rate"] = {
        s: round(found[s] / counts[s], 3) for s in counts
    } | {"all": round(sum(found.values()) / sum(counts.values()), 3)}
    report["ms_per_image"] = round(float(np.median(times)), 1)
    if verbose:
        print(f"{'':22s} {'precision':>9s} {'recall':>7s} {'F1':>7s} {'IoU':>7s}")
        for k, v in report.items():
            if k in ("found_rate", "ms_per_image"):
                continue
            print(f"{k:22s} {v['precision']:9.3f} {v['recall']:7.3f} {v['f1']:7.3f} {v['iou']:7.3f}")
        print(f"lane found in: {report['found_rate']}   median {report['ms_per_image']} ms per image ({device})")
        if save_images:
            print(f"overlays -> {out_dir}  (magenta = label, green = measured line, orange = inferred line)")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--save-images", action="store_true")
    ap.add_argument("--model", choices=LANE_MODELS, default="classical")
    ap.add_argument("--width", type=int, default=640, help="network input width (learned models)")
    ap.add_argument("--device", default="cpu", help="cpu | cuda (cuda means ROCm on this machine)")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()
    report = run(LaneConfig(), save_images=args.save_images, model=args.model, width=args.width, device=args.device)
    if args.json is None:
        args.json = paths.REPORTS / f"lanes_kitti_road_{args.model}.json"
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"report -> {args.json}")


if __name__ == "__main__":
    main()

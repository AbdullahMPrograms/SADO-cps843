"""Fit SADO's range parameters from labelled data.

Two things in the range stack are guesses that data can replace.

1. Per-class object height priors. The defaults were textbook figures and were
   badly wrong for real traffic: the car prior was 1.50 m against a measured
   1.83 m, and the bicycle prior was 1.10 m (the bike alone) against 1.75 m
   (bike plus rider). Those errors pass straight into every distance.

2. Effective camera height and pitch for the ground-plane estimator. The
   nominal mounting height is not the right number to use, because the fitted
   value also absorbs detector box bias -- a detector whose boxes stop short
   of the true ground contact point behaves like a camera mounted lower.

METHOD -- and the important part: this script fits on ONE sequence and the
evaluation runs on a DIFFERENT one. Fitting and testing on the same footage
would report flattering numbers that mean nothing. Always keep the split.

Usage:
    python scripts/setup/calibrate_kitti.py \
        --fit-sequence  data/datasets/kitti/2011_09_26/2011_09_26_drive_0005_sync \
        --out data/outputs/reports/kitti_calibration.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from sado import paths
from sado.core.pipeline import build_pipeline
from sado.datasets.kitti import KittiSequenceSource, load_camera, load_tracklets
from sado.depth.camera import CameraModel
from sado.detect.base import DetectorConfig
from sado.eval.matching import match_frame, relevant_truths


def collect_matches(args, camera: CameraModel):
    """Run detection on the fit sequence and pair boxes with lidar truth."""
    source = KittiSequenceSource(args.fit_sequence, max_frames=args.max_frames)
    gt_by_frame = load_tracklets(args.fit_sequence / "tracklet_labels.xml")

    pipeline = build_pipeline(
        source_width=source.info.width,
        source_height=source.info.height,
        detector_cfg=DetectorConfig(model=args.model, imgsz=args.imgsz, device=args.device),
        camera=camera,
    )
    pipeline.detector.warmup(source.info.height, source.info.width)

    rows = []  # (class, box_height_px, u_bottom, v_bottom, true_z)
    for frame, out in pipeline.run(source):
        # require_unoccluded: bad samples corrupt a fit, unlike a recall count.
        gts = relevant_truths(gt_by_frame.get(frame.index, []), require_unoccluded=True)
        for m in match_frame(gts, out.objects, camera).matches:
            b = m.reported.track.bbox
            # Skip boxes clipped by the frame edge: their geometry is invalid
            # and including them would corrupt the fit.
            if b.y1 <= 4 or b.y2 >= camera.height - 4:
                continue
            u, v = b.bottom_center
            rows.append((m.truth.coco_class, b.height, u, v, m.truth.z_m))
    return rows


def fit_height_priors(rows) -> dict[str, float]:
    """Fit H per class so that Z = fy*H/h_px matches lidar truth.

    For each sample, the implied height is H_i = z_i * h_px_i / fy. We take the
    median of those, not the mean, because a handful of bad matches would drag
    a mean badly and the median ignores them.
    """
    implied: dict[str, list[float]] = defaultdict(list)
    for cls, h_px, _u, _v, z in rows:
        if h_px > 1:
            implied[cls].append(z * h_px)  # divided by fy later
    return implied


def fit_ground_plane(rows, camera: CameraModel) -> tuple[float, float, float]:
    """Fit effective camera height and pitch by minimising range error.

    Returns (height_m, pitch_deg, mean_abs_pct_error_after_fit).
    """
    samples = [(u, v, z) for _c, _h, u, v, z in rows]
    if len(samples) < 20:
        raise RuntimeError(f"not enough samples to fit ground plane: {len(samples)}")

    def loss(params: np.ndarray) -> float:
        h, pitch = float(params[0]), float(params[1])
        if not (0.3 < h < 4.0) or not (-15.0 < pitch < 15.0):
            return 1e6
        cam = CameraModel(
            fx=camera.fx, fy=camera.fy, cx=camera.cx, cy=camera.cy,
            width=camera.width, height=camera.height, height_m=h, pitch_deg=pitch,
        )
        errs = []
        for u, v, z_true in samples:
            z = cam.distance_from_ground(u, v)
            if z is None or z <= 0:
                errs.append(1.0)
                continue
            errs.append(abs(z - z_true) / z_true)
        return float(np.mean(errs))

    best = minimize(
        loss,
        x0=np.array([camera.height_m, camera.pitch_deg]),
        method="Nelder-Mead",
        options={"xatol": 1e-3, "fatol": 1e-5, "maxiter": 400},
    )
    h, pitch = float(best.x[0]), float(best.x[1])
    return h, pitch, float(best.fun) * 100.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fit-sequence", type=Path,
                    default=paths.kitti_drive("0005"))
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--cam-height", type=float, default=1.65)
    ap.add_argument("--out", type=Path, default=paths.REPORTS / "kitti_calibration.json")
    args = ap.parse_args()

    camera = load_camera(args.fit_sequence.parent, camera_height_m=args.cam_height)
    src = KittiSequenceSource(args.fit_sequence, max_frames=1)
    if (camera.width, camera.height) != (src.info.width, src.info.height):
        camera = camera.scaled(src.info.width, src.info.height)

    print(f"fitting on {args.fit_sequence.name} with {args.model}")
    rows = collect_matches(args, camera)
    print(f"collected {len(rows)} clean matched samples\n")

    # --- height priors ---
    implied = fit_height_priors(rows)
    priors: dict[str, float] = {}
    print("HEIGHT PRIORS (fitted)")
    print(f"  {'class':<10} {'n':>5} {'fitted H':>9} {'p25':>7} {'p75':>7}")
    for cls, vals in sorted(implied.items()):
        v = np.array(vals) / camera.fy
        if len(v) < 15:
            print(f"  {cls:<10} {len(v):5d}   (too few samples, keeping default)")
            continue
        priors[cls] = float(np.median(v))
        print(f"  {cls:<10} {len(v):5d} {np.median(v):9.2f} "
              f"{np.percentile(v, 25):7.2f} {np.percentile(v, 75):7.2f}")

    # --- ground plane ---
    h_fit, pitch_fit, err = fit_ground_plane(rows, camera)
    print(f"\nGROUND PLANE (fitted)")
    print(f"  camera height {args.cam_height:.2f} m -> {h_fit:.2f} m")
    print(f"  pitch          0.00 deg -> {pitch_fit:+.2f} deg")
    print(f"  mean |error| after fit: {err:.1f}%")
    print("  note: the fitted height also absorbs detector box bias, so it is")
    print("        an EFFECTIVE value, not a tape measurement.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "_source": f"fitted on {args.fit_sequence.name} with {args.model}",
                "_warning": "Evaluate on a DIFFERENT sequence than this one.",
                "height_priors_m": priors,
                "camera_height_m": round(h_fit, 3),
                "camera_pitch_deg": round(pitch_fit, 3),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()

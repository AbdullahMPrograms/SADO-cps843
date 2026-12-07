"""Side-by-side video of every lane detector on one KITTI drive, with the true path drawn on each.

Each detector is one panel, stacked top to bottom, from its run video
(data/outputs/videos/kitti_<drive>_<detector>.mp4, made by `sado kitti --save`). On every panel:

    white dotted line   where the car REALLY went in the next 30 m (GPS/IMU, sado/eval/path_truth.py)
    label               detector name, and this frame's path error at 30 m ahead
                        (predicted path - true path; + = predicted path is right of the truth)

So you can see which detector's green path follows the white line. Frames with no truth
(car stopped, or turning at an intersection) show "no truth".

    python scripts/visualize/compare_videos.py 0028
    python scripts/visualize/compare_videos.py 0028 --start 20 --end 60      # one part of the drive
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from sado import paths
from sado.datasets.kitti import load_camera
from sado.eval.lane_metrics import path_x
from sado.eval.path_truth import PathTruth

DETECTORS = ("classical", "twinlite", "yolopv2", "hybrid")
NAMES = {"classical": "Classical", "twinlite": "TwinLiteNet+", "yolopv2": "YOLOPv2", "hybrid": "Hybrid (default)"}
TRUTH_Z = np.arange(6.0, 30.5, 1.0)  # the truth line is drawn from 6 m (the nearest visible road) to 30 m
CHECK_Z = 30.0
LABEL_H = 34


def open_writer(path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    # H.264 plays in browsers and most players; mp4v is the fallback that always works in OpenCV.
    for codec in ("avc1", "H264", "mp4v"):
        w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if w.isOpened():
            return w
    raise SystemExit(f"OpenCV cannot write {path}")


def draw_truth(img: np.ndarray, camera, lateral: list[float | None]) -> None:
    pts = []
    for z, x in zip(TRUTH_Z, lateral):
        if x is None:
            break
        uv = camera.project_ground(x, float(z))
        if uv is not None:
            pts.append((int(round(uv[0])), int(round(uv[1]))))
    for k, p in enumerate(pts):
        cv2.circle(img, p, 4 if k % 2 == 0 else 2, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, p, 5 if k % 2 == 0 else 3, (0, 0, 0), 1, cv2.LINE_AA)


def label(width: int, text: str, err: float | None) -> np.ndarray:
    bar = np.full((LABEL_H, width, 3), 30, np.uint8)
    cv2.putText(bar, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    if err is None:
        msg, colour = "no truth this frame", (160, 160, 160)
    else:
        # green below 0.3 m, amber below 0.8 m, red above
        colour = (80, 200, 80) if abs(err) < 0.3 else (0, 180, 255) if abs(err) < 0.8 else (60, 60, 230)
        msg = f"path error at {CHECK_Z:.0f} m: {err:+.2f} m"
    (tw, _), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.putText(bar, msg, (width - tw - 10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2, cv2.LINE_AA)
    return bar


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("drive", help="KITTI drive number, e.g. 0028")
    ap.add_argument("--start", type=int, default=0, help="first frame")
    ap.add_argument("--end", type=int, default=None, help="last frame (excluded)")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    seq = paths.kitti_drive(args.drive)
    truth = PathTruth(seq)
    dets = [d for d in DETECTORS if paths.run_video(args.drive, d).exists()]
    if not dets:
        raise SystemExit(f"no run videos for drive {args.drive} in {paths.VIDEOS}")
    caps = {d: cv2.VideoCapture(str(paths.run_video(args.drive, d))) for d in dets}
    logs = {d: [json.loads(x)["lanes"] for x in paths.run_log(args.drive, d).read_text().splitlines() if x]
            for d in dets}

    first = caps[dets[0]]
    w, h = int(first.get(cv2.CAP_PROP_FRAME_WIDTH)), int(first.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = first.get(cv2.CAP_PROP_FPS) or 10.0
    n = min(int(c.get(cv2.CAP_PROP_FRAME_COUNT)) for c in caps.values())
    end = min(args.end or n, n)
    camera = load_camera(seq.parent)
    if (camera.width, camera.height) != (w, h):
        camera = camera.scaled(w, h)

    out = args.out or paths.COMPARISONS / f"compare_{args.drive}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = open_writer(out, fps, (w, (h + LABEL_H) * len(dets)))
    for c in caps.values():
        c.set(cv2.CAP_PROP_POS_FRAMES, args.start)
    for i in range(args.start, end):
        lateral = truth.lateral_at(i, tuple(float(z) for z in TRUTH_Z))
        t_check = truth.lateral_at(i, (CHECK_Z,))[0]
        panels = []
        for d in dets:
            ok, img = caps[d].read()
            if not ok:
                break
            draw_truth(img, camera, lateral)
            err = None if t_check is None else path_x(logs[d][i], CHECK_Z) - t_check
            panels += [label(w, NAMES[d], err), img]
        if len(panels) != 2 * len(dets):
            break
        writer.write(np.vstack(panels))
    writer.release()
    print(f"{out}  ({end - args.start} frames, {len(dets)} detectors)")


if __name__ == "__main__":
    main()

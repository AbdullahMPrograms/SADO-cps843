"""W6: compare trackers on identity stability and speed, same detections for all.

Detector runs ONCE per drive (YOLO26m, imgsz 640, conf 0.10, SADO classes).
Every tracker then receives the same per-frame detections:
  SADO      IouTracker (sado/track/iou_tracker.py), SADO per-class thresholds
  SORT*     Ultralytics BYTETracker with the low-score stage off and no score
            fusion = Kalman + IoU + Hungarian, i.e. SORT's design. Same input as SADO.
  ByteTrack Ultralytics defaults, also given the 0.10-0.25 low-score boxes
  BoT-SORT  Ultralytics defaults (camera-motion compensation, no ReID), same as ByteTrack
Truth: KITTI tracklets (object identity per frame). Matching: sado.eval.matching.
"""
import json
import sys
import time
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
from ultralytics import YOLO
from ultralytics.engine.results import Boxes
from ultralytics.trackers.bot_sort import BOTSORT
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import YAML, IterableSimpleNamespace
from ultralytics.utils.checks import check_yaml

from sado.core.types import BBox, Detection
from sado.datasets.kitti import KittiSequenceSource, load_camera, load_tracklets
from sado.detect.base import DEFAULT_CLASSES, DetectorConfig
from sado.eval.matching import match_frame, relevant_truths
from sado.paths import MODELS, REPORTS, kitti_drive
from sado.track.iou_tracker import IouTracker

sys.stdout.reconfigure(encoding="utf-8")
DRIVES = sys.argv[1:] or ["0091", "0005"]
DEV = "cuda"
FPS = 10  # KITTI raw
cfg = DetectorConfig()


def sado_keep(name, conf):
    return conf >= cfg.class_conf.get(name, cfg.conf)


def yaml_args(name, **over):
    a = YAML.load(check_yaml(name))
    a.update(over)
    return IterableSimpleNamespace(**a)


def as_reported(rows):
    """Wrap tracker output rows (x1,y1,x2,y2,id,cls_name) for match_frame."""
    return [SimpleNamespace(track=SimpleNamespace(
        class_name=n, bbox=BBox(x1, y1, x2, y2), track_id=tid)) for x1, y1, x2, y2, tid, n in rows]


model = YOLO(str(MODELS / "yolo26m.pt"))
names = model.names
ids = [k for k, v in names.items() if v in DEFAULT_CLASSES]
report = {}

for drive in DRIVES:
    seq = kitti_drive(drive)
    camera = load_camera(seq.parent, camera_height_m=1.65)
    src = KittiSequenceSource(seq)
    if (camera.width, camera.height) != (src.info.width, src.info.height):
        camera = camera.scaled(src.info.width, src.info.height)
    gt = load_tracklets(seq / "tracklet_labels.xml")

    frames = []  # (image, det array Nx6 [x1,y1,x2,y2,conf,cls])
    for fr in src:
        r = model.predict(fr.image, imgsz=640, conf=0.10, classes=ids, device=DEV, verbose=False)[0]
        d = r.boxes.data.cpu().numpy() if r.boxes is not None else np.zeros((0, 6))
        frames.append((fr.image, d))
    shape = frames[0][0].shape[:2]

    trackers = {
        "SADO": ("sado", None, True),
        "SORT*": ("ultra", lambda: BYTETracker(yaml_args("bytetrack.yaml", track_low_thresh=0.25,
                                                         fuse_score=False)), True),
        "ByteTrack": ("ultra", lambda: BYTETracker(yaml_args("bytetrack.yaml")), False),
        "BoT-SORT": ("ultra", lambda: BOTSORT(yaml_args("botsort.yaml")), False),
    }
    report[drive] = {}
    for tname, (kind, make, sado_input) in trackers.items():
        trk = IouTracker() if kind == "sado" else make()
        assigned = defaultdict(list)  # gt track id -> predicted ids over time
        all_pred_ids, matched_pred_ids = set(), set()
        n_truth = n_hit = 0
        ms = []
        for fi, (img, d) in enumerate(frames):
            if sado_input:
                d = np.array([r for r in d if sado_keep(names[int(r[5])], r[4])]).reshape(-1, 6)
            t0 = time.perf_counter()
            if kind == "sado":
                dets = [Detection(BBox(*map(float, r[:4])), int(r[5]), names[int(r[5])], float(r[4]))
                        for r in d]
                out = [(t.bbox.x1, t.bbox.y1, t.bbox.x2, t.bbox.y2, t.track_id, t.class_name)
                       for t in trk.update(dets)]
            else:
                res = trk.update(Boxes(d.copy(), shape), img)
                out = [(r[0], r[1], r[2], r[3], int(r[4]), names[int(r[6])]) for r in res]
            ms.append((time.perf_counter() - t0) * 1000)
            all_pred_ids |= {o[4] for o in out}
            truths = relevant_truths(gt.get(fi, []))
            m = match_frame(truths, as_reported(out), camera)
            n_truth += len(truths)
            n_hit += len(m.matches)
            for mm in m.matches:
                assigned[mm.truth.track_id].append(mm.reported.track.track_id)
                matched_pred_ids.add(mm.reported.track.track_id)
        idsw = sum(sum(a != b for a, b in zip(v, v[1:])) for v in assigned.values())
        # Switches per 100 matched object-frames: a tracker that covers more
        # frames has more chances to switch, so raw counts are not comparable.
        report[drive][tname] = {
            "id_switches": int(idsw),
            "matched_object_frames": int(n_hit),
            "idsw_per_100": 100.0 * idsw / max(n_hit, 1),
            "ids_per_object": float(np.mean([len(set(v)) for v in assigned.values()])),
            "objects_tracked": len(assigned),
            "coverage_pct": 100.0 * n_hit / max(n_truth, 1),
            "unmatched_track_ids": len(all_pred_ids - matched_pred_ids),
            "ms_mean": float(np.mean(ms)), "ms_p95": float(np.percentile(ms, 95)),
        }
    report[drive]["_truth_object_frames"] = int(n_truth)

    print(f"\n=== drive {drive}: {len(frames)} frames, {n_truth} truth object-frames ===")
    print(f"{'tracker':<10}{'ID sw':>7}{'/100':>7}{'IDs/obj':>9}{'objs':>6}{'cover%':>8}"
          f"{'extra IDs':>10}{'ms':>7}{'p95':>7}")
    for t, s in report[drive].items():
        if t.startswith("_"):
            continue
        print(f"{t:<10}{s['id_switches']:>7}{s['idsw_per_100']:>7.1f}{s['ids_per_object']:>9.2f}"
              f"{s['objects_tracked']:>6}{s['coverage_pct']:>8.1f}{s['unmatched_track_ids']:>10}"
              f"{s['ms_mean']:>7.2f}{s['ms_p95']:>7.2f}")

REPORTS.mkdir(parents=True, exist_ok=True)
(REPORTS / "tracker_compare.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(f"\nwrote {REPORTS / 'tracker_compare.json'}")

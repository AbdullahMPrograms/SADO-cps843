"""Teaching tool: follow ONE object through every stage of the pipeline.

Run this to see, for a single frame, exactly what each stage adds. It prints
the same physical object six times, once per data type, so the difference
between a Detection, a Track and a RangedObject becomes concrete.

Usage:
    python scripts/visualize/show_one_frame.py
    python scripts/visualize/show_one_frame.py --frame 104 --class person
"""

from __future__ import annotations

import argparse
from pathlib import Path

from sado import paths
from sado.core.pipeline import build_pipeline
from sado.datasets.kitti import KittiSequenceSource, load_camera
from sado.detect.base import DetectorConfig

LINE = "-" * 72


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sequence", type=Path,
                    default=paths.kitti_drive("0091"))
    ap.add_argument("--frame", type=int, default=104, help="which frame to inspect")
    ap.add_argument("--klass", default="person", help="which class to follow")
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    camera = load_camera(args.sequence.parent, camera_height_m=1.65)
    source = KittiSequenceSource(args.sequence, max_frames=args.frame + 1)
    info = source.info
    if (camera.width, camera.height) != (info.width, info.height):
        camera = camera.scaled(info.width, info.height)

    pipeline = build_pipeline(
        source_width=info.width,
        source_height=info.height,
        detector_cfg=DetectorConfig(model=args.model, device=args.device),
        camera=camera,
    )

    print(f"\nFollowing the first '{args.klass}' in frame {args.frame} "
          f"of {args.sequence.name}\n")

    # The pipeline must run from the start, because tracking and
    # time-to-collision both need history. You cannot jump to frame 104.
    frame = out = None
    for frame, out in pipeline.run(source):
        if frame.index == args.frame:
            break
    if out is None:
        print("no frames processed")
        return

    # --- 1. FRAME -----------------------------------------------------
    print(LINE)
    print("1. Frame -- a picture with a clock")
    print(LINE)
    print(f"   index      {frame.index}")
    print(f"   t_capture  {frame.t_capture:.3f} s   <- real timestamp, not index/fps")
    print(f"   image      {frame.width} x {frame.height} pixels")

    # --- 2. DETECTION -------------------------------------------------
    detections = pipeline.detector.detect(frame.image)

    # Pick the best-established object of this class to follow: most frames
    # seen, and currently visible rather than predicted. Then find the
    # DETECTION that belongs to that same track, by box overlap. Picking the
    # "first" of each separately would follow two different objects.
    candidates = [
        o for o in out.objects
        if o.track.class_name == args.klass and not o.track.is_coasting
    ]
    if not candidates:
        candidates = [o for o in out.objects if o.track.class_name == args.klass]
    obj = max(candidates, key=lambda o: o.track.hits, default=None)

    picked = None
    if obj is not None:
        same_class = [d for d in detections if d.class_name == args.klass]
        if same_class:
            picked = max(same_class, key=lambda d: d.bbox.iou(obj.track.bbox))
    print(f"\n{LINE}")
    print("2. Detection -- what YOLO says. NO IDENTITY.")
    print(LINE)
    print(f"   {len(detections)} objects found in this frame")
    if picked is None:
        print(f"   no '{args.klass}' here; try another frame or class")
        return
    b = picked.bbox
    print(f"   class      {picked.class_name}")
    print(f"   confidence {picked.confidence:.2f}")
    print(f"   bbox       ({b.x1:.0f}, {b.y1:.0f}) to ({b.x2:.0f}, {b.y2:.0f})")
    print(f"   height     {b.height:.0f} px   <- the number depth is built on")
    print("   NOTE: there is no id here. YOLO cannot know this is the same")
    print("         object it saw last frame. That is the tracker's job.")

    # --- 3. TRACK -----------------------------------------------------
    if obj is None:
        print(f"\n   no tracked '{args.klass}' survived to the output")
        return
    t = obj.track
    print(f"\n{LINE}")
    print("3. Track -- the same box, now with a lasting identity")
    print(LINE)
    print(f"   track_id           {t.track_id}   <- follows this object across frames")
    print(f"   hits               {t.hits} frames seen")
    print(f"   age                {t.age} frames since first appearance")
    print(f"   time_since_update  {t.time_since_update}"
          f"   {'(coasting: predicted, not seen)' if t.is_coasting else '(seen this frame)'}")

    # --- 4. RANGED OBJECT ---------------------------------------------
    print(f"\n{LINE}")
    print("4. RangedObject -- how far, and how soon")
    print(LINE)
    print(f"   distance_m       {obj.distance_m}")
    print(f"   method           {obj.distance_method.value}")
    for name, d in obj.distance_by_method.items():
        print(f"     {name:<14} {d:.1f} m   <- kept separately so each can be scored")
    print(f"   ttc_s            {obj.ttc_s}   <- seconds to impact, from box growth")
    print(f"   closing_speed    {obj.closing_speed_mps} m/s   (diagnostic only)")
    print(f"   in_path          {obj.in_path}   <- is it in our lane?")

    # --- 5. PERCEPTION OUTPUT -----------------------------------------
    print(f"\n{LINE}")
    print("5. PerceptionOutput -- the ONE message sent to vehicle control")
    print(LINE)
    print(f"   action        {out.action.value.upper()}")
    print(f"   hazard        {out.hazard.value}")
    print(f"   reason        {out.reason}")
    print(f"   min_ttc_s     {out.min_ttc_s}")
    print(f"   objects       {len(out.objects)} reported")
    print(f"   latency_ms    {out.latency_ms:.1f}")
    print(f"   stage_ms      " + "  ".join(f"{k}={v:.1f}" for k, v in out.stage_ms.items()))

    print(f"\n{LINE}")
    print("That is every data type in SADO. Frames in, one decision out.")
    print(LINE + "\n")


if __name__ == "__main__":
    main()

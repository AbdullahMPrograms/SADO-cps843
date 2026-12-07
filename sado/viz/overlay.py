"""Debug overlay.

Not decoration: this is the primary instrument for judging whether the system
is behaving sensibly on footage where there is no ground truth. Every number
the decision depends on is drawn on the frame, so a wrong brake can be
diagnosed from the video alone.
"""

from __future__ import annotations

import cv2
import numpy as np

from sado.core.types import Action, HazardLevel, PerceptionOutput

# BGR
_HAZARD_COLOR: dict[HazardLevel, tuple[int, int, int]] = {
    HazardLevel.CLEAR: (120, 200, 120),
    HazardLevel.MONITOR: (200, 200, 200),
    HazardLevel.CAUTION: (40, 190, 250),
    HazardLevel.BRAKE: (60, 60, 240),
    HazardLevel.UNKNOWN: (240, 100, 240),
}
_IN_PATH = (40, 190, 250)
# Driving path colour follows the hazard: green = clear road, amber = slow, red = stop.
_PATH_COLOR: dict[HazardLevel, tuple[int, int, int]] = {
    HazardLevel.CLEAR: (90, 200, 60),
    HazardLevel.MONITOR: (90, 200, 60),
    HazardLevel.CAUTION: (40, 170, 250),
    HazardLevel.BRAKE: (60, 60, 240),
    HazardLevel.UNKNOWN: (240, 100, 240),
}
_LANE_LINE = (60, 255, 60)
_NO_LANE = (170, 170, 170)  # grey path: no lane found, the policy uses the straight corridor
_OFF_PATH = (150, 150, 150)
_FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw(
    image: np.ndarray,
    out: PerceptionOutput,
    *,
    camera=None,
    show_corridor: bool = True,
) -> np.ndarray:
    """Return an annotated copy of `image`."""
    canvas = image.copy()
    h, w = canvas.shape[:2]

    if show_corridor and camera is not None:
        _draw_lanes(canvas, out, camera)

    for obj in out.objects:
        trk = obj.track
        x1, y1, x2, y2 = (int(v) for v in trk.bbox.as_tuple())
        color = _IN_PATH if obj.in_path else _OFF_PATH
        if out.primary_track_id == trk.track_id and out.hazard is HazardLevel.BRAKE:
            color = _HAZARD_COLOR[HazardLevel.BRAKE]

        thickness = 1 if trk.is_coasting else 2
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        label = f"{trk.class_name}#{trk.track_id}"
        parts = [label]
        if obj.distance_m is not None:
            parts.append(f"{obj.distance_m:.1f}m")
        if obj.ttc_s is not None:
            parts.append(f"ttc {obj.ttc_s:.1f}s")
        if trk.is_coasting:
            parts.append("coast")
        _label(canvas, " ".join(parts), (x1, y1), color)

    _draw_hud(canvas, out, w, h)
    return canvas


def _ground_polyline(camera, xs_of_z, zs) -> np.ndarray:
    """Road points (x(z), z) -> image pixels, as an int32 array for OpenCV drawing."""
    pts = [camera.project_ground(xs_of_z(z), z) for z in zs]
    return np.array([p for p in pts if p is not None], dtype=np.int32)


def _draw_lanes(
    canvas: np.ndarray,
    out: PerceptionOutput,
    camera,
    half_width_m: float = 0.9,
) -> None:
    """Draw the driving path (filled) and the lane lines, faded with distance.

    With a lane, the path bends with it. Without one, a grey straight path shows
    the fallback corridor the policy is using.
    """
    h, w = canvas.shape[:2]
    lanes = out.lanes
    z_near = max(camera.min_ground_range_m(), 0.5)
    if not np.isfinite(z_near):
        return
    z_far = lanes.z_max if lanes is not None else 30.0
    if z_far <= z_near:
        return
    zs = np.linspace(z_near, z_far, 40)

    if lanes is None:
        colour = _NO_LANE
        path_x = lambda z: 0.0  # noqa: E731
    else:
        colour = _PATH_COLOR.get(out.hazard, _PATH_COLOR[HazardLevel.CLEAR])
        path_x = lanes.path_x_at

    # Each shape is drawn into its own mask; the masks set how strongly the colour covers the image.
    path = np.zeros((h, w), np.uint8)
    left_edge = _ground_polyline(camera, lambda z: path_x(z) - half_width_m, zs)
    right_edge = _ground_polyline(camera, lambda z: path_x(z) + half_width_m, zs)
    if len(left_edge) > 1 and len(right_edge) > 1:
        cv2.fillPoly(path, [np.vstack([left_edge, right_edge[::-1]])], 255)

    lines = np.zeros((h, w), np.uint8)
    # A coasting lane is a guess from earlier frames: show the faded path, but no lines.
    if lanes is not None and not lanes.coasting:
        for line in (lanes.left, lanes.right):
            pts = _ground_polyline(camera, line.x_at, zs)
            if len(pts) > 1:
                # a seen line is bold, a line inferred from the lane width is thin
                cv2.polylines(lines, [pts], False, 255 if line.confidence > 0 else 110,
                              5 if line.confidence > 0 else 2, cv2.LINE_AA)

    # Fade with distance: strong at the bottom of the image (near), weak at the horizon (far).
    v_far = camera.horizon_v
    rows = np.clip((np.arange(h) - v_far) / max(h - v_far, 1.0), 0.0, 1.0)[:, None]
    fade = 0.15 + 0.85 * rows
    strength = 0.5 if lanes is None or not lanes.coasting else 0.3  # coasting = weaker, the lane is a guess
    alpha = np.maximum(path / 255.0 * 0.45, lines / 255.0 * 0.95) * fade * (strength / 0.5)
    alpha = alpha[:, :, None]
    layer = np.empty_like(canvas)
    layer[:] = colour
    line_px = lines > 0
    layer[line_px] = _LANE_LINE
    canvas[:] = (canvas * (1.0 - alpha) + layer * alpha).astype(np.uint8)


def _label(canvas: np.ndarray, text: str, org: tuple[int, int], color) -> None:
    x, y = org
    (tw, th), _ = cv2.getTextSize(text, _FONT, 0.45, 1)
    y = max(y, th + 4)
    cv2.rectangle(canvas, (x, y - th - 4), (x + tw + 4, y), color, -1)
    cv2.putText(canvas, text, (x + 2, y - 3), _FONT, 0.45, (20, 20, 20), 1, cv2.LINE_AA)


def _draw_hud(canvas: np.ndarray, out: PerceptionOutput, w: int, h: int) -> None:
    color = _HAZARD_COLOR[out.hazard]
    bar_h = 62
    strip = canvas[0:bar_h, 0:w]
    cv2.addWeighted(strip, 0.35, np.zeros_like(strip), 0.65, 0, strip)

    action_text = out.action.value.upper().replace("_", " ")
    cv2.putText(canvas, action_text, (12, 30), _FONT, 0.85, color, 2, cv2.LINE_AA)

    meta = f"f{out.frame_index}  t={out.t_capture:5.2f}s  {out.latency_ms:5.1f}ms"
    if out.min_ttc_s is not None:
        meta += f"  minTTC={out.min_ttc_s:.2f}s"
    if out.min_distance_m is not None:
        meta += f"  minD={out.min_distance_m:.1f}m"
    cv2.putText(canvas, meta, (12, 52), _FONT, 0.46, (230, 230, 230), 1, cv2.LINE_AA)

    if out.reason:
        cv2.putText(
            canvas, out.reason[:110], (12, h - 12), _FONT, 0.46, (215, 215, 215), 1, cv2.LINE_AA
        )

    # A hard-to-miss border when the system wants to stop.
    if out.action is Action.STOP:
        cv2.rectangle(canvas, (0, 0), (w - 1, h - 1), color, 5)

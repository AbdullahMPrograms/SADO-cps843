"""Lane tracker: one frame of lane detection is noisy, so remember the past.

Same ideas as the object tracker (track/iou_tracker.py):
    SMOOTH  ──> blend each new measurement into the lane we already have (EMA)
    GATE    ──> a line that jumps sideways too far in one frame is a bad measurement
    COAST   ──> keep the last lane for a few frames when paint disappears
    DELETE  ──> drop the lane after `max_age` frames without paint
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from sado.core.types import LaneEstimate, LaneLine


@dataclass(slots=True)
class LaneTrackerConfig:
    smoothing: float = 0.4      # weight of the new measurement, lower = steadier but slower to follow bends
    max_jump_m: float = 0.8     # a measured line may move at most this far sideways in one frame
    jump_confirm_frames: int = 3  # a jump seen this many frames in a row is real (a lane change), accept it
    max_age: int = 5            # frames to coast without paint (0.5 s at 10 fps); longer, and an old lane is drawn across an intersection


class LaneTracker:
    def __init__(self, cfg: LaneTrackerConfig | None = None) -> None:
        self.cfg = cfg or LaneTrackerConfig()
        self.current: LaneEstimate | None = None
        self._jumps = 0

    def reset(self) -> None:
        self.current = None
        self._jumps = 0

    def update(self, measured: LaneEstimate | None) -> LaneEstimate | None:
        """Advance one frame. Returns the lane to use this frame, or None."""
        cur = self.current

        # GATE: a big sideways jump is usually a wrong line. If it repeats, the car changed lanes.
        if measured is not None and cur is not None and self._jumped(cur, measured):
            self._jumps += 1
            if self._jumps < self.cfg.jump_confirm_frames:
                measured = None
            else:
                cur = None  # accept the new lane as it is, no blend with the old one
        else:
            self._jumps = 0

        # COAST / DELETE
        if measured is None:
            if cur is None or cur.coasting >= self.cfg.max_age:
                self.current = None
            else:
                self.current = replace(cur, coasting=cur.coasting + 1)
            return self.current

        # SMOOTH
        if cur is None:
            self.current = measured
        else:
            a = self.cfg.smoothing
            self.current = LaneEstimate(
                left=_blend(cur.left, measured.left, a),
                right=_blend(cur.right, measured.right, a),
                z_min=measured.z_min,
                z_max=a * measured.z_max + (1 - a) * cur.z_max,
            )
        self._jumps = 0
        return self.current

    def _jumped(self, cur: LaneEstimate, new: LaneEstimate) -> bool:
        # Compare only lines that were really seen. An inferred line moves whenever the width guess changes.
        z = new.z_min
        for old_line, new_line in ((cur.left, new.left), (cur.right, new.right)):
            if new_line.confidence > 0 and abs(new_line.x_at(z) - old_line.x_at(z)) > self.cfg.max_jump_m:
                return True
        return False


def _blend(old: LaneLine, new: LaneLine, a: float) -> LaneLine:
    return LaneLine(
        a=a * new.a + (1 - a) * old.a,
        b=a * new.b + (1 - a) * old.b,
        c=a * new.c + (1 - a) * old.c,
        confidence=new.confidence,
    )

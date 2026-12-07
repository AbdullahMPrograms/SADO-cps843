from __future__ import annotations

import math
from dataclasses import dataclass, field

from sado.core.types import Action, HazardLevel, LaneEstimate, PerceptionOutput, RangedObject

# Objects that need extra stopping time (pedestrians and pets can change direction suddenly)
VULNERABLE: frozenset[str] = frozenset({"person", "bicycle", "motorcycle", "dog", "cat"})

# Overhead objects that we drive underneath (never slam on brakes for traffic lights or signs!)
NON_HAZARD: frozenset[str] = frozenset({"traffic light", "stop sign"})


@dataclass(slots=True)
class PolicyConfig:
    # --- Driving Corridor (The path our car sweeps through) ---
    vehicle_half_width_m: float = 0.9   # Half of our car's width (car is 1.8m wide)
    corridor_margin_m: float = 0.4      # 40cm safety buffer on each side (total corridor = 2.6m wide)
    image_corridor_frac: float = 0.45   # Fallback: treat the center 45% of the screen as "in front of us"
    max_relevant_distance_m: float = 40.0 # Ignore objects more than 40m away
    # --- Time-to-Collision (TTC) Limits ---
    ttc_brake_s: float = 1.6            # Slam brakes if hitting a vehicle in under 1.6s
    ttc_caution_s: float = 3.2          # Slow down if hitting a vehicle in under 3.2s
    ttc_brake_vulnerable_s: float = 2.2 # Slam brakes earlier (2.2s) for pedestrians
    ttc_caution_vulnerable_s: float = 4.0 # Slow down earlier (4.0s) for pedestrians
    # --- Distance Floors (Stop even if object is parked and has no collision speed) ---
    distance_brake_m: float = 5.0       # Emergency stop if anything inside our lane is closer than 5m
    distance_caution_m: float = 9.0     # Slow down if anything inside our lane is closer than 9m
    # --- Anti-Stutter Stability ---
    brake_confirm_frames: int = 2       # Must see danger for 2 frames before slamming brakes (rejects 1-frame glitches)
    release_hold_frames: int = 8        # Must see clear road for 8 frames before releasing brakes (prevents stutter)
    # --- Hardware Watchdog ---
    max_frame_gap_s: float = 0.5        # Slam brakes if camera freezes or disconnects for > 500ms
    # --- Blind Zone ---
    blind_hold: bool = True             # An object that vanishes this close may still be there: stay stopped until resume()
    blind_hold_margin_m: float = 0.5    # "Close" = within this much of the edge of the camera's blind zone
    weights: dict[str, float] = field(default_factory=dict)


class DecisionPolicy:

    def __init__(self, cfg: PolicyConfig | None = None) -> None:
        self.cfg = cfg or PolicyConfig()

        # Streak counters: count how many frames in a row danger or clear road has lasted
        self._brake_streak = 0
        self._clear_streak = 0
        self._latched: HazardLevel = HazardLevel.CLEAR  # Current locked driving decision
        self._last_t: float | None = None               # Timestamp of previous frame (for watchdog)
        self._blind_edge_m: float | None = None         # Closest road point the camera can see
        self._near_track: int | None = None             # In-path object last seen at the edge of the blind zone

    def resume(self) -> None:
        # The operator has checked that nothing is in front of the car
        self._near_track = None

    def reset(self) -> None:
        # Wipe all memory counters clean between test runs
        self._brake_streak = 0
        self._clear_streak = 0
        self._latched = HazardLevel.CLEAR
        self._last_t = None
        self._near_track = None

    def _latch_video_loss(self) -> None:
        # Video loss counts as Stop, and clear frames only count from when the video returns
        self._brake_streak = 0
        self._clear_streak = 0
        self._latched = HazardLevel.UNKNOWN

    def tick(self, now: float) -> PerceptionOutput | None:
        # HARDWARE WATCHDOG, timer side: the command loop calls this every 50 ms, frame or no frame.
        # A dead feed sends no frames, so a check that only runs on a frame never fires.
        # `now` must use the same clock as t_capture. Returns the Stop decision, or None if video is fine.
        if self._last_t is None:
            self._last_t = now  # No frame yet: a feed that never starts must also stop the car
            return None
        gap = now - self._last_t
        if gap <= self.cfg.max_frame_gap_s:
            return None
        self._latch_video_loss()
        return PerceptionOutput(
            frame_index=-1,  # No frame behind this decision
            t_capture=now,
            t_emit=now,
            objects=[],
            hazard=HazardLevel.UNKNOWN,
            action=Action.STOP,
            reason=f"sensor gap of {gap * 1000:.0f}ms exceeds {self.cfg.max_frame_gap_s * 1000:.0f}ms",
        )

    def check_geometry(self, camera) -> list[str]:
        # Startup sanity check: make sure our braking distances aren't hidden in the camera's blind spot!
        warnings: list[str] = []
        limit = camera.min_ground_range_m() # Nearest ground distance the lens can physically see

        # If camera is tilted up at the sky, warn that ground measurements will fail
        if not math.isfinite(limit):
            warnings.append("camera sees no ground plane; ground-plane range is unavailable")
            return warnings

        # If a braking rule is closer than the blind spot, warn that it can NEVER trigger (dead code)
        if self.cfg.distance_brake_m < limit:
            warnings.append(
                f"distance_brake_m={self.cfg.distance_brake_m:.1f}m is below the "
                f"closest visible ground point ({limit:.1f}m); it can never fire"
            )
        if self.cfg.distance_caution_m < limit:
            warnings.append(
                f"distance_caution_m={self.cfg.distance_caution_m:.1f}m is below the "
                f"closest visible ground point ({limit:.1f}m); it can never fire"
            )
        return warnings

    # ------------------------------------------------------------- corridor

    def mark_in_path(
        self,
        objects: list[RangedObject],
        *,
        image_width: int,
        camera=None,
        lanes: LaneEstimate | None = None,
        ego_curvature: float | None = None,
    ) -> None:
        cfg = self.cfg
        # Total half-width of our driving corridor: 0.9m car half-width + 0.4m safety buffer = 1.3m
        half_w = cfg.vehicle_half_width_m + cfg.corridor_margin_m

        for obj in objects:
            # 1. Overhead objects (traffic lights & stop signs) are never in our physical collision path
            if obj.track.class_name in NON_HAZARD:
                obj.in_path = False
                continue

            # 2. Find where the object touches the road (middle of the box's bottom edge)
            u, v = obj.track.bbox.bottom_center
            lateral: float | None = None
            forward = 0.0

            # Calculate real-world lateral position (meters left or right of our car centerline)
            if camera is not None:
                pt = camera.ground_point(u, v)
                if pt is not None:
                    lateral, forward = pt

            # 3. Check if it sits inside our 2.6m wide driving corridor
            if lateral is not None:
                # With a lane, the corridor bends with the lane, so a car in the next lane on a curve is not "ahead".
                # Without a lane, the corridor is straight ahead (path_x = 0).
                # Past the end of the lane fit the curve is a guess, so hold the last fitted value.
                # With a known turn rate (curvature in 1/m, + = right), the path bends with the car instead.
                if ego_curvature is not None:
                    path_x = 0.5 * ego_curvature * forward * forward
                else:
                    path_x = lanes.path_x_at(min(forward, lanes.z_max)) if lanes is not None else 0.0
                # 3D check: is it within 1.3m left or right of our path?
                obj.in_path = abs(lateral - path_x) <= half_w
            else:
                # Fallback: if 3D position failed, is it in the center 45% of the screen?
                frac = abs(u - image_width / 2.0) / (image_width / 2.0)
                obj.in_path = frac <= cfg.image_corridor_frac

            # 4. Ignore objects further than 40m away (too far to be an immediate driving concern)
            if obj.distance_m is not None and obj.distance_m > cfg.max_relevant_distance_m:
                obj.in_path = False

    # ------------------------------------------------------------- severity

    def _severity(self, obj: RangedObject) -> HazardLevel:
        cfg = self.cfg

        # Pedestrians and cyclists get extra safety margin because they are vulnerable
        vulnerable = obj.track.class_name in VULNERABLE

        # Set collision time limits (pedestrians trigger warnings earlier than cars)
        ttc_brake = cfg.ttc_brake_vulnerable_s if vulnerable else cfg.ttc_brake_s
        ttc_caution = cfg.ttc_caution_vulnerable_s if vulnerable else cfg.ttc_caution_s

        # Either signal can raise the level: TTC for a closing object, distance for a close one
        # that is not closing. Distance must be read even when TTC is only in the Caution band.
        ttc, dist = obj.ttc_s, obj.distance_m
        if (ttc is not None and ttc <= ttc_brake) or (dist is not None and dist <= cfg.distance_brake_m):
            return HazardLevel.BRAKE     # Imminent crash: slam brakes
        if (ttc is not None and ttc <= ttc_caution) or (dist is not None and dist <= cfg.distance_caution_m):
            return HazardLevel.CAUTION   # Approaching danger: slow down

        # In our lane, but far enough away that we just keep an eye on it while cruising normally
        return HazardLevel.MONITOR

    # ------------------------------------------------------------- decision

    def decide(
        self,
        objects: list[RangedObject],
        *,
        t_capture: float,
        image_width: int,
    ) -> tuple[HazardLevel, Action, str, RangedObject | None]:
        cfg = self.cfg

        # 1. HARDWARE WATCHDOG, frame side: this frame came after a gap of > 500ms. Silence is not safety.
        # Offline runs have no timer, so this also catches the gap. The frame still counts below.
        if self._last_t is not None and (t_capture - self._last_t) > cfg.max_frame_gap_s:
            self._latch_video_loss()
        self._last_t = t_capture

        # 2. Filter down to only obstacles that are directly in our driving path
        in_path = [o for o in objects if o.in_path]

        # Rank obstacles by danger: soonest crash time (TTC) first, then closest distance
        def urgency(o: RangedObject) -> tuple[float, float]:
            return (
                o.ttc_s if o.ttc_s is not None else float("inf"),
                o.distance_m if o.distance_m is not None else float("inf"),
            )

        # Pick the single most dangerous obstacle in front of us
        primary = min(in_path, key=urgency) if in_path else None

        # Find the worst threat level among all in-path obstacles
        raw = max(
            (self._severity(o) for o in in_path),
            key=_SEVERITY_ORDER.__getitem__,
            default=HazardLevel.CLEAR,
        )
        if not in_path:
            raw = HazardLevel.MONITOR if objects else HazardLevel.CLEAR

        # 3. Track how many frames in a row danger or clear road has lasted
        if raw is HazardLevel.BRAKE:
            self._brake_streak += 1
            self._clear_streak = 0
        else:
            self._brake_streak = 0
            self._clear_streak += 1

        # BLIND ZONE: remember an in-path object at the edge of what the camera can see. If it is seen to leave the
        # path or move away, forget it. If it just vanishes, it may be below the picture, so Stop must not release.
        if cfg.blind_hold and self._blind_edge_m is not None:
            near_limit = self._blind_edge_m + cfg.blind_hold_margin_m
            if self._near_track is not None:
                same = next((o for o in objects if o.track.track_id == self._near_track), None)
                if same is not None and (not same.in_path or (same.distance_m is not None and same.distance_m > near_limit)):
                    self._near_track = None
            near = [o for o in in_path if o.distance_m is not None and o.distance_m <= near_limit
                    and o.track.class_name not in NON_HAZARD]
            if near and self._latched in (HazardLevel.BRAKE, HazardLevel.UNKNOWN):
                self._near_track = min(near, key=lambda o: o.distance_m).track.track_id

        # 4. ANTI-STUTTER STATE MACHINE:
        # A. If danger persisted for 2+ frames in a row, CONFIRM full emergency braking
        if self._brake_streak >= cfg.brake_confirm_frames:
            self._latched = HazardLevel.BRAKE

        # B. If we are currently stopped, KEEP HOLDING the brakes until road is clear for 8 full frames
        elif self._latched in (HazardLevel.BRAKE, HazardLevel.UNKNOWN):
            if self._near_track is not None and not any(o.track.track_id == self._near_track for o in objects):
                return self._latched, Action.STOP, "object lost in the blind zone, waiting for resume", primary
            if self._clear_streak < cfg.release_hold_frames:
                held = "brake" if self._latched is HazardLevel.BRAKE else "stop after sensor gap"
                return (
                    self._latched,
                    Action.STOP,
                    f"holding {held} ({self._clear_streak}/{cfg.release_hold_frames} clear frames)",
                    primary,
                )
            self._latched = raw

        # C. First frame of danger: don't slam brakes yet (could be a 1-frame glitch), but SLOW DOWN
        elif raw is HazardLevel.BRAKE:
            self._latched = HazardLevel.CAUTION

        # D. Otherwise, follow the raw threat level   
        else:
            self._latched = raw

        # 5. Convert locked hazard state into vehicle physical action (CRUISE, SLOW, STOP)
        hazard = self._latched
        action = _ACTION_FOR[hazard]
        reason = self._explain(hazard, primary, raw)
        return hazard, action, reason, primary

    def _explain(
        self, hazard: HazardLevel, primary: RangedObject | None, raw: HazardLevel
    ) -> str:
        # Build a clean human-readable text explanation for logs and UI displays
        if hazard is HazardLevel.CLEAR:
            return "no objects in path"
        if primary is None:
            return "objects tracked, none in path"

        # e.g. "person#42 ttc=1.45s d=8.2m"
        name = primary.track.class_name
        tid = primary.track.track_id
        bits = [f"{name}#{tid}"]
        if primary.ttc_s is not None:
            bits.append(f"ttc={primary.ttc_s:.2f}s")
        if primary.distance_m is not None:
            bits.append(f"d={primary.distance_m:.1f}m")
        if primary.track.is_coasting:
            bits.append("coasting")
        if hazard is HazardLevel.BRAKE and raw is not HazardLevel.BRAKE:
            bits.append("(confirming)")
        return " ".join(bits)

    # ------------------------------------------------------------- assembly

    def build_output(
        self,
        *,
        frame_index: int,
        t_capture: float,
        t_emit: float,
        objects: list[RangedObject],
        image_width: int,
        camera=None,
        lanes: LaneEstimate | None = None,
        stage_ms: dict[str, float] | None = None,
        ego_curvature: float | None = None,
    ) -> PerceptionOutput:
        if camera is not None:
            self._blind_edge_m = camera.min_ground_range_m()

        # 1. Filter objects to find who is in our lane
        self.mark_in_path(objects, image_width=image_width, camera=camera, lanes=lanes, ego_curvature=ego_curvature)

        # 2. Run the decision state machine to pick our action (CRUISE, SLOW, STOP)
        hazard, action, reason, primary = self.decide(
            objects, t_capture=t_capture, image_width=image_width
        )

        # 3. Compute summary metrics for all in-path hazards
        in_path = [o for o in objects if o.in_path]
        ttcs = [o.ttc_s for o in in_path if o.ttc_s is not None]
        dists = [o.distance_m for o in in_path if o.distance_m is not None]

        # 4. Package everything into the final PerceptionOutput bundle
        return PerceptionOutput(
            frame_index=frame_index,
            t_capture=t_capture,
            t_emit=t_emit,
            objects=objects,
            hazard=hazard,
            action=action,
            min_ttc_s=min(ttcs) if ttcs else None,
            min_distance_m=min(dists) if dists else None,
            primary_track_id=primary.track.track_id if primary else None,
            reason=reason,
            stage_ms=stage_ms or {},
            lanes=lanes,
        )


_SEVERITY_ORDER: dict[HazardLevel, int] = {
    HazardLevel.CLEAR: 0,
    HazardLevel.MONITOR: 1,
    HazardLevel.CAUTION: 2,
    HazardLevel.BRAKE: 3,
    HazardLevel.UNKNOWN: 4,
}

_ACTION_FOR: dict[HazardLevel, Action] = {
    HazardLevel.CLEAR: Action.CRUISE,
    HazardLevel.MONITOR: Action.CRUISE,
    HazardLevel.CAUTION: Action.SLOW,
    HazardLevel.BRAKE: Action.STOP,
    HazardLevel.UNKNOWN: Action.STOP,
}

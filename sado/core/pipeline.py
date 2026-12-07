from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass

from sado.decide.policy import DecisionPolicy, PolicyConfig
from sado.depth.camera import CameraModel
from sado.depth.estimator import RangeConfig, RangeEstimator
from sado.detect.base import Detector, DetectorConfig
from sado.lanes.base import LaneDetector
from sado.lanes.classical import LaneConfig
from sado.lanes.learned import build_lane_detector
from sado.lanes.tracker import LaneTracker, LaneTrackerConfig
from sado.sources.base import FrameSource
from sado.track.iou_tracker import IouTracker, TrackerConfig
from sado.core.types import Frame, PerceptionOutput


# Bundles the configuration settings for every stage of the pipeline into one object
@dataclass(slots=True)
class PipelineConfig:
    detector: DetectorConfig
    tracker: TrackerConfig
    ranging: RangeConfig
    policy: PolicyConfig
    camera: CameraModel
    lane_tracker: LaneTrackerConfig | None = None
    lane_every_n: int = 1  # run the lane method on 1 frame in n; the frames between reuse the current lane


class PerceptionPipeline:
    def __init__(
        self, cfg: PipelineConfig, detector: Detector, lane_detector: LaneDetector | None = None
    ) -> None:
        self.cfg = cfg
        self.detector = detector
        # Lanes are optional: without them the policy uses the straight corridor
        self.lane_detector = lane_detector
        self.lane_tracker = LaneTracker(cfg.lane_tracker)
        # Initialize each stage of the perception system
        self.tracker = IouTracker(cfg.tracker)
        self.estimator = RangeEstimator(cfg.camera, cfg.ranging)
        self.policy = DecisionPolicy(cfg.policy)
        self._frames = 0

    def reset(self) -> None:
        # Clear out all memory buffers (used between video clips)
        self.tracker.reset()
        self.estimator.reset()
        self.policy.reset()
        self.lane_tracker.reset()
        self._frames = 0

    def process(self, frame: Frame, ego_curvature: float | None = None) -> PerceptionOutput:
        # A dictionary to record how many milliseconds each stage takes
        stage: dict[str, float] = {}

        # 1. DETECT: Run YOLO to find all objects in the raw camera picture
        t0 = time.perf_counter()
        detections = self.detector.detect(frame.image)
        t1 = time.perf_counter()

        # 2. TRACK: Match new boxes to past obstacles so they keep their unique IDs
        tracks = self.tracker.update(detections)
        t2 = time.perf_counter()

        # 3. RANGE & COLLISION: Calculate 3D distance, approach speed, and Time-to-Collision
        ranged = self.estimator.update(tracks, frame.t_capture)
        t3 = time.perf_counter()

        # Convert elapsed seconds to milliseconds (ms)
        stage["detect"] = (t1 - t0) * 1000.0
        stage["track"] = (t2 - t1) * 1000.0
        stage["range"] = (t3 - t2) * 1000.0

        # 4. LANES: Find the ego lane, search near last frame's lane first, then smooth over time
        lanes = None
        if self.lane_detector is not None:
            if self._frames % self.cfg.lane_every_n == 0:
                measured = self.lane_detector.detect(
                    frame.image, prior=self.lane_tracker.current, objects=[t.bbox for t in tracks]
                )
                lanes = self.lane_tracker.update(measured)
            else:
                lanes = self.lane_tracker.current
        self._frames += 1
        t4 = time.perf_counter()
        stage["lanes"] = (t4 - t3) * 1000.0

        # 5. DECIDE: Test if objects are in our lane and pick an action (CRUISE, SLOW, STOP)
        out = self.policy.build_output(
            frame_index=frame.index,
            t_capture=frame.t_capture,
            # Express emit time on the stream's timeline: capture time + compute time spent
            t_emit=frame.t_capture + (time.perf_counter() - t0),
            objects=ranged,
            image_width=frame.width,
            camera=self.cfg.camera,
            lanes=lanes,
            stage_ms=stage,
            ego_curvature=ego_curvature,
        )
        # Record decision time and total end-to-end processing time
        stage["decide"] = (time.perf_counter() - t4) * 1000.0
        stage["total"] = (time.perf_counter() - t0) * 1000.0
        return out

    def run(self, source: FrameSource) -> Iterator[tuple[Frame, PerceptionOutput]]:
        # Process a continuous video stream one frame at a time, yielding the frame and its decision
        for frame in source:
            yield frame, self.process(frame)


def build_pipeline(
    *,
    source_width: int,
    source_height: int,
    detector: Detector | None = None,
    detector_cfg: DetectorConfig | None = None,
    tracker_cfg: TrackerConfig | None = None,
    range_cfg: RangeConfig | None = None,
    policy_cfg: PolicyConfig | None = None,
    camera: CameraModel | None = None,
    hfov_deg: float = 60.0,
    camera_height_m: float = 1.25,
    camera_pitch_deg: float = 0.0,
    lanes: bool = True,
    lane_model: str = "classical",
    lane_cfg: LaneConfig | None = None,
    lane_every_n: int = 1,
) -> PerceptionPipeline:
    # 1. Set up detector settings, lazily importing YOLO only if a custom detector wasn't provided
    det_cfg = detector_cfg or DetectorConfig()
    if detector is None:
        from sado.detect.yolo import YoloDetector
        detector = YoloDetector(det_cfg)

    # 2. Build camera geometry model from resolution and mounting angles if none was provided
    cam = camera or CameraModel.from_fov(
        source_width,
        source_height,
        hfov_deg=hfov_deg,
        height_m=camera_height_m,
        pitch_deg=camera_pitch_deg,
    )

    # 3. SAFETY CHECK: If video resolution differs from camera calibration, automatically 
    # rescale focal lengths so distances don't come out 2x too large or too small!
    if (cam.width, cam.height) != (source_width, source_height):
        cam = cam.scaled(source_width, source_height)

    # 4. Bundle all stage configurations together
    cfg = PipelineConfig(
        detector=det_cfg,
        tracker=tracker_cfg or TrackerConfig(),
        ranging=range_cfg or RangeConfig(),
        policy=policy_cfg or PolicyConfig(),
        camera=cam,
        lane_every_n=lane_every_n,
    )

    # 5. Lane detector uses the same (scaled) camera, so its bird's-eye view matches the image.
    #    "classical" needs no weights; "twinlite" / "yolopv2" run a network on the detector's device.
    lane_detector = build_lane_detector(lane_model, cam, device=det_cfg.device, cfg=lane_cfg) if lanes else None

    # Return the fully assembled, ready-to-run perception pipeline
    return PerceptionPipeline(cfg, detector, lane_detector)

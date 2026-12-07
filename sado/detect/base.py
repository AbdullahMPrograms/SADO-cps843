"""Detector backends.

Made to be swappable as final inference backend not confirmed
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from sado.core.types import Detection

# Classes that matter for a driving hazard decision, as named in COCO.
# Anything outside this set is dropped before tracking
DEFAULT_CLASSES: tuple[str, ...] = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
    "train",
    "traffic light",
    "stop sign",
    "dog",
    "cat",
)


@dataclass(slots=True)
class DetectorConfig:
    model: str = "yolo11n.pt"
    imgsz: int = 640
    conf: float = 0.35
    iou: float = 0.5  # NMS threshold
    device: str = "cpu" 
    half: bool = False
    classes: tuple[str, ...] = DEFAULT_CLASSES
    # Per-class overrides of `conf`. Vulnerable road users get a lower bar:
    # missing a pedestrian is far worse than an occasional spurious brake.
    class_conf: dict[str, float] = field(
        default_factory=lambda: {"person": 0.25, "bicycle": 0.30, "motorcycle": 0.30}
    )
    max_detections: int = 50


class Detector(ABC):
    """Stateless per-frame object detector."""

    def __init__(self, cfg: DetectorConfig) -> None:
        self.cfg = cfg

    @abstractmethod
    def detect(self, image: np.ndarray) -> list[Detection]:
        """Run detection on one BGR image."""

    @property
    @abstractmethod
    def class_names(self) -> dict[int, str]:
        """Model class-id -> name, for the full model vocabulary."""

    def warmup(self, height: int = 640, width: int = 640, runs: int = 2) -> None:
        """Run throwaway inferences so the first real frame is not an outlier.

        Without this, the first frame's latency includes lazy CUDA/DirectML
        kernel compilation and pollutes the latency statistics that the
        stopping-distance budget depends on.
        """
        dummy = np.zeros((height, width, 3), dtype=np.uint8)
        for _ in range(runs):
            self.detect(dummy)

    def _passes_threshold(self, class_name: str, confidence: float) -> bool:
        return confidence >= self.cfg.class_conf.get(class_name, self.cfg.conf)

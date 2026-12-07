"""Ultralytics YOLO detector backend (PyTorch).

Input pictures into YOLO and return Detection objects
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sado.detect.base import Detector, DetectorConfig
from sado.core.types import BBox, Detection


class YoloDetector(Detector):
    def __init__(self, cfg: DetectorConfig | None = None) -> None:
        super().__init__(cfg or DetectorConfig())

        from ultralytics import YOLO  # imported lazily: heavy, and optional per backend

        # Keep downloaded weights in data/models/
        name = self.cfg.model
        if not Path(name).is_absolute() and not Path(name).exists():
            from sado.paths import MODELS as models_dir

            models_dir.mkdir(parents=True, exist_ok=True)
            local = models_dir / name
            name = str(local) if local.exists() else str(local)

        self._model = YOLO(name)
        # Map detection class IDs to names
        # ex: {0: 'person', 1: 'bicycle', 2: 'car', ...}
        self._names: dict[int, str] = dict(self._model.names)   

        # Yolo gives number : word, we want word : number for our config
        # ex: {0: "person", 1: "bicycle"} -> {"person": 0, "bicycle": 1}
        name_to_id = {name: idx for idx, name in self._names.items()}

        # if unknown classes are requested, raise an error 
        unknown = [c for c in self.cfg.classes if c not in name_to_id]
        if unknown:
            raise ValueError(
                f"classes not present in model vocabulary: {unknown}. "
                f"Available: {sorted(name_to_id)}"
            )

        # check all requested classes are in the model's vocabulary and store their IDs
        self._class_ids = [name_to_id[c] for c in self.cfg.classes] or None

        # Use the lowest per-class threshold at inference time and apply the
        # stricter per-class thresholds ourselves; otherwise a class-specific
        # threshold below `conf` could never fire.
        self._infer_conf = min(
            [self.cfg.conf, *self.cfg.class_conf.values()] if self.cfg.class_conf else [self.cfg.conf]
        )

    @property
    def class_names(self) -> dict[int, str]:
        return dict(self._names)

    def detect(self, image: np.ndarray) -> list[Detection]:
        # Results = list of detections for each image in the batch. We only pass one image at a time, so results[x] is the one we want.
        # Precision: Ultralytics deprecated `half` for `quantize` and warned on every call while `half` was passed,
        # even as False. Not passing it leaves the default (FP32), exactly what half=False did; quantize=16 is FP16.
        precision = {"quantize": 16} if self.cfg.half else {}
        results = self._model.predict(
            image,
            imgsz=self.cfg.imgsz,
            conf=self._infer_conf,
            iou=self.cfg.iou,
            classes=self._class_ids,
            device=self.cfg.device,
            max_det=self.cfg.max_detections,
            verbose=False,
            **precision,
        )

        if not results:
            return []

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []

        # convert gpu tensors to cpu numpy arrays for further processing
        # used as fallback right now, will have to update for gpu proper code
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)

        
        detections: list[Detection] = []
        for (x1, y1, x2, y2), conf, cls_id in zip(xyxy, confs, clss, strict=True):
            name = self._names.get(int(cls_id), str(cls_id))
            if not self._passes_threshold(name, float(conf)):
                continue
            detections.append(
                Detection(
                    bbox=BBox(float(x1), float(y1), float(x2), float(y2)),
                    class_id=int(cls_id),
                    class_name=name,
                    confidence=float(conf),
                )
            )
        return detections

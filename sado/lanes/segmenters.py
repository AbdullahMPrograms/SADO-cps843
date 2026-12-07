"""Learned road segmenters: a neural network labels every pixel as road / not road,
and lane line / not lane line.

Both models were trained on BDD100K (100,000 US dashcam images, 16:9, 1280x720).
They answer two questions per pixel:
    drivable  ──> can a car drive here? (the road surface, all lanes)
    lanes     ──> is this pixel a painted lane line?

The masks feed the same bird's-eye-view search as the classical detector (see
lanes/learned.py). Only the "where is the paint?" step changes: the network
replaces the hand-made brightness test, and the road mask removes everything
that is not road (buildings, poles, planters).

Shape of the picture: the models expect 16:9, but KITTI is 3.3:1. `fit` chooses
how to bridge that:
    "stretch"  squash to 16:9, as the authors' demo does (road looks steeper)
    "pad"      keep the true shape, fill the rest with grey (road looks smaller)
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod

import cv2
import numpy as np

from sado.paths import MODELS

MODELS_DIR = MODELS

# AMD's GPU library prints a harmless "workspace" warning for every new layer shape. Errors still show.
os.environ.setdefault("MIOPEN_LOG_LEVEL", "3")


class RoadSegmenter(ABC):
    def __init__(self, *, width: int = 640, fit: str = "stretch", device: str = "cpu") -> None:
        if fit not in ("stretch", "pad"):
            raise ValueError("fit must be 'stretch' or 'pad'")
        self.width = width  # network input width in pixels, must be a multiple of 32
        self.fit = fit
        self.device = device
        # Half precision on the GPU: same masks (checked: 100% identical pixels), about 10% faster.
        self.half = device != "cpu"

    def segment(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (drivable, lanes): two bool masks, same height and width as `image`."""
        import torch

        h, w = image.shape[:2]
        net_in, box = self._prepare(image)
        x = torch.from_numpy(net_in).to(self.device).float().div_(255.0)
        if self.half:
            x = x.half()
        with torch.no_grad():
            drivable, lanes = self._forward(x)
        # cut away the grey padding, then scale back to the camera image
        y0, y1, x0, x1 = box
        out = []
        for m in (drivable, lanes):
            m = m[y0:y1, x0:x1].astype(np.uint8)
            out.append(cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) > 0)
        return out[0], out[1]

    def _prepare(self, image: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        """BGR image -> (1,3,H,W) RGB array padded to multiples of 32, and where the picture sits in it."""
        h, w = image.shape[:2]
        nw = self.width
        nh = round(nw * 9 / 16) if self.fit == "stretch" else round(nw * h / w)
        resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
        ph = -(-nh // 32) * 32  # round up to a multiple of 32, the network halves the size 5 times
        top = (ph - nh) // 2
        canvas = np.full((ph, nw, 3), 114, np.uint8)  # grey, as in training
        canvas[top:top + nh] = resized
        rgb = canvas[:, :, ::-1].transpose(2, 0, 1)[None]
        return np.ascontiguousarray(rgb), (top, top + nh, 0, nw)

    @abstractmethod
    def _forward(self, x) -> tuple[np.ndarray, np.ndarray]:
        """(1,3,H,W) float tensor in [0,1] -> (drivable, lanes) as HxW arrays of 0/1."""


class TwinLiteNetPlusSegmenter(RoadSegmenter):
    """TwinLiteNet+ (2025, MIT). Road and lane lines only, no object detector."""

    def __init__(self, size: str = "large", **kw) -> None:
        super().__init__(**kw)
        import torch

        from sado.lanes.twinlite_model import TwinLiteNetPlus

        self.model = TwinLiteNetPlus(size)
        weights = MODELS_DIR / "twinlitenetplus" / f"{size}.pth"
        if not weights.exists():
            raise FileNotFoundError(
                f"{weights} not found. Download the TwinLiteNet+ weights from the Google Drive folder linked in "
                "https://github.com/chequanghuy/TwinLiteNetPlus into data/models/twinlitenetplus/, "
                "or use --lane-model classical."
            )
        # weights_only=True: load numbers only, never run code stored in the file
        self.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.model.to(self.device).eval()
        if self.half:
            self.model.half()

    def _forward(self, x):
        drivable, lanes = self.model(x)
        return (drivable.argmax(1)[0].cpu().numpy(), lanes.argmax(1)[0].cpu().numpy())


class YoloPv2Segmenter(RoadSegmenter):
    """YOLOPv2 (2022, MIT). Also detects objects, which SADO ignores (YOLO26 does that)."""

    def __init__(self, **kw) -> None:
        super().__init__(**kw)
        import torch

        weights = MODELS_DIR / "yolopv2.pt"
        if not weights.exists():
            raise FileNotFoundError(
                f"{weights} not found. Download yolopv2.pt from "
                "https://github.com/CAIC-AD/YOLOPv2/releases into data/models/, or use --lane-model classical."
            )
        # TorchScript file: a saved compute graph, not Python code
        self.model = torch.jit.load(str(weights), map_location=self.device).eval()
        if self.half:
            self.model.half()

    def _forward(self, x):
        _, drivable, lanes = self.model(x)
        return (drivable.argmax(1)[0].cpu().numpy(), (lanes[0, 0] > 0.5).cpu().numpy())

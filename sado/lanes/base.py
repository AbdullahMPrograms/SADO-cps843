"""Lane detector backends.

Made to be swappable, same idea as detect/base.py: a learned lane model can
replace the classical one later without changes to the rest of the pipeline.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np

from sado.core.types import BBox, LaneEstimate


class LaneDetector(ABC):
    """Stateless per-frame lane detector."""

    @abstractmethod
    def detect(
        self, image: np.ndarray, prior: LaneEstimate | None = None, objects: Sequence[BBox] = ()
    ) -> LaneEstimate | None:
        """Find the ego lane in one BGR image.

        `prior` is the lane from the previous frame (from the lane tracker).
        A detector may search near it first. `objects` are boxes of detected
        objects, which are not road. Return None if no lane is found.
        """

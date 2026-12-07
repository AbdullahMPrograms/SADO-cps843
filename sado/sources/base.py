"""
Normalize input sources to a common interface for frame iteration. This allows for easy switching between different input sources, such as video files, live camera feeds, or image sequences, without changing the processing code.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass

from sado.core.types import Frame


@dataclass(frozen=True, slots=True)
class SourceInfo:
    width: int
    height: int
    fps: float
    frame_count: int | None  # None for a continuous stream
    name: str

# All framesources must follow this Abstract Base Class (ABC)
class FrameSource(ABC):
    """A stream of timestamped frames."""

    @property
    @abstractmethod
    def info(self) -> SourceInfo: ...   # frames must contain sourceinfo (widge, height, fps, frame_count, name)

    @abstractmethod
    def __iter__(self) -> Iterator[Frame]: ...

    def close(self) -> None:    # close file when done reading frames. For live feeds, this may be a no-op.
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()

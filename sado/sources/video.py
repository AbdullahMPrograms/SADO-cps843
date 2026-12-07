"""Video-file frame source -- the Stage 1 workhorse and the replay harness.

Timestamps come from the container's own presentation time when OpenCV can
supply it, and fall back to index/fps otherwise. We never assume a fixed
frame interval downstream, so a variable-frame-rate dashcam clip still
produces correct time-to-collision numbers.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import cv2

from sado.sources.base import FrameSource, SourceInfo
from sado.core.types import Frame


class VideoFileSource(FrameSource): #inherits from base.py/FrameSource
    def __init__(
        self,
        path: str | Path,
        *,
        #starting frame count
        start_frame: int = 0,
        #max frame count
        max_frames: int | None = None,
        #process every nth frame
        stride: int = 1,
        resize_width: int | None = None,
    ) -> None:

        # Validate arguments and open video file
        # needed because cv2.VideoCapture is a thin wrapper around openCV, it will not raise exceptions for invalid paths or other issues, so we need to handle that ourselves.
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"video not found: {self.path}")
        if stride < 1:
            raise ValueError("stride must be >= 1")

        self._cap = cv2.VideoCapture(str(self.path))
        if not self._cap.isOpened():
            raise RuntimeError(f"OpenCV could not open video: {self.path}")

        self.start_frame = start_frame
        self.max_frames = max_frames
        self.stride = stride
        self.resize_width = resize_width

        src_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        src_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(self._cap.get(cv2.CAP_PROP_FPS)) or 30.0
        total = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None

        # Very important!!!!
        # When downcaling input frames (for lower latency processing), we need to keep track of the scale factor so that we can adjust the bounding boxes and other pixel coordinates accordingly
        # This has massive impact on the distance factors for detections! 2x smaller image will think the object is 2x further
        self._scale = 1.0
        out_w, out_h = src_w, src_h
        if resize_width and src_w > 0 and resize_width != src_w:
            self._scale = resize_width / src_w
            out_w = resize_width
            out_h = int(round(src_h * self._scale))

        emitted = None
        if total:
            remaining = max(0, total - start_frame)
            emitted = (remaining + stride - 1) // stride    # ceiling integer devision to get the number of frames that will be emitted after applying the stride
            if max_frames is not None:
                emitted = min(emitted, max_frames)  # clamp total frames to max_frames

        self._info = SourceInfo(
            width=out_w,
            height=out_h,
            fps=fps / stride,
            frame_count=emitted,
            name=self.path.name,
        )

    @property
    def info(self) -> SourceInfo:
        return self._info

    @property
    def scale(self) -> float:
        """Resize factor applied to the source pixels (1.0 == native)."""
        return self._scale

    def __iter__(self) -> Iterator[Frame]:
        if self.start_frame:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, self.start_frame) # use demuxer to seek to the start frame

        src_index = self.start_frame
        emitted = 0
        native_fps = self._info.fps * self.stride   #restore the original fps before stride was applied, for timestamp calculation

        while True:
            if self.max_frames is not None and emitted >= self.max_frames:  # break after max_frames have been emitted
                break

            ok, image = self._cap.read()   
            if not ok:  # break when video reaches EOF or unrecoverable error occurs
                break

            if (src_index - self.start_frame) % self.stride == 0:

                # Very important!!!
                # Query frame presentation time directly from opencv
                # for 30 fps the frame interal is 33.333 ms, but if for some reason the frame comes in at 50ms (),
                # all time to collision calculations will be off! we need accurate time for calculations
                pos_ms = self._cap.get(cv2.CAP_PROP_POS_MSEC)
                if pos_ms and pos_ms > 0:
                    t = pos_ms / 1000.0
                else:
                    t = src_index / native_fps

                if self._scale != 1.0:
                    image = cv2.resize(
                        image,
                        (self._info.width, self._info.height),
                        interpolation=cv2.INTER_AREA,
                    )

                yield Frame(index=emitted, t_capture=t, image=image)
                emitted += 1

            src_index += 1

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()

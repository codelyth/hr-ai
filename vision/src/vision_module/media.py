from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoFrame:
    index: int
    timestamp_ms: int
    image_bgr: np.ndarray


class VideoOpenError(RuntimeError):
    pass


def iter_video_frames(path: str | Path, frame_stride: int = 1) -> Iterator[VideoFrame]:
    if frame_stride < 1:
        raise ValueError("frame_stride must be at least 1")

    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)

    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise VideoOpenError(f"Could not open video: {source}")

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0

    try:
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if index % frame_stride == 0:
                position_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC))
                if not np.isfinite(position_ms) or position_ms < 0:
                    position_ms = index * 1000.0 / fps
                yield VideoFrame(index=index, timestamp_ms=round(position_ms), image_bgr=frame)
            index += 1
    finally:
        capture.release()


def iter_camera_frames(camera_index: int = 0) -> Iterator[VideoFrame]:
    capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        raise VideoOpenError(f"Could not open camera index {camera_index}")

    started_at = cv2.getTickCount()
    frequency = cv2.getTickFrequency()
    index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            elapsed_ms = round((cv2.getTickCount() - started_at) * 1000.0 / frequency)
            yield VideoFrame(index=index, timestamp_ms=elapsed_ms, image_bgr=frame)
            index += 1
    finally:
        capture.release()

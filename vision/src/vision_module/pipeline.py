from __future__ import annotations

from collections.abc import Iterable, Iterator

from .media import VideoFrame
from .quality import QualityThresholds, analyze_frame_quality
from .schemas import FrameObservation, SourceMode


def inspect_frames(
    frames: Iterable[VideoFrame],
    *,
    session_id: str,
    source_mode: SourceMode,
    quality_thresholds: QualityThresholds | None = None,
) -> Iterator[FrameObservation]:
    for frame in frames:
        height, width = frame.image_bgr.shape[:2]
        yield FrameObservation(
            session_id=session_id,
            source_mode=source_mode,
            frame_index=frame.index,
            timestamp_ms=frame.timestamp_ms,
            width=width,
            height=height,
            quality=analyze_frame_quality(frame.image_bgr, quality_thresholds),
            people=[],
            provisional=True,
        )

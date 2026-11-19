from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass

import numpy as np

from .motion import FaceMotionMetrics


@dataclass(frozen=True)
class MotionEvent:
    track_id: str
    onset_ms: int
    apex_ms: int
    offset_ms: int
    duration_ms: int
    peak_value: float
    event_kind: str


@dataclass(frozen=True)
class SpottingUpdate:
    active: bool
    normalized_score: float
    baseline: float
    threshold: float
    completed_event: MotionEvent | None = None


@dataclass
class _ActiveEvent:
    onset_ms: int
    apex_ms: int
    peak_value: float
    below_count: int = 0


class AdaptiveMotionSpotter:
    """Generate motion candidates relative to each face's recent baseline."""

    def __init__(
        self,
        *,
        history_ms: int = 5000,
        min_history_samples: int = 15,
        threshold_mad_multiplier: float = 6.0,
        minimum_delta: float = 0.00025,
        end_ratio: float = 0.55,
        end_frames: int = 3,
        micro_max_duration_ms: int = 500,
    ) -> None:
        self.history_ms = history_ms
        self.min_history_samples = min_history_samples
        self.threshold_mad_multiplier = threshold_mad_multiplier
        self.minimum_delta = minimum_delta
        self.end_ratio = end_ratio
        self.end_frames = end_frames
        self.micro_max_duration_ms = micro_max_duration_ms
        self._history: dict[str, deque[tuple[int, float]]] = defaultdict(deque)
        self._active: dict[str, _ActiveEvent] = {}

    @staticmethod
    def _motion_value(metrics: FaceMotionMetrics) -> float:
        return metrics.p95_residual_motion + 2.0 * metrics.mean_optical_strain

    def update(
        self,
        track_id: str,
        timestamp_ms: int,
        metrics: FaceMotionMetrics,
    ) -> SpottingUpdate:
        value = self._motion_value(metrics)
        history = self._history[track_id]
        cutoff = timestamp_ms - self.history_ms
        while history and history[0][0] < cutoff:
            history.popleft()

        historical_values = np.asarray([item[1] for item in history], dtype=np.float64)
        if historical_values.size:
            baseline = float(np.median(historical_values))
            mad = float(np.median(np.abs(historical_values - baseline)))
        else:
            baseline = 0.0
            mad = 0.0
        robust_sigma = 1.4826 * mad
        threshold = baseline + max(
            self.minimum_delta,
            self.threshold_mad_multiplier * robust_sigma,
        )
        denominator = max(threshold - baseline, self.minimum_delta)
        normalized_score = max(0.0, (value - baseline) / denominator)

        active = self._active.get(track_id)
        completed_event = None
        enough_history = len(history) >= self.min_history_samples

        if active is None and enough_history and value >= threshold:
            active = _ActiveEvent(
                onset_ms=timestamp_ms,
                apex_ms=timestamp_ms,
                peak_value=value,
            )
            self._active[track_id] = active
        elif active is not None:
            if value > active.peak_value:
                active.peak_value = value
                active.apex_ms = timestamp_ms

            end_threshold = baseline + self.end_ratio * (threshold - baseline)
            active.below_count = active.below_count + 1 if value < end_threshold else 0
            if active.below_count >= self.end_frames:
                offset_ms = timestamp_ms
                duration_ms = max(0, offset_ms - active.onset_ms)
                completed_event = MotionEvent(
                    track_id=track_id,
                    onset_ms=active.onset_ms,
                    apex_ms=active.apex_ms,
                    offset_ms=offset_ms,
                    duration_ms=duration_ms,
                    peak_value=active.peak_value,
                    event_kind=(
                        "micro_candidate"
                        if duration_ms <= self.micro_max_duration_ms
                        else "macro_candidate"
                    ),
                )
                self._active.pop(track_id, None)
                active = None

        # Keep active peaks out of the adaptive baseline to avoid immediately
        # normalizing away the event. Normal observations continuously update it.
        if active is None and completed_event is None:
            history.append((timestamp_ms, value))

        return SpottingUpdate(
            active=active is not None,
            normalized_score=normalized_score,
            baseline=baseline,
            threshold=threshold,
            completed_event=completed_event,
        )

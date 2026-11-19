from __future__ import annotations

from dataclasses import dataclass
from math import hypot


@dataclass(frozen=True)
class FaceBox:
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


class CentroidTracker:
    """Small deterministic tracker for the one/two-face interview setting."""

    def __init__(self, max_distance: float = 0.25, max_missing_frames: int = 15) -> None:
        self.max_distance = max_distance
        self.max_missing_frames = max_missing_frames
        self._next_id = 0
        self._centers: dict[str, tuple[float, float]] = {}
        self._missing: dict[str, int] = {}

    def update(self, boxes: list[FaceBox]) -> list[str]:
        assignments: list[str | None] = [None] * len(boxes)
        available_tracks = set(self._centers)

        candidates: list[tuple[float, int, str]] = []
        for box_index, box in enumerate(boxes):
            center = box.center
            for track_id in available_tracks:
                old_center = self._centers[track_id]
                distance = hypot(center[0] - old_center[0], center[1] - old_center[1])
                if distance <= self.max_distance:
                    candidates.append((distance, box_index, track_id))

        used_boxes: set[int] = set()
        used_tracks: set[str] = set()
        for _, box_index, track_id in sorted(candidates):
            if box_index in used_boxes or track_id in used_tracks:
                continue
            assignments[box_index] = track_id
            used_boxes.add(box_index)
            used_tracks.add(track_id)

        for box_index, box in enumerate(boxes):
            if assignments[box_index] is None:
                track_id = f"FACE_{self._next_id:03d}"
                self._next_id += 1
                assignments[box_index] = track_id
            track_id = assignments[box_index]
            assert track_id is not None
            self._centers[track_id] = box.center
            self._missing[track_id] = 0

        observed = {track_id for track_id in assignments if track_id is not None}
        for track_id in list(self._centers):
            if track_id in observed:
                continue
            self._missing[track_id] = self._missing.get(track_id, 0) + 1
            if self._missing[track_id] > self.max_missing_frames:
                self._centers.pop(track_id, None)
                self._missing.pop(track_id, None)

        return [track_id for track_id in assignments if track_id is not None]

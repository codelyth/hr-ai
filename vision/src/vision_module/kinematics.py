from __future__ import annotations

from dataclasses import dataclass
from math import hypot

from .mediapipe_body import DetectedHand, DetectedPose
from .mediapipe_face import DetectedFace


@dataclass(frozen=True)
class HandKinematics:
    handedness: str
    wrist_speed_per_second: float | None
    face_distance: float | None


def normalized_distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return hypot(a[0] - b[0], a[1] - b[1])


def associate_pose_to_face(
    poses: list[DetectedPose],
    faces: list[DetectedFace],
    max_distance: float = 0.35,
) -> dict[int, int]:
    """Map pose index to the closest face using pose nose and face center."""
    candidates: list[tuple[float, int, int]] = []
    for pose_index, pose in enumerate(poses):
        if not pose.landmarks:
            continue
        nose = pose.landmarks[0]
        for face_index, face in enumerate(faces):
            distance = normalized_distance((nose[0], nose[1]), face.box.center)
            if distance <= max_distance:
                candidates.append((distance, pose_index, face_index))

    mapping: dict[int, int] = {}
    used_faces: set[int] = set()
    for _, pose_index, face_index in sorted(candidates):
        if pose_index in mapping or face_index in used_faces:
            continue
        mapping[pose_index] = face_index
        used_faces.add(face_index)
    return mapping


def associate_hand_to_pose(
    hands: list[DetectedHand],
    poses: list[DetectedPose],
    max_distance: float = 0.4,
) -> dict[int, tuple[int, str]]:
    """Map each hand to the closest visible pose wrist."""
    mapping: dict[int, tuple[int, str]] = {}
    for hand_index, hand in enumerate(hands):
        if not hand.landmarks:
            continue
        hand_wrist = hand.landmarks[0]
        best: tuple[float, int, str] | None = None
        for pose_index, pose in enumerate(poses):
            if len(pose.landmarks) <= 16:
                continue
            for wrist_index, side in ((15, "Left"), (16, "Right")):
                wrist = pose.landmarks[wrist_index]
                if wrist[3] < 0.2:
                    continue
                distance = normalized_distance(
                    (hand_wrist[0], hand_wrist[1]),
                    (wrist[0], wrist[1]),
                )
                if best is None or distance < best[0]:
                    best = (distance, pose_index, side)
        if best is not None and best[0] <= max_distance:
            mapping[hand_index] = (best[1], best[2])
    return mapping


class HandMotionTracker:
    def __init__(self) -> None:
        self._previous: dict[str, tuple[int, tuple[float, float]]] = {}

    def update(
        self,
        key: str,
        hand: DetectedHand,
        timestamp_ms: int,
        face: DetectedFace | None,
    ) -> HandKinematics:
        wrist = hand.landmarks[0]
        current = (wrist[0], wrist[1])
        speed = None
        previous = self._previous.get(key)
        if previous is not None and timestamp_ms > previous[0]:
            elapsed_seconds = (timestamp_ms - previous[0]) / 1000.0
            speed = normalized_distance(previous[1], current) / elapsed_seconds
        self._previous[key] = (timestamp_ms, current)

        face_distance = normalized_distance(current, face.box.center) if face else None
        return HandKinematics(
            handedness=hand.handedness,
            wrist_speed_per_second=speed,
            face_distance=face_distance,
        )

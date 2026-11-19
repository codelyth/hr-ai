from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Self

import cv2
import numpy as np


@dataclass(frozen=True)
class DetectedPose:
    landmarks: list[tuple[float, float, float, float]]


@dataclass(frozen=True)
class DetectedHand:
    landmarks: list[tuple[float, float, float]]
    handedness: str
    handedness_score: float


@dataclass(frozen=True)
class BodyDetectionResult:
    poses: list[DetectedPose]
    hands: list[DetectedHand]


class MediaPipeBodyDetector:
    def __init__(
        self,
        pose_model_path: str | Path,
        hand_model_path: str | Path,
        *,
        max_poses: int = 2,
        max_hands: int = 4,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        try:
            import mediapipe as mp
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision
        except ImportError as exc:
            raise RuntimeError(
                "MediaPipe is not installed. Install the project with [mediapipe]."
            ) from exc

        pose_asset = Path(pose_model_path)
        hand_asset = Path(hand_model_path)
        if not pose_asset.is_file():
            raise FileNotFoundError(pose_asset)
        if not hand_asset.is_file():
            raise FileNotFoundError(hand_asset)

        self._mp = mp
        pose_options = vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(pose_asset)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=max_poses,
            min_pose_detection_confidence=min_detection_confidence,
            min_pose_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_segmentation_masks=False,
        )
        hand_options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(hand_asset)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._pose_detector = vision.PoseLandmarker.create_from_options(pose_options)
        self._hand_detector = vision.HandLandmarker.create_from_options(hand_options)

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> BodyDetectionResult:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        pose_result = self._pose_detector.detect_for_video(image, timestamp_ms)
        hand_result = self._hand_detector.detect_for_video(image, timestamp_ms)

        poses: list[DetectedPose] = []
        for pose_landmarks in pose_result.pose_landmarks:
            poses.append(
                DetectedPose(
                    landmarks=[
                        (
                            float(point.x),
                            float(point.y),
                            float(point.z),
                            float(point.visibility or 0.0),
                        )
                        for point in pose_landmarks
                    ]
                )
            )

        hands: list[DetectedHand] = []
        for hand_index, hand_landmarks in enumerate(hand_result.hand_landmarks):
            handedness = "Unknown"
            handedness_score = 0.0
            if hand_index < len(hand_result.handedness) and hand_result.handedness[hand_index]:
                category = hand_result.handedness[hand_index][0]
                handedness = category.category_name or category.display_name or "Unknown"
                handedness_score = float(category.score)
            hands.append(
                DetectedHand(
                    landmarks=[
                        (float(point.x), float(point.y), float(point.z))
                        for point in hand_landmarks
                    ],
                    handedness=handedness,
                    handedness_score=handedness_score,
                )
            )

        return BodyDetectionResult(poses=poses, hands=hands)

    def close(self) -> None:
        self._pose_detector.close()
        self._hand_detector.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args) -> None:
        self.close()

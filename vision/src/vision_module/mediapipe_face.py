from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Self

import cv2
import numpy as np

from .tracking import FaceBox


@dataclass(frozen=True)
class DetectedFace:
    box: FaceBox
    landmarks: list[tuple[float, float, float]]
    blendshapes: dict[str, float]
    transformation_matrix: np.ndarray | None


class MediaPipeFaceDetector:
    def __init__(
        self,
        model_path: str | Path,
        *,
        max_faces: int = 2,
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

        asset = Path(model_path)
        if not asset.is_file():
            raise FileNotFoundError(asset)

        self._mp = mp
        self._vision = vision
        options = vision.FaceLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(asset)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=max_faces,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self._detector = vision.FaceLandmarker.create_from_options(options)

    def close(self) -> None:
        self._detector.close()

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> list[DetectedFace]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._detector.detect_for_video(image, timestamp_ms)

        faces: list[DetectedFace] = []
        for face_index, landmarks in enumerate(result.face_landmarks):
            points = [(float(point.x), float(point.y), float(point.z)) for point in landmarks]
            x_values = [point[0] for point in points]
            y_values = [point[1] for point in points]
            margin = 0.025
            box = FaceBox(
                x1=max(0.0, min(x_values) - margin),
                y1=max(0.0, min(y_values) - margin),
                x2=min(1.0, max(x_values) + margin),
                y2=min(1.0, max(y_values) + margin),
            )

            blendshapes: dict[str, float] = {}
            if face_index < len(result.face_blendshapes):
                for category in result.face_blendshapes[face_index]:
                    name = category.category_name or category.display_name
                    if name and name != "_neutral":
                        blendshapes[name] = float(category.score)

            matrix = None
            if face_index < len(result.facial_transformation_matrixes):
                matrix = np.asarray(result.facial_transformation_matrixes[face_index])

            faces.append(
                DetectedFace(
                    box=box,
                    landmarks=points,
                    blendshapes=blendshapes,
                    transformation_matrix=matrix,
                )
            )
        return faces

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args) -> None:
        self.close()

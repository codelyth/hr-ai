import cv2
import numpy as np

from vision_module.mediapipe_face import DetectedFace
from vision_module.motion import FaceMotionAnalyzer
from vision_module.tracking import FaceBox


def _face() -> DetectedFace:
    return DetectedFace(
        box=FaceBox(0.0, 0.0, 1.0, 1.0),
        landmarks=[],
        blendshapes={},
        transformation_matrix=None,
    )


def test_first_frame_has_no_motion_result() -> None:
    analyzer = FaceMotionAnalyzer(crop_size=64)
    frame = np.zeros((64, 64, 3), dtype=np.uint8)

    assert analyzer.update("FACE_000", frame, _face(), 0) is None


def test_local_change_produces_residual_motion() -> None:
    analyzer = FaceMotionAnalyzer(crop_size=64)
    first = np.zeros((64, 64, 3), dtype=np.uint8)
    second = first.copy()
    cv2.rectangle(first, (12, 20), (28, 36), (255, 255, 255), -1)
    cv2.rectangle(second, (16, 20), (32, 36), (255, 255, 255), -1)

    analyzer.update("FACE_000", first, _face(), 0)
    result = analyzer.update("FACE_000", second, _face(), 40)

    assert result is not None
    assert result.p95_residual_motion > 0.0
    assert result.mean_optical_strain > 0.0

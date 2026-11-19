from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .schemas import FrameQuality


@dataclass(frozen=True)
class QualityThresholds:
    min_brightness: float = 35.0
    max_brightness: float = 225.0
    min_contrast: float = 20.0
    min_blur_variance: float = 70.0


def analyze_frame_quality(
    frame_bgr: np.ndarray,
    thresholds: QualityThresholds | None = None,
) -> FrameQuality:
    if frame_bgr is None or frame_bgr.size == 0:
        raise ValueError("Frame is empty")
    if frame_bgr.ndim not in (2, 3):
        raise ValueError("Frame must be grayscale or BGR")

    limits = thresholds or QualityThresholds()
    gray = frame_bgr if frame_bgr.ndim == 2 else cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    blur_variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    warnings: list[str] = []
    if brightness < limits.min_brightness:
        warnings.append("too_dark")
    if brightness > limits.max_brightness:
        warnings.append("too_bright")
    if contrast < limits.min_contrast:
        warnings.append("low_contrast")
    if blur_variance < limits.min_blur_variance:
        warnings.append("blurred")

    return FrameQuality(
        valid=not warnings,
        brightness_mean=brightness,
        contrast_std=contrast,
        blur_variance=blur_variance,
        warnings=warnings,
    )

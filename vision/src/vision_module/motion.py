from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .mediapipe_face import DetectedFace


@dataclass(frozen=True)
class FaceMotionMetrics:
    elapsed_ms: int
    global_shift: float
    mean_residual_motion: float
    p95_residual_motion: float
    mean_optical_strain: float
    upper_face_motion: float
    lower_face_motion: float


def _safe_crop(frame_bgr: np.ndarray, face: DetectedFace) -> np.ndarray | None:
    height, width = frame_bgr.shape[:2]
    x1 = max(0, min(width - 1, int(face.box.x1 * width)))
    y1 = max(0, min(height - 1, int(face.box.y1 * height)))
    x2 = max(x1 + 1, min(width, int(face.box.x2 * width)))
    y2 = max(y1 + 1, min(height, int(face.box.y2 * height)))
    crop = frame_bgr[y1:y2, x1:x2]
    return crop if crop.size else None


def _region_mean(values: np.ndarray, y1: float, y2: float) -> float:
    height = values.shape[0]
    start = max(0, min(height - 1, round(y1 * height)))
    end = max(start + 1, min(height, round(y2 * height)))
    return float(np.mean(values[start:end]))


class FaceMotionAnalyzer:
    """Dense optical-flow metrics after removing median global translation."""

    def __init__(self, crop_size: int = 160, max_gap_ms: int = 500) -> None:
        self.crop_size = crop_size
        self.max_gap_ms = max_gap_ms
        self._previous: dict[str, tuple[int, np.ndarray]] = {}

    def update(
        self,
        track_id: str,
        frame_bgr: np.ndarray,
        face: DetectedFace,
        timestamp_ms: int,
    ) -> FaceMotionMetrics | None:
        crop = _safe_crop(frame_bgr, face)
        if crop is None:
            self._previous.pop(track_id, None)
            return None

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (self.crop_size, self.crop_size), interpolation=cv2.INTER_AREA)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)

        previous = self._previous.get(track_id)
        self._previous[track_id] = (timestamp_ms, gray)
        if previous is None:
            return None

        previous_timestamp, previous_gray = previous
        elapsed_ms = timestamp_ms - previous_timestamp
        if elapsed_ms <= 0 or elapsed_ms > self.max_gap_ms:
            return None

        flow = cv2.calcOpticalFlowFarneback(
            previous_gray,
            gray,
            None,
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0,
        )
        u = flow[..., 0]
        v = flow[..., 1]
        median_u = float(np.median(u))
        median_v = float(np.median(v))
        residual_u = u - median_u
        residual_v = v - median_v
        residual_magnitude = np.hypot(residual_u, residual_v)

        du_dy, du_dx = np.gradient(residual_u)
        dv_dy, dv_dx = np.gradient(residual_v)
        normal_x = du_dx
        normal_y = dv_dy
        shear = 0.5 * (du_dy + dv_dx)
        optical_strain = np.sqrt(normal_x**2 + normal_y**2 + 2.0 * shear**2)

        diagonal = float(np.hypot(self.crop_size, self.crop_size))
        scale = max(diagonal, 1.0)
        residual_normalized = residual_magnitude / scale
        strain_normalized = optical_strain / scale

        return FaceMotionMetrics(
            elapsed_ms=elapsed_ms,
            global_shift=float(np.hypot(median_u, median_v) / scale),
            mean_residual_motion=float(np.mean(residual_normalized)),
            p95_residual_motion=float(np.percentile(residual_normalized, 95)),
            mean_optical_strain=float(np.mean(strain_normalized)),
            upper_face_motion=_region_mean(residual_normalized, 0.10, 0.52),
            lower_face_motion=_region_mean(residual_normalized, 0.52, 0.92),
        )

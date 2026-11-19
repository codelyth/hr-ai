import numpy as np

from vision_module.quality import QualityThresholds, analyze_frame_quality


def test_dark_flat_frame_is_invalid() -> None:
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    result = analyze_frame_quality(frame)

    assert result.valid is False
    assert "too_dark" in result.warnings
    assert "low_contrast" in result.warnings
    assert "blurred" in result.warnings


def test_textured_frame_can_pass_quality() -> None:
    rng = np.random.default_rng(7)
    frame = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
    limits = QualityThresholds(min_blur_variance=10.0)
    result = analyze_frame_quality(frame, limits)

    assert result.valid is True
    assert result.warnings == []

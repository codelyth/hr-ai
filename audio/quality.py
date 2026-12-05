"""Measure basic signal quality of prepared analysis audio."""

from pathlib import Path

import numpy as np
import soundfile as sf

from audio.validation import validate_analysis_audio
from config import (
    QUALITY_NEAR_FULL_SCALE_THRESHOLD,
    QUALITY_NEAR_FULL_SCALE_WARNING_RATIO,
)

def analyze_basic_quality(audio_path: str | Path) -> dict:
    """Measure signal level, DC offset and near-full-scale samples."""
    metadata = validate_analysis_audio(audio_path)

    samples, _ = sf.read(str(audio_path), dtype="float64")

    if not np.all(np.isfinite(samples)):
        raise ValueError("Audio contains non-finite sample values.")

    peak_amplitude = float(np.max(np.abs(samples)))
    rms = float(np.sqrt(np.mean(samples ** 2)))
    dc_offset = float(np.mean(samples))

    # Zero signal has no finite logarithmic level.
    rms_dbfs = float(20 * np.log10(rms)) if rms > 0 else None

    # Initial heuristic, not proof of clipping.
    near_full_scale_threshold = QUALITY_NEAR_FULL_SCALE_THRESHOLD
    near_full_scale_ratio = float(
        np.mean(np.abs(samples) >= near_full_scale_threshold)
    )

    warnings = []

    if rms == 0:
        warnings.append("ZERO_SIGNAL")

    if near_full_scale_ratio > QUALITY_NEAR_FULL_SCALE_WARNING_RATIO:
        warnings.append("POSSIBLE_CLIPPING")

    return {
        "sample_count": metadata["sample_count"],
        "duration_seconds": metadata["duration_seconds"],
        "peak_amplitude": peak_amplitude,
        "rms": rms,
        "rms_dbfs": rms_dbfs,
        "dc_offset": dc_offset,
        "near_full_scale_threshold": near_full_scale_threshold,
        "near_full_scale_warning_ratio": (
            QUALITY_NEAR_FULL_SCALE_WARNING_RATIO
        ),
        "near_full_scale_ratio": near_full_scale_ratio,
        "warnings": warnings,
    }
"""Measure basic signal quality using bounded-memory audio reading."""

from pathlib import Path

import numpy as np
import soundfile as sf

from audio.validation import validate_analysis_audio
from config import (
    QUALITY_BLOCK_SIZE,
    QUALITY_NEAR_FULL_SCALE_THRESHOLD,
    QUALITY_NEAR_FULL_SCALE_WARNING_RATIO,
)


def analyze_basic_quality(audio_path: str | Path) -> dict:
    """Measure signal quality by accumulating statistics across blocks."""
    path = Path(audio_path).resolve()
    metadata = validate_analysis_audio(path)

    if QUALITY_BLOCK_SIZE <= 0:
        raise ValueError("Quality block size must be positive.")

    sample_count = 0
    sample_sum = 0.0
    square_sum = 0.0
    peak_amplitude = 0.0
    near_full_scale_count = 0

    with sf.SoundFile(str(path)) as audio_file:
        for block in audio_file.blocks(
            blocksize=QUALITY_BLOCK_SIZE,
            dtype="float64",
        ):
            if not np.all(np.isfinite(block)):
                raise ValueError("Audio contains non-finite sample values.")

            sample_count += block.size
            sample_sum += float(np.sum(block))
            square_sum += float(np.sum(block ** 2))
            peak_amplitude = max(
                peak_amplitude,
                float(np.max(np.abs(block))),
            )
            near_full_scale_count += int(
                np.count_nonzero(
                    np.abs(block) >= QUALITY_NEAR_FULL_SCALE_THRESHOLD
                )
            )

    if sample_count == 0:
        raise ValueError("Analysis audio contains no samples.")

    if sample_count != metadata["sample_count"]:
        raise ValueError("Read sample count does not match audio metadata.")

    rms = float(np.sqrt(square_sum / sample_count))
    dc_offset = sample_sum / sample_count
    rms_dbfs = float(20 * np.log10(rms)) if rms > 0 else None
    near_full_scale_ratio = near_full_scale_count / sample_count

    warnings = []

    if rms == 0:
        warnings.append("ZERO_SIGNAL")

    if near_full_scale_ratio > QUALITY_NEAR_FULL_SCALE_WARNING_RATIO:
        warnings.append("POSSIBLE_CLIPPING")

    return {
        "sample_count": sample_count,
        "duration_seconds": sample_count / metadata["sample_rate"],
        "peak_amplitude": peak_amplitude,
        "rms": rms,
        "rms_dbfs": rms_dbfs,
        "dc_offset": dc_offset,
        "near_full_scale_threshold": QUALITY_NEAR_FULL_SCALE_THRESHOLD,
        "near_full_scale_warning_ratio": (
            QUALITY_NEAR_FULL_SCALE_WARNING_RATIO
        ),
        "near_full_scale_ratio": near_full_scale_ratio,
        "warnings": warnings,
    }
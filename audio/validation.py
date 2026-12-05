"""Validate the format of prepared analysis audio."""

from pathlib import Path

import soundfile as sf
import math
from config import (
    AUDIO_CHANNELS,
    AUDIO_DURATION_TOLERANCE_MS,
    AUDIO_SAMPLE_RATE,
    MIN_SPEECH_REGION_DURATION_MS,
)


def validate_analysis_audio(audio_path: str | Path) -> dict:
    """Check analysis WAV properties and return measured metadata."""
    path = Path(audio_path).resolve()

    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    info = sf.info(str(path))

    if info.format != "WAV":
        raise ValueError(f"Expected WAV format, got: {info.format}")

    if info.samplerate != AUDIO_SAMPLE_RATE:
        raise ValueError(
            f"Expected {AUDIO_SAMPLE_RATE} Hz, got: {info.samplerate} Hz"
        )

    if info.channels != AUDIO_CHANNELS:
        raise ValueError(
            f"Expected {AUDIO_CHANNELS} channel(s), got: {info.channels}"
        )

    if info.subtype != "PCM_16":
        raise ValueError(f"Expected PCM_16, got: {info.subtype}")

    if info.frames <= 0:
        raise ValueError("Analysis audio contains no samples.")

    return {
        "filename": path.name,
        "sample_rate": info.samplerate,
        "channels": info.channels,
        "format": info.format,
        "subtype": info.subtype,
        "sample_count": info.frames,
        "duration_seconds": info.frames / info.samplerate,
    }

def compare_audio_durations(
    source_duration_seconds: float | None,
    analysis_duration_seconds: float,
) -> dict:
    """Compare durations without claiming audiovisual synchronization."""
    if source_duration_seconds is None:
        return {
            "status": "unavailable",
            "difference_ms": None,
            "tolerance_ms": AUDIO_DURATION_TOLERANCE_MS,
        }

    difference_ms = abs(
        analysis_duration_seconds - source_duration_seconds
    ) * 1000

    return {
        "status": (
            "within_tolerance"
            if difference_ms <= AUDIO_DURATION_TOLERANCE_MS
            else "outside_tolerance"
        ),
        "difference_ms": difference_ms,
        "tolerance_ms": AUDIO_DURATION_TOLERANCE_MS,
    }

def check_speech_duration(detected_region_duration_ms: float) -> dict:
    """Check only the minimum detected speech-region duration."""
    if (
        not math.isfinite(detected_region_duration_ms)
        or detected_region_duration_ms < 0
    ):
        raise ValueError("Speech-region duration must be finite and non-negative.")

    sufficient = (
        detected_region_duration_ms >= MIN_SPEECH_REGION_DURATION_MS
    )

    return {
        "check": "minimum_speech_region_duration",
        "passed": sufficient,
        "measured_duration_ms": detected_region_duration_ms,
        "minimum_duration_ms": MIN_SPEECH_REGION_DURATION_MS,
        "reason": None if sufficient else "INSUFFICIENT_SPEECH",
    }
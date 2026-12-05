"""Validate the format of prepared analysis audio."""

from pathlib import Path

import soundfile as sf

from config import AUDIO_CHANNELS, AUDIO_SAMPLE_RATE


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
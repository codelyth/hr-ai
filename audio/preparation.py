"""Prepare audio and metadata for a single analysis session."""

import json
from pathlib import Path
import re
import shutil

from audio.quality import analyze_basic_quality
from audio.validation import (
    compare_audio_durations,
    validate_analysis_audio,
)
from audio.extraction import extract_audio
from audio.metadata import get_audio_metadata
from config import PROCESSED_AUDIO_DIR


def prepare_audio(
    input_path: str | Path,
    session_id: str,
) -> Path:
    """Create a session directory containing analysis audio and metadata."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", session_id):
        raise ValueError(
            "Session ID must contain 1–64 letters, numbers, "
            "underscores or hyphens, and start with a letter or number."
        )

    source = Path(input_path).resolve()

    # Read and validate source audio before creating output files.
    source_metadata = get_audio_metadata(source)

    session_dir = PROCESSED_AUDIO_DIR / session_id
    session_dir.mkdir(parents=True, exist_ok=False)

    audio_path = session_dir / "analysis_raw.wav"
    metadata_path = session_dir / "metadata.json"
    quality_path = session_dir / "quality.json"

    try:
        extract_audio(source, audio_path)
        analysis_metadata = validate_analysis_audio(audio_path)
        quality_report = analyze_basic_quality(audio_path)

        metadata = {
            "schema_version": "0.1",
            "session_id": session_id,
            "original_filename": source.name,
            "source_audio": source_metadata,
            "duration_check": compare_audio_durations(
                source_metadata.get("audio_duration_seconds"),
                analysis_metadata["duration_seconds"],
            ),
            "analysis_audio": {
                **analysis_metadata,
                "denoise_applied": False,
            },
        }

        with metadata_path.open("w", encoding="utf-8") as file:
            json.dump(
                metadata,
                file,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )

        with quality_path.open("w", encoding="utf-8") as file:
            json.dump(
                quality_report,
                file,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )

    except Exception as exc:
        try:
            shutil.rmtree(session_dir)
        except OSError as cleanup_error:
            exc.add_note(
                f"Could not remove incomplete session directory "
                f"{session_dir}: {cleanup_error}"
            )
        raise

    return session_dir
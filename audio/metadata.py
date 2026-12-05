"""Read audio stream metadata from local media files."""

import json
from pathlib import Path
import shutil
import subprocess


def get_audio_metadata(input_path: str | Path) -> dict:
    """Return metadata for the first audio stream."""
    source = Path(input_path).resolve()

    if not source.is_file():
        raise FileNotFoundError(f"Input file not found: {source}")

    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        raise RuntimeError("FFprobe was not found on PATH.")

    command = [
        ffprobe,
        "-v", "error",
        "-select_streams", "a:0",
        "-show_entries",
        "stream=codec_name,sample_rate,channels,start_time,duration:"
        "format=duration",
        "-of", "json",
        str(source),
    ]

    try:
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except subprocess.CalledProcessError as exc:
        details = exc.stderr.strip() or "No error details available."
        raise RuntimeError(f"Reading audio metadata failed:\n{details}") from exc

    data = json.loads(result.stdout)
    streams = data.get("streams", [])

    if not streams:
        raise ValueError(f"No audio stream found in: {source}")

    stream = streams[0]
    container = data.get("format", {})

    return {
        "codec_name": stream.get("codec_name"),
        "sample_rate": int(stream["sample_rate"]),
        "channels": int(stream["channels"]),
        "start_time_seconds": _optional_float(stream.get("start_time")),
        "audio_duration_seconds": _optional_float(stream.get("duration")),
        "container_duration_seconds": _optional_float(
            container.get("duration")
        ),
    }


def _optional_float(value: str | None) -> float | None:
    """Convert an available numeric value to float."""
    if value is None or value == "N/A":
        return None

    return float(value)
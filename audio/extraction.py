"""Extract speech-processing audio from local media files."""

from pathlib import Path
import shutil
import subprocess

from config import AUDIO_CHANNELS, AUDIO_SAMPLE_RATE


def extract_audio(
    input_path: str | Path,
    output_path: str | Path,
) -> Path:
    """Extract the first audio stream as a mono, 16 kHz PCM WAV."""
    source = Path(input_path).resolve()
    destination = Path(output_path).resolve()

    if not source.is_file():
        raise FileNotFoundError(f"Input file not found: {source}")

    if destination.suffix.lower() != ".wav":
        raise ValueError("Output file must have a .wav extension.")

    if destination.exists():
        raise FileExistsError(f"Output already exists: {destination}")

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("FFmpeg was not found on PATH.")

    destination.parent.mkdir(parents=True, exist_ok=True)

    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel", "error",
        "-nostdin",
        "-n",
        "-i", str(source),
        "-map", "0:a:0",
        "-vn",
        "-ac", str(AUDIO_CHANNELS),
        "-ar", str(AUDIO_SAMPLE_RATE),
        "-c:a", "pcm_s16le",
        str(destination),
    ]

    try:
        subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except subprocess.CalledProcessError as exc:
        details = exc.stderr.strip() or "No error details available."
        raise RuntimeError(f"Audio extraction failed:\n{details}") from exc

    return destination

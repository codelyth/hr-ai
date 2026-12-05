"""Detect speech regions in prepared analysis audio."""

from pathlib import Path
import json
import soundfile as sf
import torch
from silero_vad import get_speech_timestamps, load_silero_vad

from audio.validation import (
    check_speech_duration,
    validate_analysis_audio,
)
from config import (
    VAD_MIN_SILENCE_DURATION_MS,
    VAD_MIN_SPEECH_DURATION_MS,
    VAD_SPEECH_PAD_MS,
    VAD_THRESHOLD,
)

class SpeechDetector:
    """Load one CPU model and reuse it for sequential file analysis."""

    def __init__(self):
        self.model = load_silero_vad()
        self.model.eval()

    def detect(self, audio_path: str | Path) -> dict:
        """Return speech intervals relative to the analysis WAV."""
        path = Path(audio_path).resolve()
        metadata = validate_analysis_audio(path)

        samples, sample_rate = sf.read(str(path), dtype="float32")
        waveform = torch.from_numpy(samples)

        with torch.inference_mode():
            timestamps = get_speech_timestamps(
                waveform,
                self.model,
                sampling_rate=sample_rate,
                threshold=VAD_THRESHOLD,
                min_speech_duration_ms=VAD_MIN_SPEECH_DURATION_MS,
                min_silence_duration_ms=VAD_MIN_SILENCE_DURATION_MS,
                speech_pad_ms=VAD_SPEECH_PAD_MS,
                return_seconds=False,
            )

        segments = []

        for timestamp in timestamps:
            start_sample = int(timestamp["start"])
            end_sample = int(timestamp["end"])

            segments.append({
                "start_sample": start_sample,
                "end_sample": end_sample,
                "start_ms": start_sample * 1000 / sample_rate,
                "end_ms": end_sample * 1000 / sample_rate,
                "type": "speech",
            })

        speech_sample_count = sum(
            segment["end_sample"] - segment["start_sample"]
            for segment in segments
        )

        return {
            "time_reference": "analysis_audio_start",
            "sample_rate": sample_rate,
            "sample_count": metadata["sample_count"],
            "settings": {
                "threshold": VAD_THRESHOLD,
                "min_speech_duration_ms": VAD_MIN_SPEECH_DURATION_MS,
                "min_silence_duration_ms": VAD_MIN_SILENCE_DURATION_MS,
                "speech_pad_ms": VAD_SPEECH_PAD_MS,
            },
            "segments": segments,
            "detected_region_duration_ms": (
                speech_sample_count * 1000 / sample_rate
            ),
            "detected_region_ratio": (
                speech_sample_count / metadata["sample_count"]
            ),
        }

def save_vad_report(
        session_dir: str | Path,
        detector: SpeechDetector,
) -> Path:
    """Analyze an existing session and save its VAD report."""
    directory = Path(session_dir).resolve()
    audio_path = directory / "analysis_raw.wav"
    report_path = directory / "vad.json"

    if report_path.exists():
        raise FileExistsError(f"VAD report already exists: {report_path}")

    report = detector.detect(audio_path)

    report["speech_duration_check"] = check_speech_duration(
        report["detected_region_duration_ms"]
    )

    with report_path.open("x", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )

    return report_path
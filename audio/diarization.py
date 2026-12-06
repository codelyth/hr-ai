"""Identify speaker turns in prepared analysis audio."""

import os
from pathlib import Path
import json
import soundfile as sf
import torch
from pyannote.audio import Pipeline

import config
from audio.validation import validate_analysis_audio

class SpeakerDiarizer:
    """Load a diarization pipeline and run it locally on CPU."""

    def __init__(self):
        token = os.getenv("HF_TOKEN", "").strip()
        model_name = os.getenv("MODEL_NAME", "").strip()

        if not token:
            raise ValueError("HF_TOKEN is missing from the environment.")

        if not model_name:
            raise ValueError("MODEL_NAME is missing from the environment.")

        self.model_name = model_name
        self.pipeline = Pipeline.from_pretrained(
            model_name,
            token=token,
        )
        self.pipeline.to(torch.device("cpu"))

    def analyze(
        self,
        audio_path: str | Path,
        num_speakers: int = 2,
    ) -> dict:
        """Return speaker turns relative to the analysis WAV."""
        path = Path(audio_path).resolve()
        metadata = validate_analysis_audio(path)

        samples, sample_rate = sf.read(str(path), dtype="float32")

        # Pyannote expects a tensor shaped as [channels, samples].
        waveform = torch.from_numpy(samples).unsqueeze(0)

        with torch.inference_mode():
            output = self.pipeline(
                {
                    "waveform": waveform,
                    "sample_rate": sample_rate,
                },
                num_speakers=num_speakers,
            )

        segments = []

        for turn, _, speaker in output.speaker_diarization.itertracks(
            yield_label=True
        ):
            segments.append({
                "start_ms": float(turn.start * 1000),
                "end_ms": float(turn.end * 1000),
                "speaker_id": speaker,
                "speaker_role": None,
            })

        speaker_ids = sorted({
            segment["speaker_id"] for segment in segments
        })

        return {
            "time_reference": "analysis_audio_start",
            "model": self.model_name,
            "device": "cpu",
            "requested_num_speakers": num_speakers,
            "speaker_ids": speaker_ids,
            "duration_seconds": metadata["duration_seconds"],
            "segments": segments,
        }

def save_diarization_report(
    session_dir: str | Path,
    diarizer: SpeakerDiarizer,
    num_speakers: int = 2,
) -> Path:
    """Save speaker turns for an existing prepared session."""
    directory = Path(session_dir).resolve()
    audio_path = directory / "analysis_raw.wav"
    report_path = directory / "diarization.json"

    if report_path.exists():
        raise FileExistsError(
            f"Diarization report already exists: {report_path}"
        )

    report = diarizer.analyze(
        audio_path,
        num_speakers=num_speakers,
    )

    # Serialize before opening the file to catch invalid JSON values.
    report_json = json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )

    with report_path.open("x", encoding="utf-8") as file:
        file.write(report_json)

    return report_path
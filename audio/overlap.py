"""Find intervals with multiple predicted active speakers."""

import math
import json
from pathlib import Path

def find_overlapping_speech(segments: list[dict]) -> list[dict]:
    """Return non-overlapping intervals containing distinct speakers."""
    events = {}

    for segment in segments:
        start = segment["start_ms"]
        end = segment["end_ms"]
        speaker = segment["speaker_id"]

        if (
            not math.isfinite(start)
            or not math.isfinite(end)
            or start < 0
            or end <= start
        ):
            raise ValueError("Invalid diarization segment boundaries.")

        if not isinstance(speaker, str) or not speaker:
            raise ValueError("Speaker ID must be a non-empty string.")

        events.setdefault(start, []).append((speaker, 1))
        events.setdefault(end, []).append((speaker, -1))

    active = {}
    overlaps = []
    previous_time = None

    for time in sorted(events):
        speakers = sorted(
            speaker
            for speaker, count in active.items()
            if count > 0
        )

        if previous_time is not None and len(speakers) >= 2:
            if (
                overlaps
                and overlaps[-1]["end_ms"] == previous_time
                and overlaps[-1]["speakers"] == speakers
            ):
                overlaps[-1]["end_ms"] = time
            else:
                overlaps.append({
                    "start_ms": previous_time,
                    "end_ms": time,
                    "speakers": speakers,
                    "overlapping_speech": True,
                })

        for speaker, change in events[time]:
            active[speaker] = active.get(speaker, 0) + change

        previous_time = time

    return overlaps

def save_overlap_report(session_dir: str | Path) -> Path:
    """Save overlap estimates derived from a diarization report."""
    directory = Path(session_dir).resolve()
    source_path = directory / "diarization.json"
    output_path = directory / "overlap.json"

    if output_path.exists():
        raise FileExistsError(
            f"Overlap report already exists: {output_path}"
        )

    diarization = json.loads(
        source_path.read_text(encoding="utf-8")
    )

    duration_ms = diarization["duration_seconds"] * 1000

    if not math.isfinite(duration_ms) or duration_ms <= 0:
        raise ValueError("Recording duration must be finite and positive.")

    segments = diarization["segments"]
    overlaps = find_overlapping_speech(segments)

    if any(segment["end_ms"] > duration_ms for segment in segments):
        raise ValueError("Diarization segment exceeds recording duration.")

    overlap_duration_ms = sum(
        segment["end_ms"] - segment["start_ms"]
        for segment in overlaps
    )

    report = {
        "schema_version": "0.1",
        "source_report": source_path.name,
        "method": "intersection_of_predicted_speaker_turns",
        "time_reference": diarization["time_reference"],
        "recording_duration_ms": duration_ms,
        "overlap_duration_ms": overlap_duration_ms,
        "overlap_ratio_of_recording": overlap_duration_ms / duration_ms,
        "segments": overlaps,
    }

    report_json = json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )

    with output_path.open("x", encoding="utf-8") as file:
        file.write(report_json)

    return output_path
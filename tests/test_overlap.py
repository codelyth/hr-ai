"""Test overlap extraction independently of model predictions."""

import unittest

from audio.overlap import (
    find_overlapping_speech,
    save_overlap_report,
)
import json
from pathlib import Path
import tempfile

class TestSpeechOverlap(unittest.TestCase):
    def test_two_speakers_overlap(self):
        segments = [
            {"start_ms": 0, "end_ms": 3000, "speaker_id": "A"},
            {"start_ms": 2000, "end_ms": 4000, "speaker_id": "B"},
        ]

        self.assertEqual(find_overlapping_speech(segments), [{
            "start_ms": 2000,
            "end_ms": 3000,
            "speakers": ["A", "B"],
            "overlapping_speech": True,
        }])

    def test_touching_segments_do_not_overlap(self):
        segments = [
            {"start_ms": 0, "end_ms": 1000, "speaker_id": "A"},
            {"start_ms": 1000, "end_ms": 2000, "speaker_id": "B"},
        ]

        self.assertEqual(find_overlapping_speech(segments), [])

    def test_same_speaker_overlap_is_not_counted_twice(self):
        segments = [
            {"start_ms": 0, "end_ms": 3000, "speaker_id": "A"},
            {"start_ms": 1000, "end_ms": 4000, "speaker_id": "A"},
            {"start_ms": 2000, "end_ms": 5000, "speaker_id": "B"},
        ]

        result = find_overlapping_speech(segments)

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["start_ms"], 2000)
        self.assertEqual(result[0]["end_ms"], 4000)
        self.assertEqual(result[0]["speakers"], ["A", "B"])

    def test_overlap_report_is_saved_correctly(self):
        with tempfile.TemporaryDirectory() as directory:
            session_dir = Path(directory)

            diarization = {
                "time_reference": "analysis_audio_start",
                "duration_seconds": 5.0,
                "segments": [
                    {
                        "start_ms": 0,
                        "end_ms": 3000,
                        "speaker_id": "A",
                    },
                    {
                        "start_ms": 2000,
                        "end_ms": 4000,
                        "speaker_id": "B",
                    },
                ],
            }

            source = session_dir / "diarization.json"
            source.write_text(
                json.dumps(diarization),
                encoding="utf-8",
            )

            output = save_overlap_report(session_dir)
            report = json.loads(output.read_text(encoding="utf-8"))

            self.assertEqual(output, session_dir / "overlap.json")
            self.assertEqual(report["recording_duration_ms"], 5000.0)
            self.assertEqual(report["overlap_duration_ms"], 1000)
            self.assertAlmostEqual(
                report["overlap_ratio_of_recording"], 0.2
            )
            self.assertEqual(
                report["time_reference"], "analysis_audio_start"
            )
            self.assertEqual(len(report["segments"]), 1)

    def test_existing_overlap_report_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            session_dir = Path(directory)
            output = session_dir / "overlap.json"
            original_content = '{"keep": true}'

            output.write_text(original_content, encoding="utf-8")

            with self.assertRaises(FileExistsError):
                save_overlap_report(session_dir)

            self.assertEqual(
                output.read_text(encoding="utf-8"),
                original_content,
            )

if __name__ == "__main__":
    unittest.main()
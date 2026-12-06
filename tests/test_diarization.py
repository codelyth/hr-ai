"""Check the structure of a locally generated diarization report."""

import json
import math
import unittest

from config import PROCESSED_AUDIO_DIR


class TestDiarizationReport(unittest.TestCase):
    def test_saved_segment_boundaries_are_valid(self):
        path = (
            PROCESSED_AUDIO_DIR
            / "DIARIZATION_001"
            / "diarization.json"
        )

        if not path.is_file():
            self.skipTest("Local diarization report is not available.")

        report = json.loads(path.read_text(encoding="utf-8"))

        duration_ms = report["duration_seconds"] * 1000
        speaker_ids = set(report["speaker_ids"])

        self.assertTrue(math.isfinite(duration_ms))
        self.assertGreater(duration_ms, 0)
        self.assertGreater(len(report["segments"]), 0)

        for index, segment in enumerate(report["segments"]):
            with self.subTest(segment=index):
                start = segment["start_ms"]
                end = segment["end_ms"]

                self.assertTrue(math.isfinite(start))
                self.assertTrue(math.isfinite(end))
                self.assertGreaterEqual(start, 0)
                self.assertGreater(end, start)
                self.assertLessEqual(end, duration_ms)
                self.assertIn(segment["speaker_id"], speaker_ids)


if __name__ == "__main__":
    unittest.main()
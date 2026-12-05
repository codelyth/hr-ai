"""Check real-model VAD behavior on silence and segment boundaries."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf

from audio.vad import SpeechDetector
from config import AUDIO_SAMPLE_RATE, PROCESSED_AUDIO_DIR


class TestSpeechDetector(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.detector = SpeechDetector()

    def test_silence_has_no_speech(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "silence.wav"

            sf.write(
                str(path),
                np.zeros(AUDIO_SAMPLE_RATE * 3),
                AUDIO_SAMPLE_RATE,
                subtype="PCM_16",
            )

            result = self.detector.detect(path)

        self.assertEqual(result["segments"], [])
        self.assertEqual(result["detected_region_duration_ms"], 0.0)
        self.assertEqual(result["detected_region_ratio"], 0.0)

    def test_sample_segment_boundaries_are_consistent(self):
        path = (
            PROCESSED_AUDIO_DIR
            / "SESSION_004"
            / "analysis_raw.wav"
        )

        if not path.is_file():
            self.skipTest("Local speech sample is not available.")

        result = self.detector.detect(path)

        self.assertGreater(len(result["segments"]), 0)

        previous_end = 0

        for segment in result["segments"]:
            start = segment["start_sample"]
            end = segment["end_sample"]

            self.assertGreaterEqual(start, previous_end)
            self.assertGreater(end, start)
            self.assertLessEqual(end, result["sample_count"])

            self.assertAlmostEqual(
                segment["start_ms"],
                start * 1000 / result["sample_rate"],
            )
            self.assertAlmostEqual(
                segment["end_ms"],
                end * 1000 / result["sample_rate"],
            )

            previous_end = end

        self.assertGreater(result["detected_region_ratio"], 0.0)
        self.assertLessEqual(result["detected_region_ratio"], 1.0)


if __name__ == "__main__":
    unittest.main()
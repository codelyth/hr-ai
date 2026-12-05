"""Test source and analysis audio duration comparisons."""

import unittest
from unittest.mock import patch

from audio.validation import (
    check_speech_duration,
    compare_audio_durations,
)

class TestAudioDurationComparison(unittest.TestCase):
    def test_close_durations_are_within_tolerance(self):
        with patch(
            "audio.validation.AUDIO_DURATION_TOLERANCE_MS", 100.0
        ):
            result = compare_audio_durations(3.0, 3.05)

        self.assertEqual(result["status"], "within_tolerance")
        self.assertAlmostEqual(result["difference_ms"], 50.0)
        self.assertEqual(result["tolerance_ms"], 100.0)

    def test_large_difference_is_outside_tolerance(self):
        with patch(
            "audio.validation.AUDIO_DURATION_TOLERANCE_MS", 100.0
        ):
            result = compare_audio_durations(3.0, 3.25)

        self.assertEqual(result["status"], "outside_tolerance")
        self.assertAlmostEqual(result["difference_ms"], 250.0)

    def test_missing_source_duration_is_unavailable(self):
        result = compare_audio_durations(None, 3.0)

        self.assertEqual(result["status"], "unavailable")
        self.assertIsNone(result["difference_ms"])


    def test_minimum_speech_duration_boundary(self):
        cases = [
            (0.0, False),
            (1340.0, False),
            (1999.0, False),
            (2000.0, True),
            (2500.0, True),
        ]

        with patch(
            "audio.validation.MIN_SPEECH_REGION_DURATION_MS", 2000
        ):
            for duration, expected_passed in cases:
                with self.subTest(duration=duration):
                    result = check_speech_duration(duration)

                    self.assertEqual(result["passed"], expected_passed)
                    self.assertEqual(
                        result["reason"],
                        None if expected_passed else "INSUFFICIENT_SPEECH",
                    )

    def test_invalid_speech_duration_is_rejected(self):
        for duration in (
            -1.0,
            float("nan"),
            float("inf"),
            float("-inf"),
        ):
            with self.subTest(duration=duration):
                with self.assertRaises(ValueError):
                    check_speech_duration(duration)

if __name__ == "__main__":
    unittest.main()
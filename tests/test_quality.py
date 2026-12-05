"""Test basic quality measurements using known synthetic signals."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf

from audio.quality import analyze_basic_quality
from config import AUDIO_SAMPLE_RATE


class TestBasicAudioQuality(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.audio_path = Path(self.temp_dir.name) / "test.wav"

    def write_audio(self, samples):
        """Write samples in the format expected by our analysis pipeline."""
        sf.write(
            str(self.audio_path),
            samples,
            AUDIO_SAMPLE_RATE,
            subtype="PCM_16",
        )

    def test_zero_signal(self):
        samples = np.zeros(AUDIO_SAMPLE_RATE)
        self.write_audio(samples)

        result = analyze_basic_quality(self.audio_path)

        self.assertEqual(result["sample_count"], AUDIO_SAMPLE_RATE)
        self.assertEqual(result["rms"], 0.0)
        self.assertIsNone(result["rms_dbfs"])
        self.assertEqual(result["peak_amplitude"], 0.0)
        self.assertEqual(result["dc_offset"], 0.0)
        self.assertEqual(result["near_full_scale_ratio"], 0.0)
        self.assertIn("ZERO_SIGNAL", result["warnings"])

    def test_sine_wave_level(self):
        time = np.arange(AUDIO_SAMPLE_RATE) / AUDIO_SAMPLE_RATE
        amplitude = 0.5
        frequency_hz = 100

        samples = amplitude * np.sin(
            2 * np.pi * frequency_hz * time
        )
        self.write_audio(samples)

        result = analyze_basic_quality(self.audio_path)

        expected_rms = amplitude / np.sqrt(2)
        expected_dbfs = 20 * np.log10(expected_rms)

        self.assertAlmostEqual(
            result["rms"], expected_rms, delta=0.0001
        )
        self.assertAlmostEqual(
            result["rms_dbfs"], expected_dbfs, delta=0.01
        )
        self.assertAlmostEqual(
            result["dc_offset"], 0.0, delta=0.0001
        )
        self.assertEqual(result["near_full_scale_ratio"], 0.0)
        self.assertEqual(result["warnings"], [])

    def test_near_full_scale_warning(self):
        samples = np.zeros(AUDIO_SAMPLE_RATE, dtype=np.int16)
        high_sample_count = AUDIO_SAMPLE_RATE // 50

        samples[:high_sample_count] = np.iinfo(np.int16).max
        self.write_audio(samples)

        result = analyze_basic_quality(self.audio_path)

        self.assertAlmostEqual(
            result["near_full_scale_ratio"],
            0.02,
            delta=0.000001,
        )
        self.assertIn("POSSIBLE_CLIPPING", result["warnings"])


if __name__ == "__main__":
    unittest.main()
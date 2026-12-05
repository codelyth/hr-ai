"""Test metadata handling for missing files and absent audio streams."""

from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from audio.metadata import get_audio_metadata


class TestAudioMetadata(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.directory = Path(self.temp_dir.name)

    def test_missing_file_is_rejected(self):
        missing_path = self.directory / "missing.mp4"

        with patch("audio.metadata.subprocess.run") as run:
            with self.assertRaises(FileNotFoundError):
                get_audio_metadata(missing_path)

            run.assert_not_called()

    def test_missing_audio_stream_is_rejected(self):
        source = self.directory / "video_only.mp4"
        source.touch()

        probe_result = subprocess.CompletedProcess(
            args=["ffprobe"],
            returncode=0,
            stdout='{"streams": [], "format": {"duration": "3.0"}}',
            stderr="",
        )

        with patch(
            "audio.metadata.shutil.which",
            return_value="ffprobe",
        ):
            with patch(
                "audio.metadata.subprocess.run",
                return_value=probe_result,
            ):
                with self.assertRaisesRegex(
                    ValueError,
                    "No audio stream found",
                ):
                    get_audio_metadata(source)

    def test_ffprobe_failure_preserves_error_details(self):
        source = self.directory / "corrupt.mp4"
        source.touch()

        probe_error = subprocess.CalledProcessError(
            returncode=1,
            cmd=["ffprobe"],
            stderr="Invalid data found when processing input",
        )

        with patch(
            "audio.metadata.shutil.which",
            return_value="ffprobe",
        ):
            with patch(
                "audio.metadata.subprocess.run",
                side_effect=probe_error,
            ):
                with self.assertRaisesRegex(
                    RuntimeError,
                    "Invalid data found when processing input",
                ) as caught:
                    get_audio_metadata(source)

        self.assertIs(caught.exception.__cause__, probe_error)

if __name__ == "__main__":
    unittest.main()
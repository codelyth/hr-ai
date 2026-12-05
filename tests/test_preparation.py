"""Test session protection and cleanup after preparation failures."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from audio.preparation import prepare_audio


class TestAudioPreparation(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.output_dir = Path(self.temp_dir.name)

        # These tests focus on session handling, not source metadata.
        self.metadata_patch = patch(
            "audio.preparation.get_audio_metadata",
            return_value={},
        )
        self.metadata_patch.start()
        self.addCleanup(self.metadata_patch.stop)

        self.output_patch = patch(
            "audio.preparation.PROCESSED_AUDIO_DIR",
            self.output_dir,
        )
        self.output_patch.start()
        self.addCleanup(self.output_patch.stop)

    def test_existing_session_is_preserved(self):
        session_dir = self.output_dir / "EXISTING"
        session_dir.mkdir()

        marker = session_dir / "keep.txt"
        marker.write_text("existing data", encoding="utf-8")

        with patch("audio.preparation.extract_audio") as extract:
            with self.assertRaises(FileExistsError):
                prepare_audio("unused.mp4", "EXISTING")

            extract.assert_not_called()

        self.assertEqual(
            marker.read_text(encoding="utf-8"),
            "existing data",
        )

    def test_extraction_failure_removes_partial_session(self):
        def fail_extraction(source, destination):
            destination.write_bytes(b"partial output")
            raise RuntimeError("Simulated extraction failure")

        with patch(
            "audio.preparation.extract_audio",
            side_effect=fail_extraction,
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                "Simulated extraction failure",
            ):
                prepare_audio("unused.mp4", "FAILED_EXTRACTION")

        self.assertFalse(
            (self.output_dir / "FAILED_EXTRACTION").exists()
        )

    def test_validation_failure_removes_session(self):
        def create_output(source, destination):
            destination.write_bytes(b"invalid audio")

        with patch(
            "audio.preparation.extract_audio",
            side_effect=create_output,
        ):
            with patch(
                "audio.preparation.validate_analysis_audio",
                side_effect=ValueError("Simulated validation failure"),
            ):
                with self.assertRaisesRegex(
                    ValueError,
                    "Simulated validation failure",
                ):
                    prepare_audio("unused.mp4", "FAILED_VALIDATION")

        self.assertFalse(
            (self.output_dir / "FAILED_VALIDATION").exists()
        )

    def test_quality_failure_removes_session(self):
        def create_output(source, destination):
            destination.write_bytes(b"test audio")

        with patch(
            "audio.preparation.extract_audio",
            side_effect=create_output,
        ):
            with patch(
                "audio.preparation.validate_analysis_audio",
                return_value={"duration_seconds": 3.0},
            ):
                with patch(
                    "audio.preparation.analyze_basic_quality",
                    side_effect=ValueError("Simulated quality failure"),
                ):
                    with self.assertRaisesRegex(
                        ValueError,
                        "Simulated quality failure",
                    ):
                        prepare_audio("unused.mp4", "FAILED_QUALITY")

        self.assertFalse(
            (self.output_dir / "FAILED_QUALITY").exists()
        )

if __name__ == "__main__":
    unittest.main()
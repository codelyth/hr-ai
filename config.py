from pathlib import Path
from dotenv import load_dotenv

# Project root directory
BASE_DIR = Path(__file__).resolve().parent

# Load local environment variables
load_dotenv(BASE_DIR / ".env")

# Local data directories
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_AUDIO_DIR = DATA_DIR / "processed" / "audio"

# Source code directories
AUDIO_DIR = BASE_DIR / "audio"
VISION_DIR = BASE_DIR / "vision"

# Default speech-processing audio format
AUDIO_SAMPLE_RATE = 16_000
AUDIO_CHANNELS = 1

# Basic quality heuristics for normalized audio samples
QUALITY_NEAR_FULL_SCALE_THRESHOLD = 0.999
QUALITY_NEAR_FULL_SCALE_WARNING_RATIO = 0.01

# Number of audio frames read at a time for quality analysis
QUALITY_BLOCK_SIZE = 65_536

# Initial tolerance for source/output audio duration comparison
AUDIO_DURATION_TOLERANCE_MS = 100.0

# Initial voice activity detection settings
VAD_THRESHOLD = 0.5
VAD_MIN_SPEECH_DURATION_MS = 250
VAD_MIN_SILENCE_DURATION_MS = 100
VAD_SPEECH_PAD_MS = 30

# Minimum detected speech-region duration for downstream prediction
MIN_SPEECH_REGION_DURATION_MS = 2_000

def create_data_directories() -> None:
    """Create local directories required by the processing pipeline."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
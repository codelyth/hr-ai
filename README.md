
# HRAI

**Human Response Analysis & Intelligence**

An AI-powered multimodal system for speaker identification, speech transcription, and emotion analysis using audio, text, and visual data.

## Features

- Speech-to-Text Transcription
- Speaker Diarization
- Acoustic Feature Extraction
- Audio Emotion Recognition
- Text Sentiment Analysis
- Facial Expression Analysis
- Multimodal Emotion Analysis

## Technologies

- Python 3.11
- OpenAI Whisper
- Librosa
- Pyannote.audio
- OpenCV
- Hugging Face Transformers
- Streamlit

## Project Structure

- `audio/` — Audio processing and NLP
- `vision/` — Computer vision
- `fusion/` — Multimodal analysis
- `app/` — User interface
- `tests/` — Unit and integration tests
- `data/` — Local datasets and recordings

## Development Workflow

- `master` — Stable project version
- `feature/audio-processing` — Audio and NLP development
- `feature/computer-vision` — Computer vision development

## Setup

1. Clone the repository.
2. Create a Python 3.11 virtual environment.
3. Install dependencies:

   `python -m pip install -r requirements.txt`

4. Copy `.env.example` to `.env` and configure the required environment variables.

## Computer Vision Module

The `vision/` directory contains the live/video facial analysis pipeline. Its
native C/C++ engine currently provides:

- OpenCV camera and video ingestion;
- YuNet face detection and stable multi-person `track_id` values;
- 478 MediaPipe 3D face landmarks and 52 blendshapes;
- seven basic facial-expression probabilities with temporal smoothing;
- frame quality, head-motion and non-rigid facial-motion measurements;
- versioned JSONL output for dataset collection;
- explicit uncertainty and `valid_for_employment_decision=false` safeguards.

Install the Python research environment and download the externally licensed
model assets:

```powershell
cd vision
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[mediapipe,dev]"
.\scripts\download-models.ps1
```

Build and test the native engine using the commands in
[`vision/README.md`](vision/README.md), then start the live preview with:

```powershell
.\native\run-camera.ps1 -Camera 0
```

The `lie`/`truth` fields are reserved research outputs and are not exposed as
predictions until a separately documented model is trained and evaluated.

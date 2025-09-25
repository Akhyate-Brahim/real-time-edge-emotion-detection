## Emotion Detection — Clean Skeleton

This is a minimal, clean starting point for a real-time emotion detection app using Flask, OpenCV, and ONNX Runtime. It streams frames from a webcam and exposes a simple HTTP endpoint you can extend.

### Quick Start
- Python 3.9+
- Create env and install:
  - `python -m venv .venv && source .venv/bin/activate`
  - `pip install -r requirements.txt`
- Run the server:
  - `python -m app`
  - Open `http://localhost:5000/video_feed`

### Configuration
- Copy `.env.example` to `.env` and adjust:
  - `MODEL_PATH`: ONNX model path (e.g., `models/model.onnx`)
  - `EXECUTION_PROVIDERS`: `CUDAExecutionProvider,CPUExecutionProvider` or `CPUExecutionProvider`
  - `CAMERA_INDEX`: default `0`
  - `PORT`: default `5000`

### Project Structure
- `app/`: Application package
  - `web.py`: Flask app + routes
  - `video/streamer.py`: Streaming generator
  - `inference/`: Model loading and preprocessing
  - `detection/`: Detector interface (stub)
- `assets/`: Place UI assets if needed
- `models/`: Put your ONNX model here (optional)
- `requirements.txt`, `Dockerfile`, `Makefile`, `.env.example`

### Notes
- If no model is provided, the stream runs in "no-model" mode. Add your model and logic in `inference/` and `detection/` as you build.
- For GPU, install `onnxruntime-gpu` instead of `onnxruntime`.

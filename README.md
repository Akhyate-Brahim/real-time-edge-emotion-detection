# Real-Time Edge Emotion Detection

Real-time facial emotion recognition designed for edge devices. The pipeline detects faces with YuNet (ONNX via OpenCV) and classifies emotions with a QCS-trained backbone (PyTorch), providing robust predictions per face in live video and on still images.


<div align="center">
  <img src="images/tennis_stars.jpg" alt="Example: tennis_stars" width="49%" />
  <img src="images/angry.jpg" alt="Example: angry" width="49%" />
</div>

---

## Overview

- Face detection: YuNet (ultra-light, real-time) loaded directly as an ONNX model through OpenCV’s `FaceDetectorYN`.
- Emotion classification: QCS (Quadruplet Cross Similarity) training framework with a transformer-based backbone; inference uses the distilled backbone + classifier only.
- Live webcam inference and single-image processing, with per-face labels and probabilities, plus optional top-3 emotions display.

For background on the two architectures and reported benchmarks, see `architectures.md` and `images/qcs_algorithm.md`.

---

## Models

### Face Detection — YuNet
- Ultra-light, real-time face detector shipped as ONNX and used via OpenCV’s `FaceDetectorYN` API. In this repo, YuNet finds bounding boxes and 5-point landmarks, which drive cropped inputs for the classifier.
- Where used: `emotion_detector.py` → `cv2.FaceDetectorYN.create(...)` then `detector.detect(frame)`.

![YuNet: ONNX face detector via OpenCV](images/yunet.jpg)

References
- OpenCV docs (FaceDetectorYN / YuNet): https://docs.opencv.org/4.x/d0/dd4/tutorial_dnn_face.html
- YuNet model card (Hugging Face): https://huggingface.co/opencv/face_detection_yunet

### Emotion Classification — QCS
- QCS (Quadruplet Cross Similarity) is a training-time framework that refines a backbone with cross-similarity attention across image pairs; at inference, you deploy only the distilled backbone + classifier. We load a FERPlus 8-class backbone and run a standard forward for logits.
- Where used: `emotion_detector.py` → `from models.QCS_8cls_ferplus import pyramid_trans_expr`; weights in `resources/qcs_*.pth`.

![QCS: Training-time feature refinement (inference uses backbone)](images/qcs.png)

References
- QCS paper (AAAI 2025): https://arxiv.org/abs/2411.01988
- Reference code (PyTorch): https://github.com/birdwcp/QCS

---

## How It Works

1) Capture a frame from webcam (or load an image).
2) Detect faces and 5-point landmarks using YuNet (`face_detection_yunet.onnx`).
3) Crop and normalize each face to 224×224, feed to the QCS-trained backbone.
4) Softmax to get emotion probabilities; draw bounding boxes, top-1 label (+prob), and optional top-3 labels.

Key files:
- `emotion_detector.py`
  - Loads YuNet: `cv2.FaceDetectorYN.create(yunet_path, "", (320,320), ...)`.
  - Loads QCS backbone: `from models.QCS_8cls_ferplus import pyramid_trans_expr` via `QCS-main/`.
  - Applies transforms, runs the model, annotates frames (`process_frame`).
- `process_image.py`: Runs the same pipeline on a single image and saves an annotated output.

Label set (FERPlus 8 classes): Neutral, Happy, Surprise, Sad, Anger, Disgust, Fear, Contempt.

---

## Setup

Prerequisites
- Python 3.9+
- PyTorch (CPU or CUDA), torchvision
- OpenCV (`opencv-python`)


Models and assets
- YuNet ONNX: `face_detection_yunet.onnx`.
- QCS weights (choose one in `resources/`):
  - `qcs_fp16_state.pth` (default in code; good for GPU)
  - `qcs_fp32_state.pth` (portable, CPU-friendly)
  - `qcs_int8_state.pth` / `qcs_int8pack_weights.npz` (quantized option)
- QCS source is vendored under `QCS-main/` and imported at runtime.

If you need environment variables or ports (for older Flask skeleton), ignore them—this repo runs locally from Python scripts.

---

## Run

Webcam (ESC to exit)
- `python emotion_detector.py`
  - Optional: set a different camera index in `run_emotion_detection(camera_index=1)`.

Single image
- `python process_image.py images/angry.jpg -o output_angry.jpg`
- Output is an annotated image with boxes + labels and probabilities.

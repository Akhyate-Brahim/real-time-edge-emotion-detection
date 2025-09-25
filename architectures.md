# Emotion Detection Project — Models, Accuracy, and Sources

## 1) YuNet (face detection)

**What it is.** OpenCV’s ultra-light, real-time face detector (ONNX) with multi-scale heads that output bounding boxes + 5 landmarks; used via `cv::FaceDetectorYN` / `cv.dnn`. ([OpenCV Documentation][1])

**How it works (very short).** Compact backbone built from depthwise-separable conv blocks; UNet/FPN-style top-down fusion; per-scale heads for **bbox (4)**, **confidence**, **5 landmarks (10)**; NMS merges results. (Architecture refs from OpenCV docs/blog.) ([OpenCV Documentation][1])

**Reported accuracy (WIDER Face, Validation set).**

* **AP_easy 0.830, AP_medium 0.824, AP_hard 0.708** (OpenCV model docs). ([OpenCV Documentation][1])
  *(You’ll also see close variants like 0.834/0.824/0.708 on the Hugging Face card, depending on export & eval settings.)* ([Hugging Face][2])

**Where to get it.**

* OpenCV docs (model + metrics): *DNN-based Face Detection* — **YuNet**. ([OpenCV Documentation][1])
* Official model card (alt numbers): **Hugging Face: opencv/face_detection_yunet**. ([Hugging Face][2])
* Peer-reviewed paper (Machine Intelligence Research): *YuNet: A Tiny Millisecond-level Face Detector* (WIDER Face results & efficiency). ([SpringerLink][3])

## 2) QCS (Quadruplet Cross Similarity) for FER (image-based emotion classification)

**What it is.** A **training-time** framework that plugs into a standard image classifier (authors use a transformer-based **POSTER++** backbone). It adds **Cross Similarity Attention (CSA)** across image pairs and trains with a **quadruplet** of branches (anchor / positive / two negatives) to amplify expression-discriminative regions and suppress interference. At test-time the cross modules are removed—**you deploy just the base backbone + classifier**. Proposed at **AAAI 2025**. ([arXiv][4])

**How it works (very short).**
CSA computes position-sensitive similarity between feature maps of *different images* (e.g., anchor↔positive/negative), guiding residual updates that are distilled back into the base branch (contrastive residual distillation). Quadruplet branches are wired in a centrally symmetric loop to stabilize gradients; inference keeps a single branch. ([arXiv][4])

**Reported accuracy (single-model, as reported in the paper).**

* **RAF-DB:** **92.50%** (QCS, ours); **93.02%** with AffectNet-8 pretraining (QCS‡).
* **FERPlus:** **91.41%** (QCS, ours); **91.85%** with pretraining (QCS‡).
* **AffectNet-7:** **67.94%** (QCS, ours).
* **AffectNet-8:** **64.30%** (QCS, ours).  ([arXiv][4])

**Where to get it.**

* **Paper:** arXiv (full text & tables) • AAAI proceedings page. ([arXiv][4])
* **Code:** Official PyTorch repo (**birdwcp/QCS**) — reference implementation on **POSTER++**. ([GitHub][5])
* **Backbone (context):** POSTER++ paper (baseline FER accuracies & design). ([arXiv][6])

---

### References

1. OpenCV Docs — *DNN-based Face Detection (YuNet metrics on WIDER Face Val)*. ([OpenCV Documentation][1])
2. YuNet paper — *YuNet: A Tiny Millisecond-level Face Detector*, Machine Intelligence Research (PDF). ([SpringerLink][3])
3. Hugging Face model card — *opencv/face_detection_yunet* (alt AP numbers). ([Hugging Face][2])
4. OpenCV Blog — *Cascade Classifier vs. YuNet* (background/overview). ([OpenCV][7])
5. QCS paper — *QCS: Feature Refining from Quadruplet Cross Similarity for Facial Expression Recognition* (arXiv/AAAI). ([arXiv][4])
6. QCS GitHub — **birdwcp/QCS** (PyTorch; POSTER++ backbone). ([GitHub][5])
7. POSTER++ paper — *POSTER++: A simpler and stronger facial expression recognition network*. ([arXiv][6])

> Drop this whole section into your report. It names the models, gives concrete benchmark numbers, and cites peer-reviewed/official sources for each.

[1]: https://docs.opencv.org/4.x/d0/dd4/tutorial_dnn_face.html?utm_source=chatgpt.com "DNN-based Face Detection And Recognition"
[2]: https://huggingface.co/opencv/face_detection_yunet?utm_source=chatgpt.com "opencv/face_detection_yunet"
[3]: https://link.springer.com/content/pdf/10.1007/s11633-023-1423-y.pdf?utm_source=chatgpt.com "YuNet: A Tiny Millisecond-level Face Detector"
[4]: https://arxiv.org/html/2411.01988v5 "QCS: Feature Refining from Quadruplet Cross Similarity for Facial Expression Recognition"
[5]: https://github.com/birdwcp/QCS?utm_source=chatgpt.com "[AAAI 2025] QCS:Feature Refining from Quadruplet Cross ..."
[6]: https://arxiv.org/abs/2301.12149?utm_source=chatgpt.com "POSTER++: A simpler and stronger facial expression recognition network"
[7]: https://opencv.org/blog/opencv-face-detection-cascade-classifier-vs-yunet/?utm_source=chatgpt.com "OpenCV Face Detection: Cascade Classifier vs. YuNet"

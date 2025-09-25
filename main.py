import cv2
import torch
import torch.nn.functional as F
from torchvision import transforms
import numpy as np
import sys
import os

# -------------------
# CONFIG
# -------------------
YUNET_ONNX = "face_detection_yunet.onnx"
QCS_ROOT = "./QCS-main"
CKPT_INT8 = "./resources/qcs_fp32_state.pth"  # your quantized checkpoint

FERPLUS_LABELS = [
    "Neutral","Happy","Surprise","Sad",
    "Anger","Disgust","Fear","Contempt"
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406],
                         std=[0.229,0.224,0.225]),
])

# -------------------
# LOAD QCS MODEL
# -------------------
sys.path.append(QCS_ROOT)
from models.QCS_8cls_ferplus import pyramid_trans_expr
model = pyramid_trans_expr(img_size=224, num_classes=len(FERPLUS_LABELS))
model = torch.nn.DataParallel(model)

state_dict = torch.load(CKPT_INT8, map_location="cpu")
# fix "module." mismatch if needed
has_module_model = any(k.startswith("module.") for k in model.state_dict().keys())
has_module_sd = any(k.startswith("module.") for k in state_dict.keys())
if has_module_sd and not has_module_model:
    state_dict = {k.replace("module.", "", 1): v for k,v in state_dict.items()}
elif not has_module_sd and has_module_model:
    state_dict = {f"module.{k}": v for k,v in state_dict.items()}

model.load_state_dict(state_dict, strict=False)
model = model.to(DEVICE).eval()
print("[QCS] Quantized model loaded")

# -------------------
# LOAD YUNET
# -------------------
detector = cv2.FaceDetectorYN.create(
    YUNET_ONNX, "", (320, 320), score_threshold=0.9, nms_threshold=0.3
)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Webcam not found!"); exit()

ret, frame = cap.read()
h, w = frame.shape[:2]
detector.setInputSize((w, h))

# -------------------
# LOOP
# -------------------
with torch.no_grad():
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        retval, detections = detector.detect(frame)
        if detections is not None:
            faces = []
            boxes = []
            for face in detections:
                x, y, bw, bh = face[:4].astype(int)
                boxes.append((x, y, bw, bh))
                crop = frame[y:y+bh, x:x+bw]
                if crop.size == 0:
                    continue
                crop_tensor = transform(crop).unsqueeze(0).to(DEVICE)
                faces.append(crop_tensor)

            if faces:
                batch = torch.cat(faces, dim=0)
                # FIXED: call with None args
                logits = model(batch, None, None, None)
                probs = F.softmax(logits, dim=1)
                preds = probs.argmax(dim=1).cpu().numpy()

                for (x, y, bw, bh), pred in zip(boxes, preds):
                    label = FERPLUS_LABELS[pred]
                    cv2.rectangle(frame, (x,y), (x+bw,y+bh), (0,255,0), 2)
                    cv2.putText(frame, label, (x,y-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        cv2.imshow("Face + Emotion Detection", frame)
        if cv2.waitKey(1) & 0xFF == 27:  # ESC
            break

cap.release()
cv2.destroyAllWindows()

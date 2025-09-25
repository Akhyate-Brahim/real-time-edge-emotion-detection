import cv2
import torch
import torch.nn.functional as F
from torchvision import transforms
import numpy as np
import sys
import os

def setup_emotion_detector(yunet_path="face_detection_yunet.onnx",
                         qcs_root="./QCS-main",
                         model_path="./resources/qcs_fp16_state.pth"):
    """Setup the emotion detection model and face detector."""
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

    # Load QCS model
    sys.path.append(qcs_root)
    from models.QCS_8cls_ferplus import pyramid_trans_expr
    model = pyramid_trans_expr(img_size=224, num_classes=len(FERPLUS_LABELS))
    model = torch.nn.DataParallel(model)

    state_dict = torch.load(model_path, map_location="cpu")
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

    # Load YuNet detector
    detector = cv2.FaceDetectorYN.create(
        yunet_path, "", (320, 320), score_threshold=0.9, nms_threshold=0.3
    )

    return model, detector, transform, DEVICE, FERPLUS_LABELS

def process_frame(frame, model, detector, transform, device, labels):
    """Process a single frame and return the annotated frame."""
    retval, detections = detector.detect(frame)
    if detections is not None:
        faces = []
        boxes = []
        for face in detections:
            # Get bounding box
            x, y, bw, bh = face[:4].astype(int)
            boxes.append((x, y, bw, bh))
            
            # Get facial landmarks (5 points: right eye, left eye, nose tip, right mouth, left mouth)
            landmarks = face[4:14].reshape(-1, 2).astype(int)
            
            # Draw landmarks with different colors for each feature
            landmark_colors = [
                (255,0,0),   # Right eye (Blue)
                (255,0,0),   # Left eye (Blue)
                (0,255,0),   # Nose tip (Green)
                (0,0,255),   # Right mouth corner (Red)
                (0,0,255)    # Left mouth corner (Red)
            ]
            
            # Draw landmarks
            for point, color in zip(landmarks, landmark_colors):
                cv2.circle(frame, tuple(point), 2, color, -1)
            
            # Process face for emotion detection
            crop = frame[y:y+bh, x:x+bw]
            if crop.size == 0:
                continue
            crop_tensor = transform(crop).unsqueeze(0).to(device)
            faces.append(crop_tensor)

        if faces:
            batch = torch.cat(faces, dim=0)
            with torch.no_grad():
                logits = model(batch, None, None, None)
                probs = F.softmax(logits, dim=1)
                preds = probs.argmax(dim=1).cpu().numpy()
                prob_values = probs.max(dim=1)[0].cpu().numpy()  # Get probability values

            # Adjust text size based on number of faces
            num_faces = len(boxes)
            if num_faces > 10:
                font_scale = 0.3
                thickness = 1
                box_thickness = 1
            elif num_faces > 5:
                font_scale = 0.4
                thickness = 1
                box_thickness = 1
            else:
                font_scale = 0.5
                thickness = 1
                box_thickness = 2

            # Draw boxes and labels with probabilities
            for (x, y, bw, bh), pred, prob in zip(boxes, preds, prob_values):
                # Draw box
                cv2.rectangle(frame, (x,y), (x+bw,y+bh), (255,255,255), box_thickness)

                # Main emotion label with probability
                label = f"{labels[pred]} ({prob:.2f})"
                
                # Calculate text position and size
                (label_w, label_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
                
                # Create semi-transparent overlay for text background
                text_bg_y1 = max(0, y-label_h-baseline-5)  # Ensure we don't go outside image
                text_bg_y2 = max(0, y)
                overlay = frame.copy()
                cv2.rectangle(overlay, (x, text_bg_y1), (x+label_w, text_bg_y2), (64,64,64), -1)
                alpha = 0.6
                cv2.addWeighted(overlay, alpha, frame, 1-alpha, 0, frame)
                
                # Draw main emotion text
                cv2.putText(frame, label, (x, max(15, y-5)), 
                          cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255,255,255), thickness)

                # Get top-3 emotions if there's space
                if num_faces <= 5:  # Only show top-3 for fewer faces
                    top3_indices = torch.topk(probs[boxes.index((x,y,bw,bh))], 3)[1].cpu().numpy()
                    top3_probs = torch.topk(probs[boxes.index((x,y,bw,bh))], 3)[0].cpu().numpy()
                    
                    for i, (idx, p) in enumerate(zip(top3_indices, top3_probs)):
                        if idx != pred:  # Skip if it's the same as main emotion
                            emotion_text = f"{labels[idx]}: {p:.2f}"
                            # Position text below face, with spacing based on font size
                            text_y = min(frame.shape[0]-5, y+bh+int(15*font_scale)+(i*int(20*font_scale)))
                            cv2.putText(frame, emotion_text, (x, text_y),
                                      cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255,255,255), thickness)

    return frame

def run_emotion_detection(camera_index=0):
    """Run the emotion detection on webcam feed."""
    model, detector, transform, device, labels = setup_emotion_detector()

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("Webcam not found!"); return

    ret, frame = cap.read()
    h, w = frame.shape[:2]
    detector.setInputSize((w, h))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = process_frame(frame, model, detector, transform, device, labels)
        cv2.imshow("Face + Emotion Detection", frame)
        if cv2.waitKey(1) & 0xFF == 27:  # ESC
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_emotion_detection()
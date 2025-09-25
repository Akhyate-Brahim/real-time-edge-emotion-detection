import cv2

# Load the YuNet face detection model
model_path = "face_detection_yunet_2023mar.onnx"  # path to the downloaded YuNet ONNX model
# Create a YuNet face detector with a 320x320 input size and default thresholds
detector = cv2.FaceDetectorYN.create(model_path, "", (320, 320), score_threshold=0.9, nms_threshold=0.3)

# Initialize webcam video capture
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Webcam not found!"); exit()

# Get one frame to determine frame size
ret, frame = cap.read()
h, w = frame.shape[:2]
# Set the detector input size to match video frame size for better accuracy
detector.setInputSize((w, h))

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Detect faces in the frame (YuNet returns a tuple (retval, detections))
    retval, detections = detector.detect(frame)
    if detections is not None:
        for face in detections:
            # Each 'face' is an array: [xmin, ymin, width, height, confidence, ...landmarks...]
            x, y, w, h = face[:4].astype(int)
            conf = face[4]
            # Draw the face bounding box
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, f"{conf:.2f}", (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    cv2.imshow("YuNet Face Detection", frame)
    if cv2.waitKey(1) == 27:  # ESC key to break
        break

cap.release()
cv2.destroyAllWindows()

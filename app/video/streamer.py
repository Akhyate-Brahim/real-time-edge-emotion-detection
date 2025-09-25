import os
import time
import cv2
import numpy as np

from ..inference.model import ModelRunner
from ..inference.preprocess import to_gray, resize_and_normalize
from ..detection.detector import NoopDetector


class VideoStreamer:
    def __init__(self, model_path: str | None, providers: list[str], camera_index: int = 0):
        self.model = ModelRunner(model_path=model_path, providers=providers)
        self.detector = NoopDetector()
        self.camera_index = camera_index

    def _open_camera(self):
        cam = cv2.VideoCapture(self.camera_index)
        if not cam.isOpened():
            return None
        return cam

    def frames(self):
        cam = self._open_camera()
        last = time.time()
        fps = 0.0

        while True:
            if cam is None:
                # Synthetic frame when no camera is available
                frame = np.zeros((240, 320, 3), dtype=np.uint8)
                msg = "No camera"
                cv2.putText(frame, msg, (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                ok = True
            else:
                ok, frame = cam.read()

            if not ok:
                break

            now = time.time()
            dt = now - last
            last = now
            fps = 0.9 * fps + 0.1 * (1.0 / dt if dt > 0 else 0.0)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            box = self.detector.detect(rgb)

            if box is not None:
                x, y, w, h = box
                crop = rgb[max(0, y - 10): y + h + 10, max(0, x - 10): x + w + 10]
                gray = to_gray(crop)
                inp = resize_and_normalize(gray)
                pred = self.model.predict(inp)
                label = int(np.argmax(pred)) if pred is not None else -1
                cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            else:
                label = -1

            status = (
                f"fps: {fps:4.1f} | "
                f"model: {'ok' if self.model.loaded else 'none'} | "
                f"pred: {label if label >= 0 else 'n/a'}"
            )
            cv2.putText(frame, status, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            frame = cv2.flip(frame, 1)

            ret, buffer = cv2.imencode('.jpg', frame)
            if not ret:
                break
            jpg = buffer.tobytes()

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + jpg + b'\r\n')

        if cam is not None:
            cam.release()

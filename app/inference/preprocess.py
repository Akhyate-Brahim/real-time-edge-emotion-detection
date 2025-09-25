import cv2
import numpy as np


def to_gray(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def resize_and_normalize(image: np.ndarray, size: tuple[int, int] = (48, 48)) -> np.ndarray:
    resized = cv2.resize(image, size)
    x = resized.astype("float32") / 255.0
    return x.reshape(1, size[0], size[1], 1)

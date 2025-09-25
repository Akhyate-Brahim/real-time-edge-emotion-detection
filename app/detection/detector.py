from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


class Detector:
    def detect(self, image_rgb: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        raise NotImplementedError


class NoopDetector(Detector):
    def detect(self, image_rgb: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        return None

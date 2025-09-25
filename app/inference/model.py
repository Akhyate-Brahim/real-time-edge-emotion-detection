from __future__ import annotations

import os
from typing import Optional

import numpy as np


class ModelRunner:
    def __init__(self, model_path: Optional[str], providers: list[str] | None = None):
        self.path = model_path
        self.providers = providers or ["CPUExecutionProvider"]
        self.session = None
        self.loaded = False
        self._load()

    def _load(self):
        if not self.path or not os.path.exists(self.path):
            self.loaded = False
            return
        try:
            import onnxruntime as rt

            options = rt.SessionOptions()
            options.graph_optimization_level = rt.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.session = rt.InferenceSession(self.path, sess_options=options, providers=self.providers)
            self.loaded = True
        except Exception:
            self.session = None
            self.loaded = False

    def predict(self, x: np.ndarray) -> Optional[np.ndarray]:
        if not self.loaded or self.session is None:
            return None
        inp_name = self.session.get_inputs()[0].name
        out_name = self.session.get_outputs()[0].name
        out = self.session.run([out_name], {inp_name: x})[0]
        return out

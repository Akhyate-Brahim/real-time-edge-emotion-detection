import numpy as np

from app.inference.preprocess import resize_and_normalize


def test_resize_and_normalize_shape_and_range():
    img = (np.random.rand(64, 64) * 255).astype("uint8")
    x = resize_and_normalize(img, (48, 48))
    assert x.shape == (1, 48, 48, 1)
    assert float(x.min()) >= 0.0 and float(x.max()) <= 1.0

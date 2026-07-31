from __future__ import annotations

import numpy as np


def clip_hu(image: np.ndarray, hu_min: float, hu_max: float) -> np.ndarray:
    return np.clip(image, hu_min, hu_max)


def zscore_norm(image: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    mean = float(image.mean())
    std = float(image.std())
    return (image - mean) / max(std, eps)


def preprocess_ct(image: np.ndarray, hu_clip: tuple[float, float], use_zscore: bool = True) -> np.ndarray:
    out = clip_hu(image, hu_min=float(hu_clip[0]), hu_max=float(hu_clip[1]))
    if use_zscore:
        out = zscore_norm(out)
    return out.astype(np.float32)

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

import numpy as np
from PIL import Image


class MaskMapper:
    def __init__(self, raw_values: List[int]):
        if not raw_values:
            raise ValueError("mask raw values must not be empty")
        self.raw_values = [int(v) for v in raw_values]
        self.raw_to_idx = {v: i for i, v in enumerate(self.raw_values)}

    def map_mask(self, mask_raw: np.ndarray) -> np.ndarray:
        unique_vals = np.unique(mask_raw)
        unknown = [int(v) for v in unique_vals if int(v) not in self.raw_to_idx]
        if unknown:
            raise ValueError(
                f"Mask contains unknown raw values: {unknown}. "
                f"Allowed values are {self.raw_values}."
            )

        mapped = np.zeros_like(mask_raw, dtype=np.uint8)
        for raw_v, idx_v in self.raw_to_idx.items():
            mapped[mask_raw == raw_v] = idx_v
        return mapped


def inspect_mask_values(mask_paths: Iterable[Path]) -> List[int]:
    unique_all = set()
    for p in mask_paths:
        arr = np.array(Image.open(p).convert("L"), dtype=np.uint8)
        unique_all.update(int(v) for v in np.unique(arr))
    return sorted(unique_all)

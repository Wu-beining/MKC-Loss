from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

import numpy as np

from src.datasets.io_nifti import load_nifti


class MaskMapper:
    def __init__(self, raw_values: List[int], positive_values: List[int] | None = None):
        self.raw_values = [int(v) for v in raw_values]
        if not self.raw_values:
            raise ValueError("mask values must not be empty")
        self.positive_values = sorted({int(v) for v in (positive_values or [])})
        unknown_positive = [v for v in self.positive_values if v not in self.raw_values]
        if unknown_positive:
            raise ValueError(f"positive values must be a subset of raw values, got {unknown_positive}")

        self.binary_mode = len(self.positive_values) > 0
        self.num_classes = 2 if self.binary_mode else len(self.raw_values)
        self.raw_to_idx = {v: i for i, v in enumerate(self.raw_values)}

    def map_mask(self, mask_raw: np.ndarray) -> np.ndarray:
        unique_vals = np.unique(mask_raw)
        unknown = [int(v) for v in unique_vals if int(v) not in self.raw_to_idx]
        if unknown:
            raise ValueError(
                f"Mask has unknown values: {unknown}. Allowed values: {self.raw_values}"
            )

        mapped = np.zeros_like(mask_raw, dtype=np.uint8)
        if self.binary_mode:
            positive = np.isin(mask_raw, self.positive_values)
            mapped[positive] = 1
            return mapped

        for raw_v, idx_v in self.raw_to_idx.items():
            mapped[mask_raw == raw_v] = idx_v
        return mapped


def inspect_mask_values(mask_paths: Iterable[Path]) -> List[int]:
    all_vals = set()
    for p in mask_paths:
        arr, _, _ = load_nifti(p)
        all_vals.update(int(v) for v in np.unique(arr))
    return sorted(all_vals)

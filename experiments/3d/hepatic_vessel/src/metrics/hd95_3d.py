from __future__ import annotations

from typing import Dict, List

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt


def _surface(mask: np.ndarray) -> np.ndarray:
    if not np.any(mask):
        return np.zeros_like(mask, dtype=bool)
    eroded = binary_erosion(mask, structure=np.ones((3, 3, 3), dtype=bool), border_value=0)
    return np.logical_xor(mask, eroded)


def hd95_binary(pred: np.ndarray, gt: np.ndarray, spacing, empty_value: float = 1000.0) -> float:
    pred = pred.astype(bool)
    gt = gt.astype(bool)

    if not np.any(pred) and not np.any(gt):
        return 0.0
    if not np.any(pred) or not np.any(gt):
        return float(empty_value)

    pred_s = _surface(pred)
    gt_s = _surface(gt)
    if not np.any(pred_s) or not np.any(gt_s):
        return float(empty_value)

    dt_gt = distance_transform_edt(~gt_s, sampling=spacing)
    dt_pred = distance_transform_edt(~pred_s, sampling=spacing)

    d_pred_to_gt = dt_gt[pred_s]
    d_gt_to_pred = dt_pred[gt_s]

    all_d = np.concatenate([d_pred_to_gt, d_gt_to_pred], axis=0)
    if all_d.size == 0:
        return 0.0
    return float(np.percentile(all_d, 95.0))


def hd95_per_class(
    pred: np.ndarray,
    gt: np.ndarray,
    num_classes: int,
    spacing,
    empty_value: float = 1000.0,
) -> np.ndarray:
    vals = []
    for c in range(num_classes):
        vals.append(hd95_binary(pred == c, gt == c, spacing=spacing, empty_value=empty_value))
    return np.asarray(vals, dtype=np.float32)


def summarize_hd95(hd95_vec: np.ndarray, class_names: List[str]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for i, name in enumerate(class_names):
        out[f"hd95_{name}"] = float(hd95_vec[i])

    if len(hd95_vec) > 1:
        out["hd95_mean_no_bg"] = float(np.mean(hd95_vec[1:]))
    else:
        out["hd95_mean_no_bg"] = float(np.mean(hd95_vec))
    out["hd95_mean_all"] = float(np.mean(hd95_vec))
    return out

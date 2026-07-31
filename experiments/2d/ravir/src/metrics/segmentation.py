from __future__ import annotations

from typing import Iterable

import numpy as np
import torch
from scipy.ndimage import binary_erosion, distance_transform_edt
from skimage.morphology import skeletonize


def dice_per_class(pred: torch.Tensor, target: torch.Tensor, num_classes: int, eps: float = 1e-6) -> torch.Tensor:
    out = []
    for cls_idx in range(num_classes):
        pred_c = (pred == cls_idx).float()
        target_c = (target == cls_idx).float()
        inter = (pred_c * target_c).sum()
        denom = pred_c.sum() + target_c.sum()
        out.append((2.0 * inter + eps) / (denom + eps))
    return torch.stack(out)


def iou_per_class(pred: torch.Tensor, target: torch.Tensor, num_classes: int, eps: float = 1e-6) -> torch.Tensor:
    out = []
    for cls_idx in range(num_classes):
        pred_c = (pred == cls_idx).float()
        target_c = (target == cls_idx).float()
        inter = (pred_c * target_c).sum()
        union = pred_c.sum() + target_c.sum() - inter
        out.append((inter + eps) / (union + eps))
    return torch.stack(out)


def cldice_binary(pred_bin: np.ndarray, target_bin: np.ndarray, eps: float = 1e-6) -> float:
    pred_bin = pred_bin.astype(bool)
    target_bin = target_bin.astype(bool)
    if not pred_bin.any() and not target_bin.any():
        return 1.0
    skel_pred = skeletonize(pred_bin)
    skel_true = skeletonize(target_bin)
    tprec = (np.logical_and(skel_pred, target_bin).sum() + eps) / (skel_pred.sum() + eps)
    tsens = (np.logical_and(skel_true, pred_bin).sum() + eps) / (skel_true.sum() + eps)
    return float((2.0 * tprec * tsens) / (tprec + tsens + eps))


def _surface(mask: np.ndarray) -> np.ndarray:
    mask = mask.astype(bool)
    if not mask.any():
        return mask
    eroded = binary_erosion(mask, structure=np.ones((3, 3), dtype=bool), border_value=0)
    return np.logical_xor(mask, eroded)


def hd95_binary(pred_bin: np.ndarray, target_bin: np.ndarray, empty_value: float = 1000.0) -> float:
    pred_bin = pred_bin.astype(bool)
    target_bin = target_bin.astype(bool)
    if not pred_bin.any() and not target_bin.any():
        return 0.0
    if not pred_bin.any() or not target_bin.any():
        return float(empty_value)
    pred_surf = _surface(pred_bin)
    target_surf = _surface(target_bin)
    if not pred_surf.any() and not target_surf.any():
        return 0.0
    if not pred_surf.any() or not target_surf.any():
        return float(empty_value)
    dist_to_target = distance_transform_edt(~target_surf)
    dist_to_pred = distance_transform_edt(~pred_surf)
    distances = np.concatenate([dist_to_target[pred_surf], dist_to_pred[target_surf]])
    return float(np.percentile(distances, 95)) if distances.size else 0.0


class SegmentationMeter:
    def __init__(
        self,
        num_classes: int,
        class_names: Iterable[str],
        compute_cldice: bool = False,
        compute_hd95: bool = False,
        hd95_empty_value: float = 1000.0,
    ) -> None:
        self.num_classes = int(num_classes)
        self.class_names = list(class_names)
        self.compute_cldice = bool(compute_cldice)
        self.compute_hd95 = bool(compute_hd95)
        self.hd95_empty_value = float(hd95_empty_value)
        self.rows: list[dict] = []

    def update(self, pred: torch.Tensor, target: torch.Tensor) -> None:
        pred = pred.detach().cpu()
        target = target.detach().cpu()
        for b_idx in range(int(pred.shape[0])):
            pred_i = pred[b_idx]
            target_i = target[b_idx]
            row = {
                'dice': dice_per_class(pred_i.unsqueeze(0), target_i.unsqueeze(0), self.num_classes).numpy(),
                'iou': iou_per_class(pred_i.unsqueeze(0), target_i.unsqueeze(0), self.num_classes).numpy(),
            }
            pred_np = pred_i.numpy()
            target_np = target_i.numpy()
            if self.compute_cldice:
                row['cldice'] = np.asarray(
                    [cldice_binary(pred_np == cls_idx, target_np == cls_idx) for cls_idx in range(self.num_classes)],
                    dtype=np.float64,
                )
            if self.compute_hd95:
                row['hd95'] = np.asarray(
                    [hd95_binary(pred_np == cls_idx, target_np == cls_idx, self.hd95_empty_value) for cls_idx in range(self.num_classes)],
                    dtype=np.float64,
                )
            self.rows.append(row)

    def _mean_vec(self, key: str) -> np.ndarray:
        if not self.rows or key not in self.rows[0]:
            return np.zeros((self.num_classes,), dtype=np.float64)
        return np.mean(np.stack([r[key] for r in self.rows], axis=0), axis=0)

    def _put_vec(self, out: dict, prefix: str, vec: np.ndarray) -> None:
        for idx, name in enumerate(self.class_names):
            out[f'{prefix}_{name}'] = float(vec[idx])
        if len(vec) > 1:
            out[f'{prefix}_mean_no_bg'] = float(np.mean(vec[1:]))
        else:
            out[f'{prefix}_mean_no_bg'] = float(np.mean(vec))
        out[f'{prefix}_mean_all'] = float(np.mean(vec))

    def summary(self) -> dict:
        out = {'num_cases': len(self.rows)}
        self._put_vec(out, 'dice', self._mean_vec('dice'))
        self._put_vec(out, 'iou', self._mean_vec('iou'))
        if self.compute_cldice:
            self._put_vec(out, 'cldice', self._mean_vec('cldice'))
        if self.compute_hd95:
            self._put_vec(out, 'hd95', self._mean_vec('hd95'))
        return out

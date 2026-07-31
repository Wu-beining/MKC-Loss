from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch

try:
    from skimage.morphology import skeletonize_3d as _skeletonize_3d
except ImportError:  # pragma: no cover
    from skimage.morphology import skeletonize as _skeletonize_3d


def dice_per_class(pred: torch.Tensor, target: torch.Tensor, num_classes: int, eps: float = 1e-6) -> torch.Tensor:
    dices = []
    for class_idx in range(num_classes):
        pred_c = (pred == class_idx).float()
        tgt_c = (target == class_idx).float()
        inter = (pred_c * tgt_c).sum()
        denom = pred_c.sum() + tgt_c.sum()
        dices.append((2.0 * inter + eps) / (denom + eps))
    return torch.stack(dices)


def iou_per_class(pred: torch.Tensor, target: torch.Tensor, num_classes: int, eps: float = 1e-6) -> torch.Tensor:
    ious = []
    for class_idx in range(num_classes):
        pred_c = (pred == class_idx).float()
        tgt_c = (target == class_idx).float()
        inter = (pred_c * tgt_c).sum()
        union = pred_c.sum() + tgt_c.sum() - inter
        ious.append((inter + eps) / (union + eps))
    return torch.stack(ious)


def _cldice_binary(pred_bin: np.ndarray, target_bin: np.ndarray, eps: float = 1e-6) -> float:
    pred_bin = pred_bin.astype(bool)
    target_bin = target_bin.astype(bool)
    if not pred_bin.any() and not target_bin.any():
        return 1.0

    skel_pred = _skeletonize_3d(pred_bin).astype(bool)
    skel_true = _skeletonize_3d(target_bin).astype(bool)

    tprec = (np.logical_and(skel_pred, target_bin).sum() + eps) / (skel_pred.sum() + eps)
    tsens = (np.logical_and(skel_true, pred_bin).sum() + eps) / (skel_true.sum() + eps)
    return float((2.0 * tprec * tsens) / (tprec + tsens + eps))


def cldice_per_class(
    pred: torch.Tensor,
    target: torch.Tensor,
    num_classes: int,
    ignore_background: bool = True,
) -> List[float]:
    class_indices = list(range(num_classes))
    if ignore_background and num_classes > 1:
        class_indices = class_indices[1:]

    pred_np = pred.detach().cpu().numpy()
    target_np = target.detach().cpu().numpy()

    scores: List[float] = []
    for class_idx in class_indices:
        class_scores = []
        for sample_idx in range(pred_np.shape[0]):
            class_scores.append(
                _cldice_binary(
                    pred_np[sample_idx] == class_idx,
                    target_np[sample_idx] == class_idx,
                )
            )
        scores.append(float(np.mean(class_scores)) if class_scores else 0.0)
    return scores


def summarize_dice(dice_vec: torch.Tensor, class_names: List[str]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for idx, name in enumerate(class_names):
        out[f"dice_{name}"] = float(dice_vec[idx].detach().cpu())

    if len(dice_vec) > 1:
        out["dice_mean_no_bg"] = float(dice_vec[1:].mean().detach().cpu())
    else:
        out["dice_mean_no_bg"] = float(dice_vec.mean().detach().cpu())
    out["dice_mean_all"] = float(dice_vec.mean().detach().cpu())
    return out


def summarize_iou(iou_vec: torch.Tensor, class_names: List[str]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for idx, name in enumerate(class_names):
        out[f"iou_{name}"] = float(iou_vec[idx].detach().cpu())

    if len(iou_vec) > 1:
        out["iou_mean_no_bg"] = float(iou_vec[1:].mean().detach().cpu())
    else:
        out["iou_mean_no_bg"] = float(iou_vec.mean().detach().cpu())
    out["iou_mean_all"] = float(iou_vec.mean().detach().cpu())
    return out


def summarize_cldice(cldice_scores: List[float], class_names: List[str], ignore_background: bool = True) -> Dict[str, float]:
    out: Dict[str, float] = {}
    names = list(class_names)[1:] if ignore_background and len(class_names) > 1 else list(class_names)
    for idx, name in enumerate(names):
        value = float(cldice_scores[idx]) if idx < len(cldice_scores) else 0.0
        out[f"cldice_{name}"] = value

    if cldice_scores:
        out["cldice_mean_no_bg"] = float(np.mean(cldice_scores))
    else:
        out["cldice_mean_no_bg"] = 0.0
    out["cldice_mean_all"] = out["cldice_mean_no_bg"]
    return out

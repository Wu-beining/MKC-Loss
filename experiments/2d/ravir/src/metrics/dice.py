from __future__ import annotations

from typing import Dict

import torch


def dice_per_class(pred: torch.Tensor, target: torch.Tensor, num_classes: int, eps: float = 1e-6) -> torch.Tensor:
    # pred/target: [N, H, W], int labels
    dices = []
    for c in range(num_classes):
        pred_c = (pred == c).float()
        tgt_c = (target == c).float()
        inter = (pred_c * tgt_c).sum()
        denom = pred_c.sum() + tgt_c.sum()
        dice = (2.0 * inter + eps) / (denom + eps)
        dices.append(dice)
    return torch.stack(dices)


def summarize_dice(dice_vec: torch.Tensor, class_names):
    out: Dict[str, float] = {}
    for idx, name in enumerate(class_names):
        out[f"dice_{name}"] = float(dice_vec[idx].detach().cpu())

    if len(dice_vec) > 1:
        out["dice_mean_no_bg"] = float(dice_vec[1:].mean().detach().cpu())
    else:
        out["dice_mean_no_bg"] = float(dice_vec.mean().detach().cpu())
    out["dice_mean_all"] = float(dice_vec.mean().detach().cpu())
    return out

from __future__ import annotations

from typing import Dict, List

import torch


def dice_per_class(pred: torch.Tensor, target: torch.Tensor, num_classes: int, eps: float = 1e-6) -> torch.Tensor:
    # pred/target: [N, D, H, W]
    dices = []
    for c in range(num_classes):
        p = (pred == c).float()
        t = (target == c).float()
        inter = (p * t).sum()
        den = p.sum() + t.sum()
        d = (2.0 * inter + eps) / (den + eps)
        dices.append(d)
    return torch.stack(dices)


def summarize_dice(dice_vec: torch.Tensor, class_names: List[str]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for i, name in enumerate(class_names):
        out[f"dice_{name}"] = float(dice_vec[i].detach().cpu())

    if len(dice_vec) > 1:
        out["dice_mean_no_bg"] = float(dice_vec[1:].mean().detach().cpu())
    else:
        out["dice_mean_no_bg"] = float(dice_vec.mean().detach().cpu())
    out["dice_mean_all"] = float(dice_vec.mean().detach().cpu())
    return out

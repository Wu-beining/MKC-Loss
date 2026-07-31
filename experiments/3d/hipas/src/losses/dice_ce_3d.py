from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiClassDiceLoss3D(nn.Module):
    def __init__(self, smooth: float = 1e-6) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # logits: [N, C, D, H, W], target: [N, D, H, W]
        probs = torch.softmax(logits, dim=1)
        num_classes = logits.shape[1]
        target_oh = F.one_hot(target, num_classes=num_classes).permute(0, 4, 1, 2, 3).float()

        dims = (0, 2, 3, 4)
        inter = (probs * target_oh).sum(dims)
        den = probs.sum(dims) + target_oh.sum(dims)
        dice = (2.0 * inter + self.smooth) / (den + self.smooth)
        return 1.0 - dice.mean()


class DiceCELoss3D(nn.Module):
    def __init__(self, w_dice: float = 1.0, w_ce: float = 1.0) -> None:
        super().__init__()
        self.w_dice = float(w_dice)
        self.w_ce = float(w_ce)
        self.dice = MultiClassDiceLoss3D()
        self.ce = nn.CrossEntropyLoss()

    def forward(self, logits: torch.Tensor, target: torch.Tensor):
        ld = self.dice(logits, target)
        lc = self.ce(logits, target)
        total = self.w_dice * ld + self.w_ce * lc
        stats: Dict[str, float] = {
            "loss_dice": float(ld.detach().cpu()),
            "loss_ce": float(lc.detach().cpu()),
            "loss_total": float(total.detach().cpu()),
        }
        return total, stats

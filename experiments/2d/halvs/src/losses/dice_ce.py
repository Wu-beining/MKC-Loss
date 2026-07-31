from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiClassDiceLoss(nn.Module):
    def __init__(self, smooth: float = 1e-6) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # logits: [N, C, H, W], target: [N, H, W]
        probs = torch.softmax(logits, dim=1)
        num_classes = logits.shape[1]
        target_oh = F.one_hot(target, num_classes=num_classes).permute(0, 3, 1, 2).float()

        dims = (0, 2, 3)
        intersection = (probs * target_oh).sum(dims)
        cardinality = probs.sum(dims) + target_oh.sum(dims)
        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice.mean()


class DiceCELoss(nn.Module):
    def __init__(self, w_dice: float = 1.0, w_ce: float = 1.0) -> None:
        super().__init__()
        self.w_dice = w_dice
        self.w_ce = w_ce
        self.dice_loss = MultiClassDiceLoss()
        self.ce_loss = nn.CrossEntropyLoss()

    def forward(self, logits: torch.Tensor, target: torch.Tensor):
        loss_dice = self.dice_loss(logits, target)
        loss_ce = self.ce_loss(logits, target)
        total = self.w_dice * loss_dice + self.w_ce * loss_ce

        stats: Dict[str, float] = {
            "loss_dice": float(loss_dice.detach().cpu()),
            "loss_ce": float(loss_ce.detach().cpu()),
            "loss_total": float(total.detach().cpu()),
        }
        return total, stats

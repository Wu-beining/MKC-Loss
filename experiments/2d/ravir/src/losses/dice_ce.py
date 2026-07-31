from __future__ import annotations

from typing import Dict, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiClassDiceLoss(nn.Module):
    def __init__(self, smooth: float = 1e-6, ignore_background: bool = False) -> None:
        super().__init__()
        self.smooth = smooth
        self.ignore_background = bool(ignore_background)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # logits: [N, C, H, W], target: [N, H, W]
        probs = torch.softmax(logits, dim=1)
        num_classes = logits.shape[1]
        target_oh = F.one_hot(target, num_classes=num_classes).permute(0, 3, 1, 2).float()

        if self.ignore_background and num_classes > 1:
            probs = probs[:, 1:, :, :]
            target_oh = target_oh[:, 1:, :, :]

        dims = (0, 2, 3)
        intersection = (probs * target_oh).sum(dims)
        cardinality = probs.sum(dims) + target_oh.sum(dims)
        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice.mean()


class DiceCELoss(nn.Module):
    def __init__(
        self,
        w_dice: float = 1.0,
        w_ce: float = 1.0,
        ignore_background: bool = False,
        ce_class_weights: Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        self.w_dice = float(w_dice)
        self.w_ce = float(w_ce)
        self.dice_loss = MultiClassDiceLoss(ignore_background=ignore_background)
        if ce_class_weights is None:
            self.register_buffer("ce_class_weights", None)
        else:
            self.register_buffer("ce_class_weights", torch.tensor(list(ce_class_weights), dtype=torch.float32))

    def forward(self, logits: torch.Tensor, target: torch.Tensor):
        loss_dice = self.dice_loss(logits, target)
        weight = None if self.ce_class_weights is None else self.ce_class_weights.to(logits.device)
        loss_ce = F.cross_entropy(logits, target, weight=weight)
        total = self.w_dice * loss_dice + self.w_ce * loss_ce

        stats: Dict[str, float] = {
            "loss_dice": float(loss_dice.detach().cpu()),
            "loss_ce": float(loss_ce.detach().cpu()),
            "loss_total": float(total.detach().cpu()),
        }
        return total, stats

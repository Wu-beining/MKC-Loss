from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _soft_erode(img: torch.Tensor) -> torch.Tensor:
    p1 = -F.max_pool2d(-img, (3, 1), (1, 1), (1, 0))
    p2 = -F.max_pool2d(-img, (1, 3), (1, 1), (0, 1))
    return torch.min(p1, p2)


def _soft_dilate(img: torch.Tensor) -> torch.Tensor:
    return F.max_pool2d(img, (3, 3), (1, 1), (1, 1))


def _soft_open(img: torch.Tensor) -> torch.Tensor:
    return _soft_dilate(_soft_erode(img))


def _soft_skel(img: torch.Tensor, iters: int) -> torch.Tensor:
    img1 = _soft_open(img)
    skel = F.relu(img - img1)
    for _ in range(iters):
        img = _soft_erode(img)
        img1 = _soft_open(img)
        delta = F.relu(img - img1)
        skel = skel + F.relu(delta - skel * delta)
    return skel


class CLDiceLoss(nn.Module):
    """Soft clDice for vessel-like structures. Expects probs/targets in [N, C, H, W]."""

    def __init__(self, iters: int = 10, smooth: float = 1e-6, ignore_background: bool = True) -> None:
        super().__init__()
        self.iters = iters
        self.smooth = smooth
        self.ignore_background = ignore_background

    def forward(self, probs: torch.Tensor, target_oh: torch.Tensor) -> torch.Tensor:
        if self.ignore_background and probs.shape[1] > 1:
            probs = probs[:, 1:, :, :]
            target_oh = target_oh[:, 1:, :, :]

        skel_pred = _soft_skel(probs, self.iters)
        skel_true = _soft_skel(target_oh, self.iters)

        tprec = (torch.sum(skel_pred * target_oh) + self.smooth) / (torch.sum(skel_pred) + self.smooth)
        tsens = (torch.sum(skel_true * probs) + self.smooth) / (torch.sum(skel_true) + self.smooth)
        cl_dice = (2.0 * tprec * tsens) / (tprec + tsens + self.smooth)
        return 1.0 - cl_dice

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _soft_erode_3d(x: torch.Tensor) -> torch.Tensor:
    p1 = -F.max_pool3d(-x, kernel_size=(3, 1, 1), stride=1, padding=(1, 0, 0))
    p2 = -F.max_pool3d(-x, kernel_size=(1, 3, 1), stride=1, padding=(0, 1, 0))
    p3 = -F.max_pool3d(-x, kernel_size=(1, 1, 3), stride=1, padding=(0, 0, 1))
    return torch.min(torch.min(p1, p2), p3)


def _soft_dilate_3d(x: torch.Tensor) -> torch.Tensor:
    return F.max_pool3d(x, kernel_size=3, stride=1, padding=1)


def _soft_open_3d(x: torch.Tensor) -> torch.Tensor:
    return _soft_dilate_3d(_soft_erode_3d(x))


def _soft_skel_3d(x: torch.Tensor, iters: int) -> torch.Tensor:
    x1 = _soft_open_3d(x)
    skel = F.relu(x - x1)
    for _ in range(iters):
        x = _soft_erode_3d(x)
        x1 = _soft_open_3d(x)
        delta = F.relu(x - x1)
        skel = skel + F.relu(delta - skel * delta)
    return skel


class SoftCLDice3D(nn.Module):
    def __init__(self, iters: int = 8, smooth: float = 1e-6, ignore_background: bool = True) -> None:
        super().__init__()
        self.iters = int(iters)
        self.smooth = float(smooth)
        self.ignore_background = bool(ignore_background)

    def forward(self, probs: torch.Tensor, target_oh: torch.Tensor) -> torch.Tensor:
        if self.ignore_background and probs.shape[1] > 1:
            probs = probs[:, 1:, :, :, :]
            target_oh = target_oh[:, 1:, :, :, :]

        sk_pred = _soft_skel_3d(probs, self.iters)
        sk_true = _soft_skel_3d(target_oh, self.iters)

        tprec = (torch.sum(sk_pred * target_oh) + self.smooth) / (torch.sum(sk_pred) + self.smooth)
        tsens = (torch.sum(sk_true * probs) + self.smooth) / (torch.sum(sk_true) + self.smooth)
        cl = (2.0 * tprec * tsens) / (tprec + tsens + self.smooth)
        return 1.0 - cl

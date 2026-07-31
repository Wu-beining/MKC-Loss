from __future__ import annotations

import torch
import torch.nn.functional as F

from src.losses.cldice_3d_stub import SoftCLDice3D
from src.losses.dice_ce_3d import DiceCELoss3D
from src.losses.mkc_3d_stub import MKCLoss3D


class CombinedDiceCECLDice3D(torch.nn.Module):
    def __init__(self, w_dice: float, w_ce: float, w_cldice: float, num_classes: int):
        super().__init__()
        self.base = DiceCELoss3D(w_dice=w_dice, w_ce=w_ce)
        self.cldice = SoftCLDice3D()
        self.w_cldice = float(w_cldice)
        self.num_classes = int(num_classes)

    def forward(self, logits: torch.Tensor, target: torch.Tensor):
        total, stats = self.base(logits, target)
        probs = torch.softmax(logits, dim=1)
        target_oh = F.one_hot(target, num_classes=self.num_classes).permute(0, 4, 1, 2, 3).float()
        lcl = self.cldice(probs, target_oh)
        total = total + self.w_cldice * lcl
        stats['loss_cldice'] = float(lcl.detach().cpu())
        stats['loss_total'] = float(total.detach().cpu())
        return total, stats


class CombinedMKCClDice3D(torch.nn.Module):
    def __init__(self, mkc: MKCLoss3D, w_cldice: float, num_classes: int):
        super().__init__()
        self.mkc = mkc
        self.cldice = SoftCLDice3D()
        self.w_cldice = float(w_cldice)
        self.num_classes = int(num_classes)

    def forward(self, logits: torch.Tensor, target: torch.Tensor, gt_cache=None):
        total, stats = self.mkc(logits, target, gt_cache=gt_cache)
        probs = torch.softmax(logits, dim=1)
        target_oh = F.one_hot(target, num_classes=self.num_classes).permute(0, 4, 1, 2, 3).float()
        lcl = self.cldice(probs, target_oh)
        total = total + self.w_cldice * lcl
        stats['loss_cldice'] = float(lcl.detach().cpu())
        stats['loss_total'] = float(total.detach().cpu())
        return total, stats


def _get(cfg_loss, key: str, default):
    try:
        return getattr(cfg_loss, key)
    except AttributeError:
        return default


def build_loss(cfg_loss, num_classes: int):
    name = str(cfg_loss.name).lower()

    if name == 'dice_ce':
        if bool(_get(cfg_loss, 'use_cldice', False)):
            return CombinedDiceCECLDice3D(
                w_dice=float(cfg_loss.w_dice),
                w_ce=float(cfg_loss.w_ce),
                w_cldice=float(_get(cfg_loss, 'w_cldice', 0.0)),
                num_classes=num_classes,
            )
        return DiceCELoss3D(w_dice=float(cfg_loss.w_dice), w_ce=float(cfg_loss.w_ce))

    if name == 'dice_ce_cldice':
        return CombinedDiceCECLDice3D(
            w_dice=float(cfg_loss.w_dice),
            w_ce=float(cfg_loss.w_ce),
            w_cldice=float(_get(cfg_loss, 'w_cldice', 0.0)),
            num_classes=num_classes,
        )

    if name == 'mkc':
        mkc = MKCLoss3D(
            num_classes=num_classes,
            w_dice=float(_get(cfg_loss, 'w_dice', 1.0)),
            alpha=float(_get(cfg_loss, 'alpha', 1.0)),
            beta=float(_get(cfg_loss, 'beta', 0.2)),
            gamma=float(_get(cfg_loss, 'gamma', 0.2)),
            kernel_type=str(_get(cfg_loss, 'mkc_kernel', 'cauchy')),
            sigma=float(_get(cfg_loss, 'mkc_sigma', 0.5)),
            lambda_cdpf=float(_get(cfg_loss, 'mkc_lambda', 1.0)),
            omega_mode=str(_get(cfg_loss, 'mkc_omega_mode', 'inverse')),
            omega_lambda=float(_get(cfg_loss, 'mkc_omega_lambda', 0.2)),
            ctm_smooth_sigma=float(_get(cfg_loss, 'mkc_ctm_smooth_sigma', 1.0)),
            ignore_background=bool(_get(cfg_loss, 'ignore_background', True)),
        )
        if bool(_get(cfg_loss, 'use_cldice', False)):
            return CombinedMKCClDice3D(
                mkc=mkc,
                w_cldice=float(_get(cfg_loss, 'w_cldice', 0.0)),
                num_classes=num_classes,
            )
        return mkc

    raise ValueError(f'Unsupported loss name: {cfg_loss.name}')

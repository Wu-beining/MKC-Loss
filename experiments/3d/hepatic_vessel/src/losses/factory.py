from __future__ import annotations

import random

import torch
import torch.nn.functional as F

from src.losses.cape_loss import CAPE2DLoss
from src.losses.cbdice_3d import SoftCbDiceLoss3D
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
        stats["loss_cldice"] = float(lcl.detach().cpu())
        stats["loss_total"] = float(total.detach().cpu())
        return total, stats


class CombinedDiceCECbDice3D(torch.nn.Module):
    def __init__(
        self,
        w_dice: float,
        w_ce: float,
        w_cbdice: float,
        cbdice_iterations: int = 10,
    ) -> None:
        super().__init__()
        self.base = DiceCELoss3D(w_dice=w_dice, w_ce=w_ce)
        self.cbdice = SoftCbDiceLoss3D(iterations=cbdice_iterations)
        self.w_cbdice = float(w_cbdice)

    def forward(self, logits: torch.Tensor, target: torch.Tensor):
        total, stats = self.base(logits, target)
        loss_cbdice = self.cbdice(logits, target)
        total = total + self.w_cbdice * loss_cbdice
        stats["loss_cbdice"] = float(loss_cbdice.detach().cpu())
        stats["loss_total"] = float(total.detach().cpu())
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
        stats["loss_cldice"] = float(lcl.detach().cpu())
        stats["loss_total"] = float(total.detach().cpu())
        return total, stats


class CombinedDiceCESliceCAPE3D(torch.nn.Module):
    """3D DiceCE with lightweight slice-wise CAPE path regularization.

    CAPE is a graph/path loss and full 3D path search is costly. This variant
    keeps the 3D model/protocol intact, but samples a few foreground axial
    slices from each 3D patch and applies the existing 2D CAPE loss there.
    """

    def __init__(
        self,
        w_dice: float,
        w_ce: float,
        w_cape: float,
        cape_window_size: int,
        cape_dilation_radius: int,
        cape_shifting_radius: int,
        cape_max_paths_per_window: int,
        cape_max_windows_per_image: int,
        cape_simplify_graph: bool,
        cape_warmup_steps: int,
        cape_every: int,
        cape_foreground_class: int,
        cape_max_slices_per_volume: int,
        cape_min_foreground_pixels: int,
    ):
        super().__init__()
        self.base = DiceCELoss3D(w_dice=w_dice, w_ce=w_ce)
        self.cape = CAPE2DLoss(
            window_size=cape_window_size,
            dilation_radius=cape_dilation_radius,
            shifting_radius=cape_shifting_radius,
            max_paths_per_window=cape_max_paths_per_window,
            max_windows_per_image=cape_max_windows_per_image,
            simplify_graph=cape_simplify_graph,
            min_skeleton_pixels=max(4, int(cape_min_foreground_pixels)),
        )
        self.w_cape = float(w_cape)
        self.cape_warmup_steps = int(cape_warmup_steps)
        self.cape_every = max(1, int(cape_every))
        self.cape_foreground_class = int(cape_foreground_class)
        self.cape_max_slices_per_volume = max(1, int(cape_max_slices_per_volume))
        self.cape_min_foreground_pixels = max(1, int(cape_min_foreground_pixels))
        self._step = 0

    def _should_compute_cape(self) -> bool:
        if self.w_cape <= 0:
            return False
        if not self.training or not torch.is_grad_enabled():
            return False
        if self._step < self.cape_warmup_steps:
            return False
        return (self._step - self.cape_warmup_steps) % self.cape_every == 0

    def _sample_foreground_slices(self, probs: torch.Tensor, target: torch.Tensor):
        # probs: [B, D, H, W], target: [B, D, H, W]
        prob_slices = []
        target_slices = []
        target_bin = target == self.cape_foreground_class

        for b_idx in range(target.shape[0]):
            per_slice_fg = target_bin[b_idx].flatten(1).sum(dim=1)
            valid = torch.nonzero(per_slice_fg >= self.cape_min_foreground_pixels, as_tuple=False).flatten()
            if valid.numel() == 0:
                continue

            valid_list = [int(v.item()) for v in valid]
            if len(valid_list) > self.cape_max_slices_per_volume:
                valid_list = random.sample(valid_list, self.cape_max_slices_per_volume)

            for z_idx in valid_list:
                prob_slices.append(probs[b_idx, z_idx])
                target_slices.append(target_bin[b_idx, z_idx].long())

        if not prob_slices:
            return None, None
        return torch.stack(prob_slices, dim=0), torch.stack(target_slices, dim=0)

    def forward(self, logits: torch.Tensor, target: torch.Tensor):
        total, stats = self.base(logits, target)

        cape_loss = logits.new_zeros(())
        cape_windows = 0
        cape_slices = 0
        if self._should_compute_cape():
            probs = torch.softmax(logits, dim=1)[:, self.cape_foreground_class].float()
            prob_slices, target_slices = self._sample_foreground_slices(probs, target)
            if prob_slices is not None and target_slices is not None:
                cape_slices = int(prob_slices.shape[0])
                cape_loss, cape_windows = self.cape(prob_slices, target_slices)
                total = total + self.w_cape * cape_loss

        if self.training and torch.is_grad_enabled():
            self._step += 1

        stats["loss_cape"] = float(cape_loss.detach().cpu())
        stats["cape_windows"] = float(cape_windows)
        stats["cape_slices"] = float(cape_slices)
        stats["cape_step"] = float(self._step)
        stats["loss_total"] = float(total.detach().cpu())
        return total, stats


def _get(cfg_loss, key: str, default):
    try:
        return getattr(cfg_loss, key)
    except AttributeError:
        return default


def build_loss(cfg_loss, num_classes: int):
    name = str(cfg_loss.name).lower()

    if name == "dice_ce":
        if bool(_get(cfg_loss, "use_cldice", False)):
            return CombinedDiceCECLDice3D(
                w_dice=float(cfg_loss.w_dice),
                w_ce=float(cfg_loss.w_ce),
                w_cldice=float(_get(cfg_loss, "w_cldice", 0.0)),
                num_classes=num_classes,
            )
        return DiceCELoss3D(w_dice=float(cfg_loss.w_dice), w_ce=float(cfg_loss.w_ce))

    if name in {"dice_ce_cldice", "cldice"}:
        return CombinedDiceCECLDice3D(
            w_dice=float(cfg_loss.w_dice),
            w_ce=float(cfg_loss.w_ce),
            w_cldice=float(_get(cfg_loss, "w_cldice", 0.0)),
            num_classes=num_classes,
        )

    if name in {"cbdice", "dice_ce_cbdice"}:
        return CombinedDiceCECbDice3D(
            w_dice=float(_get(cfg_loss, "w_dice", 1.0)),
            w_ce=float(_get(cfg_loss, "w_ce", 1.0)),
            w_cbdice=float(_get(cfg_loss, "w_cbdice", 1.0)),
            cbdice_iterations=int(_get(cfg_loss, "cbdice_iterations", 10)),
        )

    if name in {"cape", "dice_ce_cape", "slice_cape"}:
        return CombinedDiceCESliceCAPE3D(
            w_dice=float(_get(cfg_loss, "w_dice", 1.0)),
            w_ce=float(_get(cfg_loss, "w_ce", 1.0)),
            w_cape=float(_get(cfg_loss, "w_cape", 0.03)),
            cape_window_size=int(_get(cfg_loss, "cape_window_size", 96)),
            cape_dilation_radius=int(_get(cfg_loss, "cape_dilation_radius", 6)),
            cape_shifting_radius=int(_get(cfg_loss, "cape_shifting_radius", 3)),
            cape_max_paths_per_window=int(_get(cfg_loss, "cape_max_paths_per_window", 1)),
            cape_max_windows_per_image=int(_get(cfg_loss, "cape_max_windows_per_image", 1)),
            cape_simplify_graph=bool(_get(cfg_loss, "cape_simplify_graph", True)),
            cape_warmup_steps=int(_get(cfg_loss, "cape_warmup_steps", 300)),
            cape_every=int(_get(cfg_loss, "cape_every", 8)),
            cape_foreground_class=int(_get(cfg_loss, "cape_foreground_class", 1)),
            cape_max_slices_per_volume=int(_get(cfg_loss, "cape_max_slices_per_volume", 2)),
            cape_min_foreground_pixels=int(_get(cfg_loss, "cape_min_foreground_pixels", 24)),
        )

    if name == "mkc":
        mkc = MKCLoss3D(
            num_classes=num_classes,
            w_dice=float(_get(cfg_loss, "w_dice", 1.0)),
            alpha=float(_get(cfg_loss, "alpha", 1.0)),
            beta=float(_get(cfg_loss, "beta", 0.2)),
            gamma=float(_get(cfg_loss, "gamma", 0.2)),
            kernel_type=str(_get(cfg_loss, "mkc_kernel", "cauchy")),
            sigma=float(_get(cfg_loss, "mkc_sigma", 0.5)),
            lambda_cdpf=float(_get(cfg_loss, "mkc_lambda", 1.0)),
            omega_mode=str(_get(cfg_loss, "mkc_omega_mode", "inverse")),
            omega_lambda=float(_get(cfg_loss, "mkc_omega_lambda", 0.2)),
            ctm_smooth_sigma=float(_get(cfg_loss, "mkc_ctm_smooth_sigma", 1.0)),
            ignore_background=bool(_get(cfg_loss, "ignore_background", True)),
        )
        if bool(_get(cfg_loss, "use_cldice", False)):
            return CombinedMKCClDice3D(
                mkc=mkc,
                w_cldice=float(_get(cfg_loss, "w_cldice", 0.0)),
                num_classes=num_classes,
            )
        return mkc

    raise ValueError(f"Unsupported loss name: {cfg_loss.name}")

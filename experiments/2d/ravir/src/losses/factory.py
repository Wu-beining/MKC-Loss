from __future__ import annotations

import torch
import torch.nn.functional as F

from src.losses.cape_loss import CAPE2DLoss
from src.losses.cbdice_loss import SoftCbDiceLoss
from src.losses.cldice import CLDiceLoss
from src.losses.dice_ce import DiceCELoss
from src.losses.mkc_loss import MKCLoss


class CombinedDiceCEClDice(torch.nn.Module):
    def __init__(
        self,
        w_dice: float,
        w_ce: float,
        w_cldice: float,
        num_classes: int,
        dice_ignore_background: bool = False,
        ce_class_weights=None,
    ):
        super().__init__()
        self.base = DiceCELoss(
            w_dice=w_dice,
            w_ce=w_ce,
            ignore_background=dice_ignore_background,
            ce_class_weights=ce_class_weights,
        )
        self.cldice = CLDiceLoss()
        self.w_cldice = w_cldice
        self.num_classes = num_classes

    def forward(self, logits: torch.Tensor, target: torch.Tensor):
        total, stats = self.base(logits, target)

        probs = torch.softmax(logits, dim=1)
        target_oh = F.one_hot(target, num_classes=self.num_classes).permute(0, 3, 1, 2).float()
        loss_cldice = self.cldice(probs, target_oh)
        total = total + self.w_cldice * loss_cldice

        stats["loss_cldice"] = float(loss_cldice.detach().cpu())
        stats["loss_total"] = float(total.detach().cpu())
        return total, stats


class CombinedDiceCECbDice(torch.nn.Module):
    def __init__(
        self,
        w_dice: float,
        w_ce: float,
        w_cbdice: float,
        cbdice_iterations: int = 10,
        dice_ignore_background: bool = False,
        ce_class_weights=None,
    ):
        super().__init__()
        self.base = DiceCELoss(
            w_dice=w_dice,
            w_ce=w_ce,
            ignore_background=dice_ignore_background,
            ce_class_weights=ce_class_weights,
        )
        self.cbdice = SoftCbDiceLoss(iterations=cbdice_iterations)
        self.w_cbdice = float(w_cbdice)

    def forward(self, logits: torch.Tensor, target: torch.Tensor):
        total, stats = self.base(logits, target)
        loss_cbdice = self.cbdice(logits, target)
        total = total + self.w_cbdice * loss_cbdice
        stats["loss_cbdice"] = float(loss_cbdice.detach().cpu())
        stats["loss_total"] = float(total.detach().cpu())
        return total, stats


class CombinedMKCClDice(torch.nn.Module):
    def __init__(self, mkc_loss: MKCLoss, w_cldice: float, num_classes: int):
        super().__init__()
        self.mkc_loss = mkc_loss
        self.cldice = CLDiceLoss()
        self.w_cldice = float(w_cldice)
        self.num_classes = int(num_classes)

    def forward(self, logits: torch.Tensor, target: torch.Tensor):
        total, stats = self.mkc_loss(logits, target)

        probs = torch.softmax(logits, dim=1)
        target_oh = F.one_hot(target, num_classes=self.num_classes).permute(0, 3, 1, 2).float()
        loss_cldice = self.cldice(probs, target_oh)
        total = total + self.w_cldice * loss_cldice

        stats["loss_cldice"] = float(loss_cldice.detach().cpu())
        stats["loss_total"] = float(total.detach().cpu())
        return total, stats


class CombinedDiceCECAPE(torch.nn.Module):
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
        cape_foreground_classes,
        dice_ignore_background: bool = False,
        ce_class_weights=None,
    ):
        super().__init__()
        self.base = DiceCELoss(
            w_dice=w_dice,
            w_ce=w_ce,
            ignore_background=dice_ignore_background,
            ce_class_weights=ce_class_weights,
        )
        self.cape = CAPE2DLoss(
            window_size=cape_window_size,
            dilation_radius=cape_dilation_radius,
            shifting_radius=cape_shifting_radius,
            max_paths_per_window=cape_max_paths_per_window,
            max_windows_per_image=cape_max_windows_per_image,
            simplify_graph=cape_simplify_graph,
        )
        self.w_cape = float(w_cape)
        self.cape_warmup_steps = int(cape_warmup_steps)
        self.cape_every = max(1, int(cape_every))
        if isinstance(cape_foreground_classes, int):
            cape_foreground_classes = [cape_foreground_classes]
        self.cape_foreground_classes = [int(c) for c in cape_foreground_classes]
        self._step = 0

    def _should_compute_cape(self) -> bool:
        if self.w_cape <= 0:
            return False
        if not self.training or not torch.is_grad_enabled():
            return False
        if self._step < self.cape_warmup_steps:
            return False
        return (self._step - self.cape_warmup_steps) % self.cape_every == 0

    def forward(self, logits: torch.Tensor, target: torch.Tensor):
        total, stats = self.base(logits, target)

        cape_loss = logits.new_zeros(())
        cape_windows = 0
        if self._should_compute_cape():
            probs = torch.softmax(logits, dim=1)
            cls = torch.as_tensor(self.cape_foreground_classes, device=logits.device, dtype=torch.long)
            foreground_prob = probs.index_select(dim=1, index=cls).sum(dim=1).clamp(max=1.0).float()
            binary_target = torch.isin(target, cls).long()
            cape_loss, cape_windows = self.cape(foreground_prob, binary_target)
            total = total + self.w_cape * cape_loss

        if self.training and torch.is_grad_enabled():
            self._step += 1

        stats["loss_cape"] = float(cape_loss.detach().cpu())
        stats["cape_windows"] = float(cape_windows)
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

    if name == "dice_ce" and not bool(cfg_loss.use_cldice):
        return DiceCELoss(
            w_dice=float(cfg_loss.w_dice),
            w_ce=float(cfg_loss.w_ce),
            ignore_background=bool(_get(cfg_loss, "dice_ignore_background", False)),
            ce_class_weights=_get(cfg_loss, "ce_class_weights", None),
        )

    if name in {"dice_ce", "dice_ce_cldice"} and bool(cfg_loss.use_cldice):
        return CombinedDiceCEClDice(
            w_dice=float(cfg_loss.w_dice),
            w_ce=float(cfg_loss.w_ce),
            w_cldice=float(cfg_loss.w_cldice),
            num_classes=num_classes,
            dice_ignore_background=bool(_get(cfg_loss, "dice_ignore_background", False)),
            ce_class_weights=_get(cfg_loss, "ce_class_weights", None),
        )

    if name in {"cbdice", "dice_ce_cbdice"}:
        return CombinedDiceCECbDice(
            w_dice=float(_get(cfg_loss, "w_dice", 1.0)),
            w_ce=float(_get(cfg_loss, "w_ce", 1.0)),
            w_cbdice=float(_get(cfg_loss, "w_cbdice", 1.0)),
            cbdice_iterations=int(_get(cfg_loss, "cbdice_iterations", 10)),
            dice_ignore_background=bool(_get(cfg_loss, "dice_ignore_background", False)),
            ce_class_weights=_get(cfg_loss, "ce_class_weights", None),
        )

    if name in {"cape", "dice_ce_cape"}:
        return CombinedDiceCECAPE(
            w_dice=float(_get(cfg_loss, "w_dice", 1.0)),
            w_ce=float(_get(cfg_loss, "w_ce", 1.0)),
            w_cape=float(_get(cfg_loss, "w_cape", 0.05)),
            cape_window_size=int(_get(cfg_loss, "cape_window_size", 128)),
            cape_dilation_radius=int(_get(cfg_loss, "cape_dilation_radius", 6)),
            cape_shifting_radius=int(_get(cfg_loss, "cape_shifting_radius", 3)),
            cape_max_paths_per_window=int(_get(cfg_loss, "cape_max_paths_per_window", 1)),
            cape_max_windows_per_image=int(_get(cfg_loss, "cape_max_windows_per_image", 1)),
            cape_simplify_graph=bool(_get(cfg_loss, "cape_simplify_graph", True)),
            cape_warmup_steps=int(_get(cfg_loss, "cape_warmup_steps", 300)),
            cape_every=int(_get(cfg_loss, "cape_every", 4)),
            cape_foreground_classes=_get(
                cfg_loss,
                "cape_foreground_classes",
                [_get(cfg_loss, "cape_foreground_class", 1)],
            ),
            dice_ignore_background=bool(_get(cfg_loss, "dice_ignore_background", False)),
            ce_class_weights=_get(cfg_loss, "ce_class_weights", None),
        )

    if name in {"mkc", "mkc_loss"}:
        mkc = MKCLoss(
            num_classes=num_classes,
            w_dice=float(_get(cfg_loss, "w_dice", 1.0)),
            alpha=float(_get(cfg_loss, "alpha", _get(cfg_loss, "w_ce", 1.0))),
            beta=float(_get(cfg_loss, "beta", 0.2)),
            gamma=float(_get(cfg_loss, "gamma", 0.2)),
            kernel_type=str(_get(cfg_loss, "mkc_kernel", "cauchy")),
            sigma=float(_get(cfg_loss, "mkc_sigma", 0.5)),
            lambda_cdpf=float(_get(cfg_loss, "mkc_lambda", 1.0)),
            omega_mode=str(_get(cfg_loss, "mkc_omega_mode", "inverse")),
            omega_lambda=float(_get(cfg_loss, "mkc_omega_lambda", 0.2)),
            ctm_smooth_sigma=float(_get(cfg_loss, "mkc_ctm_smooth_sigma", 1.0)),
            ignore_background=bool(_get(cfg_loss, "ignore_background", True)),
            dice_ignore_background=bool(_get(cfg_loss, "dice_ignore_background", False)),
            ce_class_weights=_get(cfg_loss, "ce_class_weights", None),
        )

        if bool(_get(cfg_loss, "use_cldice", False)):
            return CombinedMKCClDice(
                mkc_loss=mkc,
                w_cldice=float(_get(cfg_loss, "w_cldice", 0.0)),
                num_classes=num_classes,
            )
        return mkc

    raise ValueError(
        f"Unsupported loss config: name={cfg_loss.name}, use_cldice={_get(cfg_loss, 'use_cldice', False)}"
    )

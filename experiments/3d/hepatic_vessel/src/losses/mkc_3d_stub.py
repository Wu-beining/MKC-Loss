from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.losses.dice_ce_3d import MultiClassDiceLoss3D
from src.utils.mkc_cache_3d import build_single_class_skeleton_ctm


def _sobel_grad_3d(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    kz = torch.tensor(
        [[[-1.0], [-2.0], [-1.0]], [[0.0], [0.0], [0.0]], [[1.0], [2.0], [1.0]]],
        dtype=x.dtype,
        device=x.device,
    ).reshape(1, 1, 3, 3, 1)
    ky = torch.tensor(
        [[[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]],
        dtype=x.dtype,
        device=x.device,
    ).reshape(1, 1, 1, 3, 3)
    kx = torch.tensor(
        [[[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]],
        dtype=x.dtype,
        device=x.device,
    ).reshape(1, 1, 1, 3, 3)

    gz = F.conv3d(x, kz, padding=(1, 1, 0))
    gy = F.conv3d(x, ky, padding=(0, 1, 1))
    gx = F.conv3d(x, kx, padding=(0, 1, 1))
    return gz, gy, gx


class MKCLoss3D(nn.Module):
    def __init__(
        self,
        num_classes: int,
        w_dice: float = 1.0,
        alpha: float = 1.0,
        beta: float = 0.2,
        gamma: float = 0.2,
        kernel_type: str = "cauchy",
        sigma: float = 0.5,
        lambda_cdpf: float = 1.0,
        omega_mode: str = "inverse",
        omega_lambda: float = 0.2,
        ctm_smooth_sigma: float = 1.0,
        ignore_background: bool = True,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.w_dice = float(w_dice)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.kernel_type = str(kernel_type).lower()
        self.sigma = float(sigma)
        self.lambda_cdpf = float(lambda_cdpf)
        self.omega_mode = str(omega_mode).lower()
        self.omega_lambda = float(omega_lambda)
        self.ctm_smooth_sigma = float(ctm_smooth_sigma)
        self.ignore_background = bool(ignore_background)
        self.eps = float(eps)

        self.dice = MultiClassDiceLoss3D()
        self.ce = nn.CrossEntropyLoss()

    def _potential_kernel(self, p_map: torch.Tensor) -> torch.Tensor:
        dist_like = torch.clamp(1.0 - p_map, min=0.0, max=1.0)
        if self.kernel_type == "gaussian":
            denom = 2.0 * (self.sigma ** 2) + self.eps
            return torch.exp(-(dist_like ** 2) / denom)
        if self.kernel_type == "yukawa":
            return torch.exp(-self.lambda_cdpf * dist_like) / (dist_like + self.eps)
        return 1.0 / (1.0 + (self.lambda_cdpf * dist_like) ** 2)

    def _omega(self, ctm_t: torch.Tensor) -> torch.Tensor:
        if self.omega_mode == "exp":
            return torch.exp(-self.omega_lambda * ctm_t)
        return 1.0 / (1.0 + self.omega_lambda * ctm_t)

    def _build_skeleton_and_ctm(self, target_bin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        n = target_bin.shape[0]
        skel_list = []
        ctm_list = []
        target_np = target_bin.detach().cpu().numpy().astype('uint8')

        for i in range(n):
            skel_np, ctm_np = build_single_class_skeleton_ctm(
                target_np[i] > 0,
                ctm_smooth_sigma=self.ctm_smooth_sigma,
            )
            skel_list.append(torch.from_numpy(skel_np))
            ctm_list.append(torch.from_numpy(ctm_np))

        skel_t = torch.stack(skel_list, dim=0).to(target_bin.device).float()
        ctm_t = torch.stack(ctm_list, dim=0).to(target_bin.device).float()
        return skel_t, ctm_t

    def _sacmc(self, p_cdpf: torch.Tensor, skel_t: torch.Tensor, ctm_t: torch.Tensor) -> torch.Tensor:
        omega_t = self._omega(ctm_t)
        mask = (skel_t > 0.5).float()
        num = (p_cdpf * omega_t * mask).sum(dim=(1, 2, 3))
        den = (omega_t * mask).sum(dim=(1, 2, 3)).clamp_min(self.eps)
        valid = (mask.sum(dim=(1, 2, 3)) > 0).float()
        per = (1.0 - num / den) * valid
        return per.sum() / valid.sum().clamp_min(1.0)

    def _otgc(self, p_cdpf: torch.Tensor, skel_t: torch.Tensor, ctm_t: torch.Tensor) -> torch.Tensor:
        p = p_cdpf.unsqueeze(1)
        gz_p, gy_p, gx_p = _sobel_grad_3d(p)
        gz_p, gy_p, gx_p = gz_p.squeeze(1), gy_p.squeeze(1), gx_p.squeeze(1)

        ctm = ctm_t.unsqueeze(1)
        gz_c, gy_c, gx_c = _sobel_grad_3d(ctm)
        gz_c, gy_c, gx_c = gz_c.squeeze(1), gy_c.squeeze(1), gx_c.squeeze(1)

        n_norm = torch.sqrt(gz_c * gz_c + gy_c * gy_c + gx_c * gx_c + self.eps)
        nz, ny, nx = gz_c / n_norm, gy_c / n_norm, gx_c / n_norm

        grad_sq = gz_p * gz_p + gy_p * gy_p + gx_p * gx_p
        dot_n = gz_p * nz + gy_p * ny + gx_p * nx
        tangential_sq = torch.clamp(grad_sq - dot_n * dot_n, min=0.0)

        mask = (skel_t > 0.5).float()
        num = (tangential_sq * mask).sum(dim=(1, 2, 3))
        den = mask.sum(dim=(1, 2, 3)).clamp_min(1.0)
        valid = (mask.sum(dim=(1, 2, 3)) > 0).float()
        per = (num / den) * valid
        return per.sum() / valid.sum().clamp_min(1.0)

    def _mkc_terms(self, probs: torch.Tensor, target: torch.Tensor, gt_cache: Dict[str, torch.Tensor] | None = None) -> Tuple[torch.Tensor, torch.Tensor]:
        classes: List[int] = list(range(self.num_classes))
        if self.ignore_background and self.num_classes > 1:
            classes = classes[1:]

        if not classes:
            zero = probs.new_tensor(0.0)
            return zero, zero

        cached_skeleton = None if gt_cache is None else gt_cache.get('skeleton')
        cached_ctm = None if gt_cache is None else gt_cache.get('ctm')
        use_cache = (
            cached_skeleton is not None
            and cached_ctm is not None
            and cached_skeleton.ndim == 5
            and cached_ctm.ndim == 5
            and cached_skeleton.shape[1] == len(classes)
            and cached_ctm.shape[1] == len(classes)
        )

        sacmc_terms = []
        otgc_terms = []
        for cache_idx, cls_idx in enumerate(classes):
            target_bin = (target == cls_idx).float()
            p_cls = probs[:, cls_idx, :, :, :]
            p_cdpf = self._potential_kernel(p_cls)

            if use_cache:
                skel_t = cached_skeleton[:, cache_idx].float()
                ctm_t = cached_ctm[:, cache_idx].float()
            else:
                skel_t, ctm_t = self._build_skeleton_and_ctm(target_bin)

            sacmc_terms.append(self._sacmc(p_cdpf, skel_t, ctm_t))
            otgc_terms.append(self._otgc(p_cdpf, skel_t, ctm_t))

        loss_sacmc = torch.stack(sacmc_terms).mean()
        loss_otgc = torch.stack(otgc_terms).mean()
        return loss_sacmc, loss_otgc

    def forward(self, logits: torch.Tensor, target: torch.Tensor, gt_cache: Dict[str, torch.Tensor] | None = None):
        probs = torch.softmax(logits, dim=1)
        loss_dice = self.dice(logits, target)
        loss_ce = self.ce(logits, target)
        loss_sacmc, loss_otgc = self._mkc_terms(probs=probs, target=target, gt_cache=gt_cache)

        total = (
            self.w_dice * loss_dice
            + self.alpha * loss_ce
            + self.gamma * loss_sacmc
            + self.beta * loss_otgc
        )

        stats: Dict[str, float] = {
            'loss_dice': float(loss_dice.detach().cpu()),
            'loss_ce': float(loss_ce.detach().cpu()),
            'loss_sacmc': float(loss_sacmc.detach().cpu()),
            'loss_otgc': float(loss_otgc.detach().cpu()),
            'loss_total': float(total.detach().cpu()),
        }
        return total, stats

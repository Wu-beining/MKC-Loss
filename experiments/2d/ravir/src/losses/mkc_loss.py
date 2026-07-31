from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.losses.dice_ce import MultiClassDiceLoss

try:
    from scipy.ndimage import binary_erosion, distance_transform_edt, gaussian_filter
    from skimage.morphology import skeletonize
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "MKC loss requires scipy and scikit-image. "
        "Please install requirements.txt first."
    ) from exc


def _sobel_grad(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    # x: [N, 1, H, W]
    kx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        dtype=x.dtype,
        device=x.device,
    ).view(1, 1, 3, 3)
    ky = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        dtype=x.dtype,
        device=x.device,
    ).view(1, 1, 3, 3)
    gx = F.conv2d(x, kx, padding=1)
    gy = F.conv2d(x, ky, padding=1)
    return gx, gy


class MKCLoss(nn.Module):
    """
    Morpho Kinematic Constraint (MKC) loss:
      L_MKC = w_dice * L_Dice + alpha * L_CE + gamma * L_SACMC + beta * L_OTGC
    """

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
        dice_ignore_background: bool = False,
        ce_class_weights: Sequence[float] | None = None,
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

        self.dice_loss = MultiClassDiceLoss(ignore_background=dice_ignore_background)
        if ce_class_weights is None:
            self.register_buffer("ce_class_weights", None)
        else:
            self.register_buffer("ce_class_weights", torch.tensor(list(ce_class_weights), dtype=torch.float32))

    def _potential_kernel(self, p_map: torch.Tensor) -> torch.Tensor:
        # p_map in [0,1], high p => high potential.
        dist_like = torch.clamp(1.0 - p_map, min=0.0, max=1.0)
        if self.kernel_type == "gaussian":
            denom = 2.0 * (self.sigma ** 2) + self.eps
            return torch.exp(-(dist_like ** 2) / denom)
        if self.kernel_type == "yukawa":
            return torch.exp(-self.lambda_cdpf * dist_like) / (dist_like + self.eps)
        # default: cauchy
        return 1.0 / (1.0 + (self.lambda_cdpf * dist_like) ** 2)

    def _omega(self, ctm_t: torch.Tensor) -> torch.Tensor:
        if self.omega_mode == "exp":
            return torch.exp(-self.omega_lambda * ctm_t)
        # default: inverse decay
        return 1.0 / (1.0 + self.omega_lambda * ctm_t)

    def _build_skeleton_and_ctm(self, target_bin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # target_bin: [N, H, W], tensor on device
        n, h, w = target_bin.shape
        skel_np = np.zeros((n, h, w), dtype=np.float32)
        ctm_np = np.zeros((n, h, w), dtype=np.float32)

        target_cpu = target_bin.detach().cpu().numpy().astype(np.uint8)
        for i in range(n):
            m = target_cpu[i] > 0
            if not np.any(m):
                continue
            sk = skeletonize(m).astype(np.float32)
            d_in = distance_transform_edt(m).astype(np.float32)
            ctm = 2.0 * d_in
            if self.ctm_smooth_sigma > 0:
                ctm = gaussian_filter(ctm, sigma=self.ctm_smooth_sigma)
            ctm = ctm * m.astype(np.float32)

            skel_np[i] = sk
            ctm_np[i] = ctm

        skel_t = torch.from_numpy(skel_np).to(target_bin.device)
        ctm_t = torch.from_numpy(ctm_np).to(target_bin.device)
        return skel_t, ctm_t

    def _sacmc(self, p_cdpf: torch.Tensor, skel_t: torch.Tensor, ctm_t: torch.Tensor) -> torch.Tensor:
        # inputs: [N, H, W]
        omega_t = self._omega(ctm_t)
        mask = skel_t > 0.5
        weighted = p_cdpf * omega_t

        num = (weighted * mask.float()).sum(dim=(1, 2))
        den = (omega_t * mask.float()).sum(dim=(1, 2)).clamp_min(self.eps)
        per_sample = 1.0 - num / den
        return per_sample.mean()

    def _otgc(self, p_cdpf: torch.Tensor, skel_t: torch.Tensor, ctm_t: torch.Tensor) -> torch.Tensor:
        # p_cdpf: [N, H, W], skel/ctm: [N, H, W]
        p = p_cdpf.unsqueeze(1)
        gx_p, gy_p = _sobel_grad(p)
        gx_p = gx_p.squeeze(1)
        gy_p = gy_p.squeeze(1)

        # Normal from CTM, tangent is perpendicular to normal in 2D.
        ctm = ctm_t.unsqueeze(1)
        gx_c, gy_c = _sobel_grad(ctm)
        gx_c = gx_c.squeeze(1)
        gy_c = gy_c.squeeze(1)

        norm = torch.sqrt(gx_c * gx_c + gy_c * gy_c + self.eps)
        nx = gx_c / norm
        ny = gy_c / norm

        tx = -ny
        ty = nx

        dot = gx_p * tx + gy_p * ty
        val = dot.abs().pow(2)
        mask = (skel_t > 0.5).float()

        num = (val * mask).sum(dim=(1, 2))
        den = mask.sum(dim=(1, 2)).clamp_min(1.0)
        per_sample = num / den
        return per_sample.mean()

    def _mkc_terms(self, probs: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        class_indices = list(range(self.num_classes))
        if self.ignore_background and self.num_classes > 1:
            class_indices = class_indices[1:]

        if not class_indices:
            zero = probs.new_tensor(0.0)
            return zero, zero

        sacmc_terms = []
        otgc_terms = []

        for cls_idx in class_indices:
            target_bin = (target == cls_idx).float()
            p_cls = probs[:, cls_idx, :, :]
            p_cdpf = self._potential_kernel(p_cls)

            skel_t, ctm_t = self._build_skeleton_and_ctm(target_bin)

            sacmc_terms.append(self._sacmc(p_cdpf, skel_t, ctm_t))
            otgc_terms.append(self._otgc(p_cdpf, skel_t, ctm_t))

        loss_sacmc = torch.stack(sacmc_terms).mean()
        loss_otgc = torch.stack(otgc_terms).mean()
        return loss_sacmc, loss_otgc

    def forward(self, logits: torch.Tensor, target: torch.Tensor):
        probs = torch.softmax(logits, dim=1)

        loss_dice = self.dice_loss(logits, target)
        weight = None if self.ce_class_weights is None else self.ce_class_weights.to(logits.device)
        loss_ce = F.cross_entropy(logits, target, weight=weight)
        loss_sacmc, loss_otgc = self._mkc_terms(probs=probs, target=target)

        total = (
            self.w_dice * loss_dice
            + self.alpha * loss_ce
            + self.gamma * loss_sacmc
            + self.beta * loss_otgc
        )

        stats: Dict[str, float] = {
            "loss_dice": float(loss_dice.detach().cpu()),
            "loss_ce": float(loss_ce.detach().cpu()),
            "loss_sacmc": float(loss_sacmc.detach().cpu()),
            "loss_otgc": float(loss_otgc.detach().cpu()),
            "loss_total": float(total.detach().cpu()),
        }
        return total, stats

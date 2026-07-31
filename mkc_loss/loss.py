from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from scipy.ndimage import distance_transform_edt, gaussian_filter
    from skimage.morphology import skeletonize

    try:
        from skimage.morphology import skeletonize_3d as _skeletonize_3d
    except ImportError:  # pragma: no cover
        _skeletonize_3d = skeletonize
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "mkc_loss requires scipy and scikit-image: "
        "pip install scipy scikit-image"
    ) from exc


def _prepare_target(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if logits.ndim not in (4, 5):
        raise ValueError(
            f"Expected logits with shape [N,C,H,W] or [N,C,D,H,W], got {tuple(logits.shape)}"
        )
    if target.ndim == logits.ndim and target.shape[1] == 1:
        target = target[:, 0]
    expected = (logits.shape[0],) + tuple(logits.shape[2:])
    if tuple(target.shape) != expected:
        raise ValueError(f"Expected target shape {expected}, got {tuple(target.shape)}")
    return target.long()


def _spatial_sum_dims(x: torch.Tensor) -> Tuple[int, ...]:
    return tuple(range(1, x.ndim))


def _sobel_grad_2d(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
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
    return F.conv2d(x, kx, padding=1), F.conv2d(x, ky, padding=1)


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


class MultiClassDiceLoss(nn.Module):
    def __init__(
        self,
        smooth: float = 1e-6,
        ignore_background: bool = False,
        ignore_index: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.smooth = float(smooth)
        self.ignore_background = bool(ignore_background)
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        target = _prepare_target(logits, target)
        num_classes = logits.shape[1]
        probs = torch.softmax(logits, dim=1)

        valid = torch.ones_like(target, dtype=torch.bool)
        target_for_one_hot = target
        if self.ignore_index is not None:
            valid = target != int(self.ignore_index)
            target_for_one_hot = target.masked_fill(~valid, 0)

        target_oh = F.one_hot(target_for_one_hot, num_classes=num_classes)
        target_oh = target_oh.movedim(-1, 1).float()

        valid_f = valid.unsqueeze(1).to(dtype=probs.dtype)
        probs = probs * valid_f
        target_oh = target_oh * valid_f

        if self.ignore_background and num_classes > 1:
            probs = probs[:, 1:]
            target_oh = target_oh[:, 1:]

        dims = (0,) + tuple(range(2, logits.ndim))
        intersection = (probs * target_oh).sum(dims)
        cardinality = probs.sum(dims) + target_oh.sum(dims)
        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice.mean()


class MKCLoss(nn.Module):
    """
    Standalone Morpho-Kinematic Constraint loss.

    Total loss:
        L = w_dice * L_Dice + alpha * L_CE + gamma * L_SACMC + beta * L_OTGC

    Shapes:
        2D logits: [N, C, H, W], target: [N, H, W] or [N, 1, H, W]
        3D logits: [N, C, D, H, W], target: [N, D, H, W] or [N, 1, D, H, W]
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
        ce_class_weights: Optional[Sequence[float]] = None,
        ignore_index: Optional[int] = None,
        skip_empty_skeleton: bool = True,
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
        self.ignore_index = ignore_index
        self.skip_empty_skeleton = bool(skip_empty_skeleton)
        self.eps = float(eps)

        self.dice_loss = MultiClassDiceLoss(
            smooth=eps,
            ignore_background=dice_ignore_background,
            ignore_index=ignore_index,
        )
        if ce_class_weights is None:
            self.register_buffer("ce_class_weights", None)
        else:
            weights = torch.tensor(list(ce_class_weights), dtype=torch.float32)
            self.register_buffer("ce_class_weights", weights)

    def _potential_kernel(self, p_map: torch.Tensor) -> torch.Tensor:
        dist_like = torch.clamp(1.0 - p_map, min=0.0, max=1.0)
        if self.kernel_type == "gaussian":
            denom = 2.0 * (self.sigma**2) + self.eps
            return torch.exp(-(dist_like**2) / denom)
        if self.kernel_type == "yukawa":
            return torch.exp(-self.lambda_cdpf * dist_like) / (dist_like + self.eps)
        if self.kernel_type != "cauchy":
            raise ValueError(f"Unsupported MKC kernel_type: {self.kernel_type}")
        return 1.0 / (1.0 + (self.lambda_cdpf * dist_like) ** 2)

    def _omega(self, ctm_t: torch.Tensor) -> torch.Tensor:
        if self.omega_mode == "exp":
            return torch.exp(-self.omega_lambda * ctm_t)
        if self.omega_mode != "inverse":
            raise ValueError(f"Unsupported omega_mode: {self.omega_mode}")
        return 1.0 / (1.0 + self.omega_lambda * ctm_t)

    def _build_skeleton_and_ctm_2d(self, target_bin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        n, h, w = target_bin.shape
        skel_np = np.zeros((n, h, w), dtype=np.float32)
        ctm_np = np.zeros((n, h, w), dtype=np.float32)

        target_cpu = target_bin.detach().cpu().numpy().astype(np.uint8)
        for i in range(n):
            mask = target_cpu[i] > 0
            if not np.any(mask):
                continue
            skel = skeletonize(mask).astype(np.float32)
            ctm = 2.0 * distance_transform_edt(mask).astype(np.float32)
            if self.ctm_smooth_sigma > 0:
                ctm = gaussian_filter(ctm, sigma=self.ctm_smooth_sigma)
            skel_np[i] = skel
            ctm_np[i] = ctm * mask.astype(np.float32)

        skel_t = torch.from_numpy(skel_np).to(target_bin.device).float()
        ctm_t = torch.from_numpy(ctm_np).to(target_bin.device).float()
        return skel_t, ctm_t

    def _build_skeleton_and_ctm_3d(self, target_bin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        n = target_bin.shape[0]
        skel_list = []
        ctm_list = []
        target_cpu = target_bin.detach().cpu().numpy().astype(np.uint8)

        for i in range(n):
            mask = target_cpu[i] > 0
            if not np.any(mask):
                skel_np = np.zeros(mask.shape, dtype=np.float32)
                ctm_np = np.zeros(mask.shape, dtype=np.float32)
            else:
                skel_np = _skeletonize_3d(mask).astype(np.float32)
                ctm_np = mask.astype(np.float32)
                if self.ctm_smooth_sigma > 0:
                    ctm_np = gaussian_filter(ctm_np, sigma=self.ctm_smooth_sigma)
                ctm_np = ctm_np * mask.astype(np.float32)
            skel_list.append(torch.from_numpy(skel_np))
            ctm_list.append(torch.from_numpy(ctm_np))

        skel_t = torch.stack(skel_list, dim=0).to(target_bin.device).float()
        ctm_t = torch.stack(ctm_list, dim=0).to(target_bin.device).float()
        return skel_t, ctm_t

    def _build_skeleton_and_ctm(self, target_bin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if target_bin.ndim == 3:
            return self._build_skeleton_and_ctm_2d(target_bin)
        if target_bin.ndim == 4:
            return self._build_skeleton_and_ctm_3d(target_bin)
        raise ValueError(f"Unsupported target_bin shape: {tuple(target_bin.shape)}")

    def _sacmc(self, p_cdpf: torch.Tensor, skel_t: torch.Tensor, ctm_t: torch.Tensor) -> torch.Tensor:
        omega_t = self._omega(ctm_t)
        mask = (skel_t > 0.5).float()
        dims = _spatial_sum_dims(p_cdpf)
        num = (p_cdpf * omega_t * mask).sum(dim=dims)
        den = (omega_t * mask).sum(dim=dims).clamp_min(self.eps)
        per_sample = 1.0 - num / den

        if not self.skip_empty_skeleton:
            return per_sample.mean()

        valid = (mask.sum(dim=dims) > 0).float()
        return (per_sample * valid).sum() / valid.sum().clamp_min(1.0)

    def _otgc_2d(self, p_cdpf: torch.Tensor, skel_t: torch.Tensor, ctm_t: torch.Tensor) -> torch.Tensor:
        gx_p, gy_p = _sobel_grad_2d(p_cdpf.unsqueeze(1))
        gx_c, gy_c = _sobel_grad_2d(ctm_t.unsqueeze(1))
        gx_p, gy_p = gx_p.squeeze(1), gy_p.squeeze(1)
        gx_c, gy_c = gx_c.squeeze(1), gy_c.squeeze(1)

        norm = torch.sqrt(gx_c * gx_c + gy_c * gy_c + self.eps)
        nx = gx_c / norm
        ny = gy_c / norm
        tx = -ny
        ty = nx

        tangential_sq = (gx_p * tx + gy_p * ty).abs().pow(2)
        return self._masked_mean_on_skeleton(tangential_sq, skel_t)

    def _otgc_3d(self, p_cdpf: torch.Tensor, skel_t: torch.Tensor, ctm_t: torch.Tensor) -> torch.Tensor:
        gz_p, gy_p, gx_p = _sobel_grad_3d(p_cdpf.unsqueeze(1))
        gz_c, gy_c, gx_c = _sobel_grad_3d(ctm_t.unsqueeze(1))
        gz_p, gy_p, gx_p = gz_p.squeeze(1), gy_p.squeeze(1), gx_p.squeeze(1)
        gz_c, gy_c, gx_c = gz_c.squeeze(1), gy_c.squeeze(1), gx_c.squeeze(1)

        norm = torch.sqrt(gz_c * gz_c + gy_c * gy_c + gx_c * gx_c + self.eps)
        nz = gz_c / norm
        ny = gy_c / norm
        nx = gx_c / norm

        grad_sq = gz_p * gz_p + gy_p * gy_p + gx_p * gx_p
        dot_n = gz_p * nz + gy_p * ny + gx_p * nx
        tangential_sq = torch.clamp(grad_sq - dot_n * dot_n, min=0.0)
        return self._masked_mean_on_skeleton(tangential_sq, skel_t)

    def _masked_mean_on_skeleton(self, value: torch.Tensor, skel_t: torch.Tensor) -> torch.Tensor:
        mask = (skel_t > 0.5).float()
        dims = _spatial_sum_dims(value)
        num = (value * mask).sum(dim=dims)
        den = mask.sum(dim=dims).clamp_min(1.0)
        per_sample = num / den

        if not self.skip_empty_skeleton:
            return per_sample.mean()

        valid = (mask.sum(dim=dims) > 0).float()
        return (per_sample * valid).sum() / valid.sum().clamp_min(1.0)

    def _otgc(self, p_cdpf: torch.Tensor, skel_t: torch.Tensor, ctm_t: torch.Tensor) -> torch.Tensor:
        if p_cdpf.ndim == 3:
            return self._otgc_2d(p_cdpf, skel_t, ctm_t)
        if p_cdpf.ndim == 4:
            return self._otgc_3d(p_cdpf, skel_t, ctm_t)
        raise ValueError(f"Unsupported probability map shape: {tuple(p_cdpf.shape)}")

    def _mkc_terms(
        self,
        probs: torch.Tensor,
        target: torch.Tensor,
        gt_cache: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        class_indices: List[int] = list(range(self.num_classes))
        if self.ignore_background and self.num_classes > 1:
            class_indices = class_indices[1:]

        if not class_indices:
            zero = probs.new_tensor(0.0)
            return zero, zero

        cached_skeleton = None if gt_cache is None else gt_cache.get("skeleton")
        cached_ctm = None if gt_cache is None else gt_cache.get("ctm")
        expected_cache_ndim = target.ndim + 1
        use_cache = (
            cached_skeleton is not None
            and cached_ctm is not None
            and cached_skeleton.ndim == expected_cache_ndim
            and cached_ctm.ndim == expected_cache_ndim
            and cached_skeleton.shape[0] == target.shape[0]
            and cached_ctm.shape[0] == target.shape[0]
            and cached_skeleton.shape[1] == len(class_indices)
            and cached_ctm.shape[1] == len(class_indices)
        )

        sacmc_terms = []
        otgc_terms = []
        for cache_idx, cls_idx in enumerate(class_indices):
            target_bin = (target == cls_idx).float()
            p_cls = probs[:, cls_idx]
            p_cdpf = self._potential_kernel(p_cls)

            if use_cache:
                skel_t = cached_skeleton[:, cache_idx].to(device=target.device, dtype=torch.float32)
                ctm_t = cached_ctm[:, cache_idx].to(device=target.device, dtype=torch.float32)
            else:
                skel_t, ctm_t = self._build_skeleton_and_ctm(target_bin)

            sacmc_terms.append(self._sacmc(p_cdpf, skel_t, ctm_t))
            otgc_terms.append(self._otgc(p_cdpf, skel_t, ctm_t))

        return torch.stack(sacmc_terms).mean(), torch.stack(otgc_terms).mean()

    def forward(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        gt_cache: Optional[Dict[str, torch.Tensor]] = None,
        return_stats: bool = True,
    ):
        target = _prepare_target(logits, target)
        probs = torch.softmax(logits, dim=1)

        loss_dice = self.dice_loss(logits, target)
        weight = None if self.ce_class_weights is None else self.ce_class_weights.to(logits.device)
        if self.ignore_index is None:
            loss_ce = F.cross_entropy(logits, target, weight=weight)
        else:
            loss_ce = F.cross_entropy(logits, target, weight=weight, ignore_index=int(self.ignore_index))
        loss_sacmc, loss_otgc = self._mkc_terms(probs=probs, target=target, gt_cache=gt_cache)

        total = (
            self.w_dice * loss_dice
            + self.alpha * loss_ce
            + self.gamma * loss_sacmc
            + self.beta * loss_otgc
        )

        if not return_stats:
            return total

        stats: Dict[str, float] = {
            "loss_dice": float(loss_dice.detach().cpu()),
            "loss_ce": float(loss_ce.detach().cpu()),
            "loss_sacmc": float(loss_sacmc.detach().cpu()),
            "loss_otgc": float(loss_otgc.detach().cpu()),
            "loss_total": float(total.detach().cpu()),
        }
        return total, stats


class MKCLoss2D(MKCLoss):
    """Alias for readability. Use logits with shape [N, C, H, W]."""


class MKCLoss3D(MKCLoss):
    """Alias for readability. Use logits with shape [N, C, D, H, W]."""


DiceCEMKCLoss = MKCLoss

__all__ = [
    "DiceCEMKCLoss",
    "MKCLoss",
    "MKCLoss2D",
    "MKCLoss3D",
    "MultiClassDiceLoss",
]


def _smoke_test() -> None:
    torch.manual_seed(7)

    logits_2d = torch.randn(2, 2, 32, 32, requires_grad=True)
    target_2d = torch.zeros(2, 32, 32, dtype=torch.long)
    target_2d[:, 14:18, 6:26] = 1
    loss_fn_2d = MKCLoss2D(num_classes=2, gamma=0.05, beta=0.02)
    loss_2d, stats_2d = loss_fn_2d(logits_2d, target_2d)
    loss_2d.backward()

    logits_3d = torch.randn(1, 2, 8, 16, 16, requires_grad=True)
    target_3d = torch.zeros(1, 8, 16, 16, dtype=torch.long)
    target_3d[:, 1:7, 8, 8] = 1
    loss_fn_3d = MKCLoss3D(num_classes=2, gamma=0.05, beta=0.02)
    loss_3d, stats_3d = loss_fn_3d(logits_3d, target_3d)
    loss_3d.backward()

    print("2D MKC smoke test:", {k: round(v, 6) for k, v in stats_2d.items()})
    print("3D MKC smoke test:", {k: round(v, 6) for k, v in stats_3d.items()})


if __name__ == "__main__":
    _smoke_test()

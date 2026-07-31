from __future__ import annotations

"""2D morphological cbDice adapted from the official MICCAI 2024 code.

Reference implementation:
https://github.com/PengchengShi1220/cbDice/blob/main/loss/cbdice_loss.py

The upstream implementation is Apache-2.0 licensed.  This adaptation keeps the
published weighting equations, uses the same 10-step morphological
skeletonization by default, and uses SciPy EDT because cuCIM/CuPy are not
available in the current FetReg environment.
"""

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt


def _soft_erode(image: torch.Tensor) -> torch.Tensor:
    vertical = -F.max_pool2d(-image, (3, 1), (1, 1), (1, 0))
    horizontal = -F.max_pool2d(-image, (1, 3), (1, 1), (0, 1))
    return torch.minimum(vertical, horizontal)


def _soft_dilate(image: torch.Tensor) -> torch.Tensor:
    return F.max_pool2d(image, (3, 3), (1, 1), (1, 1))


def _soft_skeleton(image: torch.Tensor, iterations: int) -> torch.Tensor:
    opened = _soft_dilate(_soft_erode(image))
    skeleton = F.relu(image - opened)
    for _ in range(int(iterations)):
        image = _soft_erode(image)
        opened = _soft_dilate(_soft_erode(image))
        delta = F.relu(image - opened)
        skeleton = skeleton + F.relu(delta - skeleton * delta)
    return skeleton


def _distance_transform_batch(mask: torch.Tensor) -> torch.Tensor:
    """Compute 2D EDT per sample on CPU, then return it on the source device."""
    mask_np = mask.detach().cpu().numpy().astype(np.uint8, copy=False)
    distances = np.stack(
        [distance_transform_edt(sample).astype(np.float32, copy=False) for sample in mask_np],
        axis=0,
    )
    return torch.from_numpy(distances).to(device=mask.device)


def _combine_tensors(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    a_c = a * c
    b_c = b * c
    combined = b_c.clone()
    use_a = (a != 0) & (b == 0)
    combined[use_a] = a_c[use_a]
    return combined


def _get_weights(
    mask_input: torch.Tensor,
    skeleton_input: torch.Tensor,
    probability_weighted: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if probability_weighted:
        mask_probability = mask_input
        skeleton_probability = skeleton_input
        mask = (mask_probability > 0.5).to(torch.int32)
        skeleton = (skeleton_probability > 0.5).to(torch.int32)
    else:
        mask_probability = None
        skeleton_probability = None
        mask = mask_input.to(torch.int32)
        skeleton = skeleton_input.to(torch.int32)

    with torch.no_grad():
        distances = _distance_transform_batch(mask)
        distances[mask == 0] = 0

        skeleton_radius = torch.zeros_like(distances, dtype=torch.float32)
        skeleton_radius[skeleton == 1] = distances[skeleton == 1]
        distance_normalized = torch.zeros_like(distances, dtype=torch.float32)
        radius_normalized = torch.zeros_like(skeleton_radius, dtype=torch.float32)
        inverse_radius = torch.zeros_like(distances, dtype=torch.float32)

        for batch_index in range(skeleton_radius.shape[0]):
            distance_i = distances[batch_index]
            radius_i = skeleton_radius[batch_index]
            radius_max = radius_i.max().clamp_min(1.0)
            radius_min = radius_i.min().clamp_min(1.0)
            distance_i = distance_i.clamp_max(radius_max)
            distance_normalized[batch_index] = distance_i / radius_max
            radius_normalized[batch_index] = radius_i / radius_max
            inverse_radius[batch_index] = (radius_max - radius_i + radius_min) / radius_max

        inverse_radius[skeleton == 0] = 0

    if probability_weighted:
        assert mask_probability is not None and skeleton_probability is not None
        return (
            distance_normalized * mask_probability,
            radius_normalized * mask_probability,
            inverse_radius * skeleton_probability,
        )
    return (
        distance_normalized * mask,
        radius_normalized * mask,
        inverse_radius * skeleton,
    )


class SoftCbDiceLoss(torch.nn.Module):
    """Centerline-boundary Dice loss for binary foreground segmentation."""

    def __init__(self, iterations: int = 10, smooth: float = 1.0) -> None:
        super().__init__()
        self.iterations = int(iterations)
        self.smooth = float(smooth)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if logits.ndim != 4 or target.ndim != 3:
            raise ValueError("SoftCbDiceLoss expects logits [B,C,H,W] and target [B,H,W].")

        foreground_logits = logits[:, 1:].amax(dim=1, keepdim=True)
        binary_logits = torch.cat([logits[:, :1], foreground_logits], dim=1)
        foreground_probability = torch.softmax(binary_logits, dim=1)[:, 1]

        with torch.no_grad():
            target_foreground = (target > 0).float()
            prediction_hard = (foreground_probability > 0.5).float()
            skeleton_prediction_hard = _soft_skeleton(
                prediction_hard.unsqueeze(1), self.iterations
            ).squeeze(1)
            skeleton_target = _soft_skeleton(
                target_foreground.unsqueeze(1), self.iterations
            ).squeeze(1)

        skeleton_prediction_probability = skeleton_prediction_hard * foreground_probability
        q_vl, q_slvl, q_sl = _get_weights(
            target_foreground, skeleton_target, probability_weighted=False
        )
        q_vp, q_spvp, q_sp = _get_weights(
            foreground_probability,
            skeleton_prediction_probability,
            probability_weighted=True,
        )

        weighted_precision = (
            (q_sp * q_vl).sum() + self.smooth
        ) / (_combine_tensors(q_spvp, q_slvl, q_sp).sum() + self.smooth)
        weighted_sensitivity = (
            (q_sl * q_vp).sum() + self.smooth
        ) / (_combine_tensors(q_slvl, q_spvp, q_sl).sum() + self.smooth)
        similarity = 2.0 * weighted_precision * weighted_sensitivity / (
            weighted_precision + weighted_sensitivity + 1e-7
        )
        return 1.0 - similarity

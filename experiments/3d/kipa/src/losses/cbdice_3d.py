from __future__ import annotations

"""3D morphological cbDice adapted from the official MICCAI 2024 code.

Reference implementation:
https://github.com/PengchengShi1220/cbDice/blob/main/loss/cbdice_loss.py

The upstream implementation is Apache-2.0 licensed. This adaptation preserves
the published 3D weighting equations and uses SciPy EDT because the current
environment does not provide cuCIM/CuPy.
"""

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

from src.losses.cldice_3d_stub import _soft_skel_3d


def _distance_transform_batch(mask: torch.Tensor) -> torch.Tensor:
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
            inverse = (radius_max - radius_i + radius_min) / radius_max
            inverse_radius[batch_index] = inverse.square()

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


class SoftCbDiceLoss3D(torch.nn.Module):
    def __init__(self, iterations: int = 10, smooth: float = 1.0) -> None:
        super().__init__()
        self.iterations = int(iterations)
        self.smooth = float(smooth)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if logits.ndim != 5 or target.ndim != 4:
            raise ValueError("SoftCbDiceLoss3D expects logits [B,C,D,H,W] and target [B,D,H,W].")

        foreground_logits = logits[:, 1:].amax(dim=1, keepdim=True)
        binary_logits = torch.cat([logits[:, :1], foreground_logits], dim=1)
        foreground_probability = torch.softmax(binary_logits, dim=1)[:, 1]

        with torch.no_grad():
            target_foreground = (target > 0).float()
            prediction_hard = (foreground_probability > 0.5).float()
            skeleton_prediction_hard = _soft_skel_3d(
                prediction_hard.unsqueeze(1), self.iterations
            ).squeeze(1)
            skeleton_target = _soft_skel_3d(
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

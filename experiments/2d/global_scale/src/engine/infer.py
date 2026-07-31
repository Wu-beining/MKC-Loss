from __future__ import annotations

from typing import Tuple

import torch


def sliding_window_predict(
    model: torch.nn.Module,
    image: torch.Tensor,
    patch_size: Tuple[int, int],
    stride_ratio: float = 0.5,
) -> torch.Tensor:
    _, _, h, w = image.shape
    ph, pw = patch_size
    if h <= ph and w <= pw:
        return model(image)
    stride_h = max(1, int(ph * stride_ratio))
    stride_w = max(1, int(pw * stride_ratio))
    h_starts = list(range(0, max(1, h - ph + 1), stride_h))
    w_starts = list(range(0, max(1, w - pw + 1), stride_w))
    if h > ph and h_starts[-1] != h - ph:
        h_starts.append(h - ph)
    if w > pw and w_starts[-1] != w - pw:
        w_starts.append(w - pw)
    pred_sum = None
    count = torch.zeros((1, 1, h, w), device=image.device)
    for hs in h_starts:
        for ws in w_starts:
            patch = image[:, :, hs : hs + ph, ws : ws + pw]
            logits = model(patch)
            if pred_sum is None:
                pred_sum = torch.zeros((1, logits.shape[1], h, w), device=image.device)
            pred_sum[:, :, hs : hs + ph, ws : ws + pw] += logits
            count[:, :, hs : hs + ph, ws : ws + pw] += 1.0
    return pred_sum / count.clamp_min(1.0)

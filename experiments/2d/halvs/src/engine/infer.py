from __future__ import annotations

from typing import Tuple

import torch


def sliding_window_predict(
    model: torch.nn.Module,
    image: torch.Tensor,
    patch_size: Tuple[int, int],
    stride_ratio: float = 0.5,
) -> torch.Tensor:
    # image: [1, C, H, W]
    _, c, h, w = image.shape
    ph, pw = patch_size

    stride_h = max(1, int(ph * stride_ratio))
    stride_w = max(1, int(pw * stride_ratio))

    pred_sum = None
    count = torch.zeros((1, 1, h, w), device=image.device)

    h_starts = list(range(0, max(1, h - ph + 1), stride_h))
    w_starts = list(range(0, max(1, w - pw + 1), stride_w))
    if h_starts[-1] != h - ph and h > ph:
        h_starts.append(h - ph)
    if w_starts[-1] != w - pw and w > pw:
        w_starts.append(w - pw)

    if h <= ph:
        h_starts = [0]
    if w <= pw:
        w_starts = [0]

    for hs in h_starts:
        for ws in w_starts:
            he = min(hs + ph, h)
            we = min(ws + pw, w)
            hs = he - ph if he - ph >= 0 else 0
            ws = we - pw if we - pw >= 0 else 0

            patch = image[:, :, hs:he, ws:we]
            logits_patch = model(patch)

            if pred_sum is None:
                num_classes = logits_patch.shape[1]
                pred_sum = torch.zeros((1, num_classes, h, w), device=image.device)

            pred_sum[:, :, hs:he, ws:we] += logits_patch
            count[:, :, hs:he, ws:we] += 1.0

    return pred_sum / torch.clamp(count, min=1.0)

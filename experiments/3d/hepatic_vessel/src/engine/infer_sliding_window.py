from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F


def sliding_window_predict_3d(
    model: torch.nn.Module,
    image: torch.Tensor,
    patch_size: Tuple[int, int, int],
    overlap: float = 0.5,
) -> torch.Tensor:
    # image: [1, C, D, H, W]
    _, c, d, h, w = image.shape
    pd, ph, pw = patch_size

    if d < pd or h < ph or w < pw:
        pad_d = max(0, pd - d)
        pad_h = max(0, ph - h)
        pad_w = max(0, pw - w)
        image = F.pad(image, (0, pad_w, 0, pad_h, 0, pad_d), mode="replicate")
        _, c, d, h, w = image.shape

    sd = max(1, int(pd * (1.0 - overlap)))
    sh = max(1, int(ph * (1.0 - overlap)))
    sw = max(1, int(pw * (1.0 - overlap)))

    dz = list(range(0, max(1, d - pd + 1), sd))
    hy = list(range(0, max(1, h - ph + 1), sh))
    wx = list(range(0, max(1, w - pw + 1), sw))

    if dz[-1] != d - pd:
        dz.append(d - pd)
    if hy[-1] != h - ph:
        hy.append(h - ph)
    if wx[-1] != w - pw:
        wx.append(w - pw)

    pred_sum = None
    count = torch.zeros((1, 1, d, h, w), device=image.device)

    with torch.no_grad():
        for z in dz:
            for y in hy:
                for x in wx:
                    patch = image[:, :, z : z + pd, y : y + ph, x : x + pw]
                    logits_patch = model(patch)

                    if pred_sum is None:
                        num_classes = logits_patch.shape[1]
                        pred_sum = torch.zeros((1, num_classes, d, h, w), device=image.device)

                    pred_sum[:, :, z : z + pd, y : y + ph, x : x + pw] += logits_patch
                    count[:, :, z : z + pd, y : y + ph, x : x + pw] += 1.0

    logits = pred_sum / torch.clamp(count, min=1.0)
    return logits

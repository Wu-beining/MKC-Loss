from __future__ import annotations

from typing import Dict, List, Mapping

import numpy as np
import torch
from tqdm import tqdm

from src.engine.infer_sliding_window import sliding_window_predict_3d
from src.metrics.dice_3d import (
    cldice_per_class,
    dice_per_class,
    iou_per_class,
    summarize_cldice,
    summarize_dice,
    summarize_iou,
)
from src.metrics.hd95_3d import hd95_per_class, summarize_hd95
from src.utils.selection import compute_composite_score


def validate(
    model: torch.nn.Module,
    loader,
    criterion,
    device: torch.device,
    num_classes: int,
    class_names: List[str],
    patch_size,
    sw_overlap: float,
    compute_hd95: bool,
    hd95_empty_value: float,
    composite_weights: Mapping[str, float],
) -> Dict[str, float]:
    model.eval()

    loss_sum = 0.0
    dice_acc = torch.zeros(num_classes, device=device)
    iou_acc = torch.zeros(num_classes, device=device)
    hd95_acc = np.zeros((num_classes,), dtype=np.float64)
    cldice_acc = []
    n = 0

    pbar = tqdm(loader, desc="Val", leave=False)
    with torch.no_grad():
        for batch in pbar:
            image = batch["image"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            spacing = batch["spacing"][0].cpu().numpy().tolist()

            logits = sliding_window_predict_3d(
                model=model,
                image=image,
                patch_size=tuple(patch_size),
                overlap=float(sw_overlap),
            )

            gt_d, gt_h, gt_w = mask.shape[1:]
            logits = logits[:, :, :gt_d, :gt_h, :gt_w]

            if criterion is not None:
                loss, _ = criterion(logits, mask)
                loss_sum += float(loss.detach().cpu())

            pred = torch.argmax(logits, dim=1)
            dice_acc += dice_per_class(pred, mask, num_classes=num_classes)
            iou_acc += iou_per_class(pred, mask, num_classes=num_classes)

            cl_scores = cldice_per_class(pred, mask, num_classes=num_classes, ignore_background=True)
            if cl_scores:
                cldice_acc.append(torch.tensor(cl_scores, dtype=torch.float32))

            if compute_hd95:
                pred_np = pred[0].detach().cpu().numpy()
                gt_np = mask[0].detach().cpu().numpy()
                hd95_acc += hd95_per_class(
                    pred_np,
                    gt_np,
                    num_classes=num_classes,
                    spacing=spacing,
                    empty_value=float(hd95_empty_value),
                )

            n += 1

    dice_mean = dice_acc / max(n, 1)
    iou_mean = iou_acc / max(n, 1)

    out = summarize_dice(dice_mean, class_names=class_names)
    out.update(summarize_iou(iou_mean, class_names=class_names))

    if cldice_acc:
        cldice_mean = torch.stack(cldice_acc, dim=0).mean(dim=0).tolist()
    else:
        cldice_mean = []
    out.update(summarize_cldice(cldice_mean, class_names=class_names, ignore_background=True))
    out["val_loss_total"] = loss_sum / max(n, 1) if criterion is not None else 0.0

    if compute_hd95:
        hd95_mean = hd95_acc / max(n, 1)
        out.update(summarize_hd95(hd95_mean, class_names=class_names))

    out["composite_score"] = compute_composite_score(out, composite_weights)
    return out

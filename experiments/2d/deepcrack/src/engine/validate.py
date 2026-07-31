from __future__ import annotations

from typing import Dict, List

import torch
from tqdm import tqdm

from src.engine.infer import sliding_window_predict
from src.metrics.dice import dice_per_class, summarize_dice


def validate(
    model: torch.nn.Module,
    loader,
    criterion,
    device: torch.device,
    num_classes: int,
    class_names: List[str],
    val_mode: str,
    patch_size,
    stride_ratio: float,
) -> Dict[str, float]:
    model.eval()

    loss_sum = 0.0
    dice_acc = torch.zeros(num_classes, device=device)
    n = 0

    pbar = tqdm(loader, desc="Val", leave=False)
    with torch.no_grad():
        for batch in pbar:
            image = batch["image"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)

            if val_mode == "sliding_window":
                logits = sliding_window_predict(
                    model=model,
                    image=image,
                    patch_size=tuple(patch_size),
                    stride_ratio=float(stride_ratio),
                )
            else:
                logits = model(image)

            loss, _ = criterion(logits, mask)
            loss_sum += float(loss.detach().cpu())

            pred = torch.argmax(logits, dim=1)
            dvec = dice_per_class(pred, mask, num_classes=num_classes)
            dice_acc += dvec
            n += 1

    dice_mean = dice_acc / max(n, 1)
    out = summarize_dice(dice_mean, class_names=class_names)
    out["val_loss_total"] = loss_sum / max(n, 1)
    return out

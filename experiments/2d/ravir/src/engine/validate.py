from __future__ import annotations

from typing import Dict, List

import torch
from tqdm import tqdm

from src.engine.infer import sliding_window_predict
from src.metrics.segmentation import SegmentationMeter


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
    compute_cldice: bool = False,
    compute_hd95: bool = False,
    hd95_empty_value: float = 1000.0,
) -> Dict[str, float]:
    model.eval()

    loss_sum = 0.0
    n = 0
    meter = SegmentationMeter(
        num_classes=num_classes,
        class_names=class_names,
        compute_cldice=compute_cldice,
        compute_hd95=compute_hd95,
        hd95_empty_value=hd95_empty_value,
    )

    pbar = tqdm(loader, desc='Val', leave=False)
    with torch.no_grad():
        for batch in pbar:
            image = batch['image'].to(device, non_blocking=True)
            mask = batch['mask'].to(device, non_blocking=True)

            if val_mode == 'sliding_window':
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
            meter.update(pred, mask)
            n += 1

    out = meter.summary()
    out['val_loss_total'] = loss_sum / max(n, 1)
    return out

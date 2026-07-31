from __future__ import annotations

from typing import Dict, Tuple

import torch
from tqdm import tqdm

from src.engine.infer import sliding_window_predict
from src.metrics.segmentation import SegmentationMeter


def validate(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    num_classes: int,
    class_names: list[str],
    val_mode: str = "direct",
    patch_size: Tuple[int, int] = (224, 224),
    stride_ratio: float = 0.5,
    compute_cldice: bool = False,
    compute_hd95: bool = False,
    hd95_empty_value: float = 1000.0,
    composite_weights: dict | None = None,
) -> Dict[str, float]:
    model.eval()
    meter = SegmentationMeter(
        num_classes=num_classes,
        class_names=class_names,
        compute_cldice=compute_cldice,
        compute_hd95=compute_hd95,
        hd95_empty_value=hd95_empty_value,
        composite_weights=composite_weights,
    )
    with torch.no_grad():
        for batch in tqdm(loader, desc="Val", leave=False):
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            if val_mode == "sliding_window":
                logits = sliding_window_predict(model, images, patch_size=patch_size, stride_ratio=stride_ratio)
            else:
                logits = model(images)
            pred = torch.argmax(logits, dim=1)
            meter.update(pred, masks)
    return meter.summary()

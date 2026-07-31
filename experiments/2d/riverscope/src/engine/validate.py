from __future__ import annotations

from typing import Dict, Tuple

import torch
from tqdm import tqdm

from src.engine.infer import sliding_window_predict
from src.metrics.segmentation import SegmentationMeter


def _orig_hw(batch) -> tuple[int, int] | None:
    orig_size = batch.get("orig_size") if isinstance(batch, dict) else None
    if orig_size is None:
        return None
    if torch.is_tensor(orig_size):
        vals = orig_size.flatten().tolist()
        return int(vals[0]), int(vals[1])
    if isinstance(orig_size, (list, tuple)) and len(orig_size) == 2:
        h = orig_size[0]
        w = orig_size[1]
        if torch.is_tensor(h):
            h = h.flatten()[0].item()
        if torch.is_tensor(w):
            w = w.flatten()[0].item()
        return int(h), int(w)
    return None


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
            hw = _orig_hw(batch)
            if hw is not None and pred.shape[0] == 1:
                h, w = hw
                pred = pred[:, :h, :w]
                masks = masks[:, :h, :w]
            meter.update(pred, masks)
    return meter.summary()

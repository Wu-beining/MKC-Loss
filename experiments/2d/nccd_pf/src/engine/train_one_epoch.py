from __future__ import annotations

from typing import Dict

import torch
from tqdm import tqdm


def train_one_epoch(
    model: torch.nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    criterion,
    device: torch.device,
    scaler: torch.cuda.amp.GradScaler | None,
    amp_enabled: bool,
) -> Dict[str, float]:
    model.train()
    running: dict[str, float] = {}
    n_steps = 0
    pbar = tqdm(loader, desc="Train", leave=False)
    for images, masks in pbar:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            loss, stats = criterion(logits, masks)
        if scaler is not None and amp_enabled:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        for key, value in stats.items():
            running[key] = running.get(key, 0.0) + float(value)
        n_steps += 1
        pbar.set_postfix(loss=f"{running.get('loss_total', 0.0) / max(n_steps, 1):.4f}")
    return {key: value / max(n_steps, 1) for key, value in running.items()}

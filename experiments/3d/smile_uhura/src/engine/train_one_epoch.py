from __future__ import annotations

from typing import Dict

import torch
from tqdm import tqdm


def _move_cache_to_device(mkc_cache, device: torch.device):
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in mkc_cache.items()
    }


def train_one_epoch(model, loader, optimizer, criterion, device, scaler, amp_enabled: bool) -> Dict[str, float]:
    model.train()
    running = {}
    n_steps = 0

    pbar = tqdm(loader, desc='Train', leave=False)
    for batch in pbar:
        mkc_cache = None
        if isinstance(batch, (list, tuple)) and len(batch) == 3:
            images, masks, mkc_cache = batch
        else:
            images, masks = batch

        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        if mkc_cache is not None:
            mkc_cache = _move_cache_to_device(mkc_cache, device)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            if mkc_cache is None:
                loss, stats = criterion(logits, masks)
            else:
                loss, stats = criterion(logits, masks, gt_cache=mkc_cache)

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

    for key in list(running.keys()):
        running[key] /= max(n_steps, 1)
    return running

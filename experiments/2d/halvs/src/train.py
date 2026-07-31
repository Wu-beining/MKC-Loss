from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.datasets.halvs_dataset import HALVSDataset
from src.datasets.split import discover_pairs, save_fixed_split
from src.engine.train_one_epoch import train_one_epoch
from src.engine.validate import validate
from src.losses.factory import build_loss
from src.models import build_model
from src.test import evaluate_checkpoint
from src.utils.checkpoint import load_checkpoint, save_checkpoint
from src.utils.config import load_config
from src.utils.logger import ExperimentLogger
from src.utils.seed import set_seed


def build_optimizer(cfg_train, model: torch.nn.Module):
    opt_name = str(cfg_train.optimizer).lower()
    lr = float(cfg_train.lr)
    wd = float(cfg_train.weight_decay)

    if opt_name == 'adamw':
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    if opt_name == 'sgd':
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    raise ValueError(f'Unsupported optimizer: {cfg_train.optimizer}')


def build_scheduler(cfg_train, optimizer):
    sch_name = str(cfg_train.scheduler).lower()
    if sch_name == 'cosine':
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(cfg_train.epochs))
    if sch_name in {'none', 'null', ''}:
        return None
    raise ValueError(f'Unsupported scheduler: {cfg_train.scheduler}')


def _get_mkc_module(criterion):
    if hasattr(criterion, 'gamma') and hasattr(criterion, 'beta'):
        return criterion
    for name in ('mkc', 'mkc_loss'):
        sub = getattr(criterion, name, None)
        if sub is not None and hasattr(sub, 'gamma') and hasattr(sub, 'beta'):
            return sub
    return None


def _mkc_scale(epoch: int, warmup_epochs: int, ramp_epochs: int) -> float:
    if epoch <= warmup_epochs:
        return 0.0
    if ramp_epochs <= 0:
        return 1.0
    t = (epoch - warmup_epochs) / float(ramp_epochs)
    t = max(0.0, min(1.0, t))
    return 0.5 - 0.5 * math.cos(math.pi * t)


def _build_pairs(cfg):
    root = Path(cfg.dataset.root)
    train_pairs = discover_pairs(root / cfg.dataset.train_image_dir, root / cfg.dataset.train_mask_dir)
    val_pairs = discover_pairs(root / cfg.dataset.val_image_dir, root / cfg.dataset.val_mask_dir)
    save_fixed_split(
        Path(cfg.dataset.split_json),
        [item['stem'] for item in train_pairs],
        [item['stem'] for item in val_pairs],
        meta={
            'dataset_root': str(root),
            'mask_binarize_mode': str(cfg.dataset.mask_binarize_mode),
            'num_classes': int(cfg.dataset.num_classes),
            'class_names': list(cfg.dataset.class_names),
        },
    )
    return train_pairs, val_pairs


def _dataset_kwargs(cfg):
    return {
        'patch_size': tuple(cfg.input.patch_size),
        'train_samples_per_image': int(cfg.input.train_samples_per_image),
        'in_channels': int(cfg.input.in_channels),
        'mask_binarize_mode': str(cfg.dataset.mask_binarize_mode),
        'foreground_crop_prob': float(getattr(cfg.input, 'foreground_crop_prob', 0.0)),
        'foreground_crop_min_ratio': float(getattr(cfg.input, 'foreground_crop_min_ratio', 0.0)),
        'foreground_crop_num_trials': int(getattr(cfg.input, 'foreground_crop_num_trials', 8)),
        'max_train_fg_ratio': float(getattr(cfg.dataset, 'max_train_fg_ratio', 1.0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--resume', type=str, default='')
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg.dataset.seed))

    out_dir = Path(cfg.log.out_dir) / cfg.log.exp_name
    out_dir.mkdir(parents=True, exist_ok=True)

    with (out_dir / 'used_config.json').open('w', encoding='utf-8') as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    train_pairs, val_pairs = _build_pairs(cfg)
    print(f'Official split -> train: {len(train_pairs)}, val: {len(val_pairs)}')

    ds_kwargs = _dataset_kwargs(cfg)
    train_ds = HALVSDataset(pairs=train_pairs, mode='train', **ds_kwargs)
    val_ds = HALVSDataset(pairs=val_pairs, mode='val', **ds_kwargs)

    print(f'Train images after filtering: {len(train_ds.items)}')
    if train_ds.excluded_stems:
        print(f'Filtered high-foreground stems: {train_ds.excluded_stems}')

    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg.train.batch_size),
        shuffle=True,
        num_workers=int(cfg.train.num_workers),
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=int(cfg.train.num_workers),
        pin_memory=torch.cuda.is_available(),
    )

    model = build_model(
        in_channels=int(cfg.input.in_channels),
        num_classes=int(cfg.dataset.num_classes),
        cfg_model=getattr(cfg, 'model', None),
    ).to(device)
    criterion = build_loss(cfg.loss, num_classes=int(cfg.dataset.num_classes))

    mkc_module = _get_mkc_module(criterion)
    target_gamma = float(getattr(cfg.loss, 'gamma', 0.0))
    target_beta = float(getattr(cfg.loss, 'beta', 0.0))
    mkc_warmup_epochs = int(getattr(cfg.train, 'mkc_warmup_epochs', 10))
    mkc_ramp_epochs = int(getattr(cfg.train, 'mkc_ramp_epochs', 30))

    optimizer = build_optimizer(cfg.train, model)
    scheduler = build_scheduler(cfg.train, optimizer)

    amp_enabled = bool(cfg.train.amp) and device.type == 'cuda'
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    start_epoch = 1
    best_metric = -1.0

    if args.resume:
        resume_path = Path(args.resume)
        if resume_path.exists():
            ckpt = load_checkpoint(
                resume_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                map_location=device.type,
            )
            start_epoch = int(ckpt.get('epoch', 0)) + 1
            best_metric = float(ckpt.get('best_metric', -1.0))
            print(f'Resumed from {resume_path}, start_epoch={start_epoch}, best_metric={best_metric:.4f}')

    logger = ExperimentLogger(
        out_dir=out_dir,
        use_tensorboard=bool(cfg.log.use_tensorboard),
        use_csv=bool(cfg.log.csv_log),
    )

    epochs = int(cfg.train.epochs)
    eval_every = int(cfg.train.eval_every)
    save_every = int(cfg.train.save_every)
    early_stop_patience = int(getattr(cfg.train, 'early_stop_patience', 0))
    epochs_since_improvement = 0

    try:
        for epoch in range(start_epoch, epochs + 1):
            stop_training = False
            if mkc_module is not None:
                scale = _mkc_scale(epoch, mkc_warmup_epochs, mkc_ramp_epochs)
                mkc_module.gamma = target_gamma * scale
                mkc_module.beta = target_beta * scale

            train_metrics = train_one_epoch(
                model=model,
                loader=train_loader,
                optimizer=optimizer,
                criterion=criterion,
                device=device,
                scaler=scaler,
                amp_enabled=amp_enabled,
            )
            merged = {f'train_{k}': v for k, v in train_metrics.items()}
            if mkc_module is not None:
                merged['mkc_gamma'] = float(mkc_module.gamma)
                merged['mkc_beta'] = float(mkc_module.beta)

            if epoch % eval_every == 0:
                val_metrics = validate(
                    model=model,
                    loader=val_loader,
                    criterion=criterion,
                    device=device,
                    num_classes=int(cfg.dataset.num_classes),
                    class_names=list(cfg.dataset.class_names),
                    val_mode=str(cfg.input.val_mode),
                    patch_size=tuple(cfg.input.patch_size),
                    stride_ratio=float(cfg.input.val_stride_ratio),
                )
                merged.update({f'val_{k}': v for k, v in val_metrics.items()})

                score = float(val_metrics['dice_mean_no_bg'])
                if score > best_metric:
                    best_metric = score
                    epochs_since_improvement = 0
                    save_checkpoint(
                        path=out_dir / 'best.pth',
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        scaler=scaler,
                        epoch=epoch,
                        best_metric=best_metric,
                        config=cfg,
                    )
                elif early_stop_patience > 0:
                    epochs_since_improvement += eval_every
                    if epochs_since_improvement >= early_stop_patience:
                        stop_training = True

            if scheduler is not None:
                scheduler.step()

            if epoch % save_every == 0:
                save_checkpoint(
                    path=out_dir / 'latest.pth',
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    epoch=epoch,
                    best_metric=best_metric,
                    config=cfg,
                )

            logger.log(epoch=epoch, metrics=merged)
            print(
                f"Epoch [{epoch}/{epochs}] "
                f"train_loss={merged.get('train_loss_total', 0.0):.4f} "
                f"val_dice_no_bg={merged.get('val_dice_mean_no_bg', -1.0):.4f} "
                f"best={best_metric:.4f}"
            )
            if stop_training:
                print(
                    f"Early stopping at epoch {epoch}: "
                    f"no validation improvement for {epochs_since_improvement} epochs"
                )
                break
    finally:
        logger.close()

    best_ckpt = out_dir / 'best.pth'
    final_ckpt = best_ckpt if best_ckpt.exists() else (out_dir / 'latest.pth')

    final_metrics = evaluate_checkpoint(cfg, ckpt_path=final_ckpt, split='val')
    with (out_dir / 'final_test_summary.json').open('w', encoding='utf-8') as f:
        json.dump(final_metrics, f, indent=2, ensure_ascii=False)

    print('Final test (on val split) metrics:')
    print(json.dumps(final_metrics, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()

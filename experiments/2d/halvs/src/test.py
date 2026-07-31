from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.datasets.halvs_dataset import HALVSDataset
from src.datasets.split import discover_pairs, save_fixed_split
from src.engine.validate import validate
from src.losses.factory import build_loss
from src.models import build_model
from src.utils.checkpoint import load_checkpoint
from src.utils.config import load_config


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


def evaluate_checkpoint(cfg, ckpt_path: Path, split: str = 'val'):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_pairs, val_pairs = _build_pairs(cfg)
    pairs = train_pairs if split == 'train' else val_pairs

    ds = HALVSDataset(
        pairs=pairs,
        mode='val',
        **_dataset_kwargs(cfg),
    )
    loader = DataLoader(
        ds,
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

    load_checkpoint(ckpt_path, model=model, map_location=device.type)
    return validate(
        model=model,
        loader=loader,
        criterion=criterion,
        device=device,
        num_classes=int(cfg.dataset.num_classes),
        class_names=list(cfg.dataset.class_names),
        val_mode=str(cfg.input.val_mode),
        patch_size=tuple(cfg.input.patch_size),
        stride_ratio=float(cfg.input.val_stride_ratio),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--split', type=str, default='val', choices=['train', 'val'])
    parser.add_argument('--save_json', type=str, default='')
    args = parser.parse_args()

    cfg = load_config(args.config)
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        raise FileNotFoundError(f'Checkpoint not found: {ckpt_path}')

    metrics = evaluate_checkpoint(cfg, ckpt_path=ckpt_path, split=args.split)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))

    save_path = Path(args.save_json) if args.save_json else (ckpt_path.parent / 'test_summary.json')
    with save_path.open('w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f'Saved summary to: {save_path}')


if __name__ == '__main__':
    main()

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.global_scale_dataset import GlobalScaleDataset, discover_pairs, enrich_pair_stats
from src.datasets.split import create_or_load_cv5_split, get_fold_pairs
from src.engine.validate import validate
from src.models import build_model
from src.utils.checkpoint import load_checkpoint
from src.utils.config import load_config


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def _get(obj, key: str, default):
    try:
        return getattr(obj, key)
    except AttributeError:
        return default


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--ckpt", default="")
    parser.add_argument("--save-json", default="")
    args = parser.parse_args()

    cfg = load_config(args.config)
    pairs = discover_pairs(cfg.dataset.root, str(_get(cfg.dataset, "manifest_path", "cv5/all_paired.csv")))
    if bool(_get(cfg.dataset, "exclude_empty_masks", False)):
        pairs = [p for p in enrich_pair_stats(pairs) if bool(p.get("is_nonempty", False))]
    split = create_or_load_cv5_split(_resolve(cfg.dataset.split_json), pairs, int(cfg.dataset.n_folds), int(cfg.dataset.seed))
    _, val_pairs, _ = get_fold_pairs(split, pairs, fold=int(args.fold))
    loader = DataLoader(
        GlobalScaleDataset(
            val_pairs,
            mode="val",
            patch_size=tuple(cfg.input.patch_size),
            mask_binarize_mode=str(cfg.dataset.mask_binarize_mode),
            in_channels=int(cfg.input.in_channels),
            val_samples_per_image=int(_get(cfg.input, "val_samples_per_image", 1)),
        ),
        batch_size=1,
        shuffle=False,
        num_workers=int(cfg.train.num_workers),
        pin_memory=torch.cuda.is_available(),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(
        in_channels=int(cfg.input.in_channels),
        num_classes=int(cfg.dataset.num_classes),
        base_ch=int(_get(cfg.model, "base_ch", 32)),
        cfg_model=cfg.model,
    ).to(device)
    ckpt = args.ckpt or str(_resolve(cfg.log.out_dir) / f"{cfg.log.exp_name}_fold{int(args.fold)}" / "best.pth")
    load_checkpoint(ckpt, model=model, map_location=device.type)
    weights = dict(_get(cfg.selection, "composite_weights", {"dice": 0.55, "iou": 0.45}))
    metrics = validate(
        model=model,
        loader=loader,
        device=device,
        num_classes=int(cfg.dataset.num_classes),
        class_names=list(cfg.dataset.class_names),
        val_mode=str(cfg.input.val_mode),
        patch_size=tuple(cfg.input.patch_size),
        stride_ratio=float(cfg.input.val_stride_ratio),
        compute_cldice=True,
        compute_hd95=True,
        hd95_empty_value=float(_get(cfg.metrics, "hd95_empty_value", 1000.0)),
        composite_weights=weights,
    )
    metrics["checkpoint"] = str(ckpt)
    metrics["fold"] = int(args.fold)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    if args.save_json:
        out = _resolve(args.save_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()

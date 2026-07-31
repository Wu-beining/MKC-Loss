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

from src.datasets.seg_a_dataset import SegADataset3D
from src.datasets.split import discover_seg_a_pairs, load_cv_split
from src.engine.validate import validate
from src.losses.factory import build_loss
from src.models import build_model
from src.utils.checkpoint import load_checkpoint
from src.utils.config import load_config
from src.utils.mask_map import MaskMapper
from src.utils.selection import get_selection_config


def _resolve_path(path_like: str | Path) -> Path:
    path = Path(path_like)
    if path.is_absolute():
        return path
    return ROOT / path


def _get_clip_range(cfg_preprocess):
    if "intensity_clip" in cfg_preprocess:
        return tuple(cfg_preprocess.intensity_clip)
    if "hu_clip" in cfg_preprocess:
        return tuple(cfg_preprocess.hu_clip)
    raise AttributeError("preprocess.intensity_clip")


def _cfg_get(cfg_obj, key: str, default):
    try:
        return getattr(cfg_obj, key)
    except AttributeError:
        return default


def evaluate_checkpoint(cfg, ckpt_path: Path, split: str = "test", fold: int | None = None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fold = int(fold if fold is not None else getattr(cfg.dataset, "fold", 0))

    split_json = _resolve_path(cfg.dataset.split_json)
    pairs = discover_seg_a_pairs(
        data_root=_resolve_path(cfg.dataset.root),
        subsets=list(getattr(cfg.dataset, "subsets", [])) or None,
    )
    train_ids, val_ids, test_ids = load_cv_split(split_json=split_json, fold=fold)

    if split == "train":
        target_ids = train_ids
    elif split == "val":
        target_ids = val_ids
    elif split == "test":
        target_ids = test_ids
    else:
        raise ValueError(f"Unsupported split: {split}")

    mapper = MaskMapper(
        list(cfg.dataset.mask_values),
        positive_values=[int(v) for v in getattr(cfg.dataset, "positive_values", [])],
    )
    clip_range = _get_clip_range(cfg.preprocess)
    ds = SegADataset3D(
        pairs=pairs,
        case_ids=target_ids,
        mask_mapper=mapper,
        mode="val",
        patch_size=tuple(cfg.input.patch_size),
        train_samples_per_volume=int(cfg.input.train_samples_per_volume),
        foreground_sample_prob=float(cfg.input.foreground_sample_prob),
        intensity_clip=clip_range,
        use_zscore=bool(cfg.preprocess.zscore),
        clip_mode=str(_cfg_get(cfg.preprocess, "clip_mode", "percentile")),
        percentile_clip=tuple(_cfg_get(cfg.preprocess, "percentile_clip", [0.5, 99.5])),
        target_spacing=tuple(_cfg_get(cfg.preprocess, "target_spacing", [])) or None,
        resample_mode_image=str(_cfg_get(cfg.preprocess, "resample_mode_image", "linear")),
        cache_cases=False,
        enable_mkc_cache=False,
    )

    loader = DataLoader(
        ds,
        batch_size=1,
        shuffle=False,
        num_workers=int(cfg.train.num_workers),
        pin_memory=torch.cuda.is_available(),
    )

    _, composite_weights = get_selection_config(cfg)
    model = build_model(cfg.model).to(device)
    criterion = build_loss(cfg.loss, num_classes=int(cfg.dataset.num_classes))
    load_checkpoint(ckpt_path, model=model, map_location=device.type)

    metrics = validate(
        model=model,
        loader=loader,
        criterion=criterion,
        device=device,
        num_classes=int(cfg.dataset.num_classes),
        class_names=list(cfg.dataset.class_names),
        patch_size=tuple(cfg.input.patch_size),
        sw_overlap=float(cfg.input.sw_overlap),
        compute_cldice=bool(getattr(cfg.metrics, "compute_cldice", True)),
        compute_hd95=bool(cfg.metrics.compute_hd95),
        hd95_empty_value=float(cfg.metrics.hd95_empty_value),
        composite_weights=composite_weights,
    )
    metrics["fold"] = int(fold)
    metrics["split"] = split
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--fold", type=int, default=None)
    parser.add_argument("--save_json", type=str, default="")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.fold is not None:
        cfg.dataset.fold = int(args.fold)

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    metrics = evaluate_checkpoint(cfg, ckpt_path=ckpt_path, split=args.split, fold=args.fold)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))

    if args.save_json:
        save_json = Path(args.save_json)
    else:
        save_json = ckpt_path.parent / f"{args.split}_summary.json"

    with save_json.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"Saved summary to: {save_json}")


if __name__ == "__main__":
    main()

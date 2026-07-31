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

from src.datasets.ravir_dataset import RAVIRDataset
from src.datasets.split import create_or_load_split, discover_pairs
from src.engine.validate import validate
from src.losses.factory import build_loss
from src.models import build_model
from src.utils.checkpoint import load_checkpoint
from src.utils.config import load_config
from src.utils.mask_map import MaskMapper


def evaluate_checkpoint(cfg, ckpt_path: Path, split: str = "val"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    root = Path(cfg.dataset.root)
    image_dir = root / cfg.dataset.image_dir
    mask_dir = root / cfg.dataset.mask_dir

    pairs = discover_pairs(image_dir, mask_dir)
    stems = [p["stem"] for p in pairs]
    train_stems, val_stems = create_or_load_split(
        split_json=Path(cfg.dataset.split_json),
        stems=stems,
        split_ratio=float(cfg.dataset.split_ratio),
        seed=int(cfg.dataset.seed),
    )
    target_stems = train_stems if split == "train" else val_stems

    mapper = MaskMapper(list(cfg.dataset.mask_values))
    ds = RAVIRDataset(
        pairs=pairs,
        stems=target_stems,
        mask_mapper=mapper,
        mode="val",
        patch_size=tuple(cfg.input.patch_size),
        train_samples_per_image=int(cfg.input.train_samples_per_image),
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
        cfg_model=getattr(cfg, "model", None),
    ).to(device)
    criterion = build_loss(cfg.loss, num_classes=int(cfg.dataset.num_classes))

    load_checkpoint(ckpt_path, model=model, map_location=device.type)

    metrics = validate(
        model=model,
        loader=loader,
        criterion=criterion,
        device=device,
        num_classes=int(cfg.dataset.num_classes),
        class_names=list(cfg.dataset.class_names),
        val_mode=str(cfg.input.val_mode),
        patch_size=tuple(cfg.input.patch_size),
        stride_ratio=float(cfg.input.val_stride_ratio),
        compute_cldice=bool(getattr(getattr(cfg, "metrics", None), "final_compute_cldice", getattr(getattr(cfg, "metrics", None), "compute_cldice", False))),
        compute_hd95=bool(getattr(getattr(cfg, "metrics", None), "final_compute_hd95", getattr(getattr(cfg, "metrics", None), "compute_hd95", False))),
        hd95_empty_value=float(getattr(getattr(cfg, "metrics", None), "hd95_empty_value", 1000.0)),
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--split", type=str, default="val", choices=["train", "val"])
    parser.add_argument("--save_json", type=str, default="")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    metrics = evaluate_checkpoint(cfg, ckpt_path=ckpt_path, split=args.split)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))

    if args.save_json:
        save_path = Path(args.save_json)
    else:
        save_path = ckpt_path.parent / "test_summary.json"
    with save_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(f"Saved summary to: {save_path}")


if __name__ == "__main__":
    main()

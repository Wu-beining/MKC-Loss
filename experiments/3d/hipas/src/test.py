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

from src.datasets.hipas_dataset import HiPasDataset3D
from src.datasets.split import create_or_load_split, discover_pairs_nnunet_single
from src.engine.validate import validate
from src.losses.factory import build_loss
from src.models import build_model
from src.utils.checkpoint import load_checkpoint
from src.utils.config import load_config
from src.utils.mask_map import MaskMapper


def evaluate_checkpoint(cfg, ckpt_path: Path, split: str = "val"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dir = Path(cfg.dataset.root)
    pairs = discover_pairs_nnunet_single(data_dir)
    case_ids = [p["case_id"] for p in pairs]

    train_ids, val_ids = create_or_load_split(
        split_json=Path(cfg.dataset.split_json),
        case_ids=case_ids,
        split_ratio=float(cfg.dataset.split_ratio),
        seed=int(cfg.dataset.seed),
    )
    target_ids = train_ids if split == "train" else val_ids

    mapper = MaskMapper(list(cfg.dataset.mask_values))
    ds = HiPasDataset3D(
        pairs=pairs,
        case_ids=target_ids,
        mask_mapper=mapper,
        mode="val",
        patch_size=tuple(cfg.input.patch_size),
        train_samples_per_volume=int(cfg.input.train_samples_per_volume),
        foreground_sample_prob=float(cfg.input.foreground_sample_prob),
        hu_clip=tuple(cfg.preprocess.hu_clip),
        use_zscore=bool(cfg.preprocess.zscore),
    )

    loader = DataLoader(
        ds,
        batch_size=1,
        shuffle=False,
        num_workers=int(cfg.train.num_workers),
        pin_memory=torch.cuda.is_available(),
    )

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
        compute_hd95=bool(cfg.metrics.compute_hd95),
        hd95_empty_value=float(cfg.metrics.hd95_empty_value),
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
        save_json = Path(args.save_json)
    else:
        save_json = ckpt_path.parent / "test_summary.json"

    with save_json.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"Saved summary to: {save_json}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.fetreg_dataset import FetRegDataset, discover_pairs, enrich_pair_stats
from src.datasets.sampler import build_nonempty_balanced_sampler
from src.datasets.split import create_or_load_cv5_split, get_fold_pairs
from src.engine.train_one_epoch import train_one_epoch
from src.engine.validate import validate
from src.losses.factory import build_loss
from src.models import build_model
from src.utils.checkpoint import load_checkpoint, save_checkpoint
from src.utils.config import load_config
from src.utils.logger import ExperimentLogger
from src.utils.seed import set_seed


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def _cfg_get(obj, key: str, default):
    try:
        return getattr(obj, key)
    except AttributeError:
        return default


def _to_plain(obj):
    if isinstance(obj, dict):
        return {k: _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_plain(v) for v in obj]
    return obj


def build_optimizer(cfg_train, model: torch.nn.Module):
    name = str(cfg_train.optimizer).lower()
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=float(cfg_train.lr), weight_decay=float(cfg_train.weight_decay))
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=float(cfg_train.lr), momentum=0.9, weight_decay=float(cfg_train.weight_decay))
    raise ValueError(f"Unsupported optimizer: {cfg_train.optimizer}")


def build_scheduler(cfg_train, optimizer):
    name = str(cfg_train.scheduler).lower()
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(cfg_train.epochs))
    if name in {"none", "null", ""}:
        return None
    raise ValueError(f"Unsupported scheduler: {cfg_train.scheduler}")


def _get_mkc_module(criterion):
    if hasattr(criterion, "gamma") and hasattr(criterion, "beta"):
        return criterion
    for name in ("mkc", "mkc_loss"):
        sub = getattr(criterion, name, None)
        if sub is not None and hasattr(sub, "gamma") and hasattr(sub, "beta"):
            return sub
    return None


def _mkc_scale(epoch: int, warmup_epochs: int, ramp_epochs: int) -> float:
    if epoch <= warmup_epochs:
        return 0.0
    if ramp_epochs <= 0:
        return 1.0
    t = max(0.0, min(1.0, (epoch - warmup_epochs) / float(ramp_epochs)))
    return 0.5 - 0.5 * math.cos(math.pi * t)


def _composite_weights(cfg) -> dict:
    weights = _cfg_get(_cfg_get(cfg, "selection", {}), "composite_weights", {"dice": 0.55, "iou": 0.45})
    return {str(k): float(v) for k, v in dict(weights).items()}


def _build_loaders(cfg, fold: int):
    pairs = discover_pairs(
        data_root=cfg.dataset.root,
        manifest_path=str(_cfg_get(cfg.dataset, "manifest_path", "cv5/all_paired.csv")),
    )
    if bool(_cfg_get(cfg.dataset, "exclude_empty_masks", False)):
        pairs = enrich_pair_stats(pairs)
        before = len(pairs)
        pairs = [p for p in pairs if bool(p.get("is_nonempty", False))]
        print(f"[Data] Nonempty-only protocol: kept {len(pairs)} / {before} paired cases")
    split = create_or_load_cv5_split(
        split_json=_resolve(cfg.dataset.split_json),
        pairs=pairs,
        n_folds=int(cfg.dataset.n_folds),
        seed=int(cfg.dataset.seed),
    )
    train_pairs, val_pairs, fold_meta = get_fold_pairs(split, pairs, fold=fold)
    print(
        f"[Data] Fold {fold}: train={len(train_pairs)} "
        f"(nonempty={sum(p['is_nonempty'] for p in train_pairs)}), "
        f"val={len(val_pairs)} (nonempty={sum(p['is_nonempty'] for p in val_pairs)})"
    )

    train_ds = FetRegDataset(
        train_pairs,
        mode="train",
        patch_size=tuple(cfg.input.patch_size),
        mask_binarize_mode=str(cfg.dataset.mask_binarize_mode),
        augment=bool(_cfg_get(cfg.input, "augment", True)),
        seed=int(cfg.dataset.seed) + int(fold),
        in_channels=int(cfg.input.in_channels),
        train_samples_per_image=int(_cfg_get(cfg.input, "train_samples_per_image", 2)),
        val_samples_per_image=int(_cfg_get(cfg.input, "val_samples_per_image", 1)),
        foreground_sample_prob=float(_cfg_get(cfg.input, "foreground_sample_prob", 0.75)),
    )
    val_ds = FetRegDataset(
        val_pairs,
        mode="val",
        patch_size=tuple(cfg.input.patch_size),
        mask_binarize_mode=str(cfg.dataset.mask_binarize_mode),
        augment=False,
        seed=int(cfg.dataset.seed) + int(fold),
        in_channels=int(cfg.input.in_channels),
        train_samples_per_image=int(_cfg_get(cfg.input, "train_samples_per_image", 2)),
        val_samples_per_image=int(_cfg_get(cfg.input, "val_samples_per_image", 1)),
        foreground_sample_prob=float(_cfg_get(cfg.input, "foreground_sample_prob", 0.75)),
        val_full_image=bool(_cfg_get(cfg.input, "val_full_image", True)),
    )

    sampler = None
    shuffle = True
    if bool(_cfg_get(cfg.sampling, "use_weighted_nonempty_sampler", True)):
        sampler = build_nonempty_balanced_sampler(
            train_pairs,
            target_nonempty_fraction=float(_cfg_get(cfg.sampling, "target_nonempty_fraction", 0.5)),
        )
        shuffle = False

    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg.train.batch_size),
        shuffle=shuffle,
        sampler=sampler,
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
        drop_last=False,
    )
    return train_loader, val_loader, split, fold_meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--fold", type=int, default=None)
    parser.add_argument("--resume", default="")
    args = parser.parse_args()

    cfg = load_config(args.config)
    fold = int(args.fold if args.fold is not None else _cfg_get(cfg.dataset, "fold", 0))
    if fold < 0 or fold >= int(cfg.dataset.n_folds):
        raise ValueError(f"fold must be in [0, {int(cfg.dataset.n_folds) - 1}], got {fold}")

    seed = int(cfg.dataset.seed) + fold
    set_seed(seed)
    torch.set_num_threads(int(os.environ.get("CPU_THREADS", _cfg_get(cfg.train, "cpu_threads", 2))))

    exp_name = f"{cfg.log.exp_name}_fold{fold}"
    out_dir = _resolve(cfg.log.out_dir) / exp_name
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "used_config.json").open("w", encoding="utf-8") as f:
        payload = _to_plain(cfg)
        payload["runtime_fold"] = fold
        json.dump(payload, f, indent=2, ensure_ascii=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Startup] Using device: {device}")
    print(f"[Startup] Config: {args.config}, fold={fold}, seed={seed}")
    print(f"[Startup] Selection metric: {cfg.selection.val_selection_metric}")

    train_loader, val_loader, split, fold_meta = _build_loaders(cfg, fold)
    with (out_dir / "fold_meta.json").open("w", encoding="utf-8") as f:
        json.dump({"split": split, "fold_meta": fold_meta}, f, indent=2, ensure_ascii=False)

    model = build_model(
        in_channels=int(cfg.input.in_channels),
        num_classes=int(cfg.dataset.num_classes),
        base_ch=int(_cfg_get(cfg.model, "base_ch", 32)),
        cfg_model=cfg.model,
    ).to(device)
    criterion = build_loss(cfg.loss, num_classes=int(cfg.dataset.num_classes))
    optimizer = build_optimizer(cfg.train, model)
    scheduler = build_scheduler(cfg.train, optimizer)
    amp_enabled = bool(cfg.train.amp) and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    mkc_module = _get_mkc_module(criterion)
    target_gamma = float(_cfg_get(cfg.loss, "gamma", 0.0))
    target_beta = float(_cfg_get(cfg.loss, "beta", 0.0))
    mkc_warmup_epochs = int(_cfg_get(cfg.train, "mkc_warmup_epochs", 10))
    mkc_ramp_epochs = int(_cfg_get(cfg.train, "mkc_ramp_epochs", 30))

    start_epoch = 1
    best_metric = -1.0
    if args.resume:
        ckpt = load_checkpoint(args.resume, model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler, map_location=device.type)
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_metric = float(ckpt.get("best_metric", -1.0))
        print(f"[Startup] Resumed {args.resume}: start_epoch={start_epoch}, best={best_metric:.4f}")

    logger = ExperimentLogger(out_dir=out_dir, csv_log=bool(_cfg_get(cfg.log, "csv_log", True)))
    weights = _composite_weights(cfg)
    selection_metric = str(cfg.selection.val_selection_metric)
    epochs = int(cfg.train.epochs)
    eval_every = int(cfg.train.eval_every)
    save_every = int(cfg.train.save_every)
    early_stop_patience = int(_cfg_get(cfg.train, "early_stop_patience", 0))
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
            merged = {f"train_{k}": v for k, v in train_metrics.items()}
            if mkc_module is not None:
                merged["mkc_gamma"] = float(mkc_module.gamma)
                merged["mkc_beta"] = float(mkc_module.beta)

            if epoch % eval_every == 0:
                val_metrics = validate(
                    model=model,
                    loader=val_loader,
                    device=device,
                    num_classes=int(cfg.dataset.num_classes),
                    class_names=list(cfg.dataset.class_names),
                    val_mode=str(cfg.input.val_mode),
                    patch_size=tuple(cfg.input.patch_size),
                    stride_ratio=float(cfg.input.val_stride_ratio),
                    compute_cldice=bool(_cfg_get(cfg.metrics, "compute_cldice", False)),
                    compute_hd95=bool(_cfg_get(cfg.metrics, "compute_hd95", False)),
                    hd95_empty_value=float(_cfg_get(cfg.metrics, "hd95_empty_value", 1000.0)),
                    composite_weights=weights,
                )
                merged.update({f"val_{k}": v for k, v in val_metrics.items()})
                score = float(val_metrics.get(selection_metric, val_metrics.get("nonempty_dice_mean_no_bg", -1.0)))
                if score > best_metric:
                    best_metric = score
                    epochs_since_improvement = 0
                    save_checkpoint(out_dir / "best.pth", model, optimizer, scheduler, scaler, epoch, best_metric, cfg)
                elif early_stop_patience > 0:
                    epochs_since_improvement += eval_every
                    if epochs_since_improvement >= early_stop_patience:
                        stop_training = True
                print(
                    f"Epoch [{epoch}/{epochs}] train_loss={train_metrics.get('loss_total', 0.0):.4f} "
                    f"val_nonempty_dice={val_metrics.get('nonempty_dice_mean_no_bg', float('nan')):.4f} "
                    f"val_nonempty_iou={val_metrics.get('nonempty_iou_mean_no_bg', float('nan')):.4f} "
                    f"score={score:.4f} best={best_metric:.4f}"
                )
            else:
                print(f"Epoch [{epoch}/{epochs}] train_loss={train_metrics.get('loss_total', 0.0):.4f} best={best_metric:.4f}")

            logger.log(epoch, merged)
            if scheduler is not None:
                scheduler.step()
            if epoch % save_every == 0:
                save_checkpoint(out_dir / "latest.pth", model, optimizer, scheduler, scaler, epoch, best_metric, cfg)
            if stop_training:
                print(
                    f"Early stopping at epoch {epoch}: "
                    f"no validation improvement for {epochs_since_improvement} epochs"
                )
                break
    finally:
        save_checkpoint(out_dir / "latest.pth", model, optimizer, scheduler, scaler, epoch if "epoch" in locals() else 0, best_metric, cfg)

    best_path = out_dir / "best.pth"
    if best_path.exists():
        load_checkpoint(best_path, model=model, map_location=device.type)
    final_metrics = validate(
        model=model,
        loader=val_loader,
        device=device,
        num_classes=int(cfg.dataset.num_classes),
        class_names=list(cfg.dataset.class_names),
        val_mode=str(cfg.input.val_mode),
        patch_size=tuple(cfg.input.patch_size),
        stride_ratio=float(cfg.input.val_stride_ratio),
        compute_cldice=bool(_cfg_get(cfg.metrics, "final_compute_cldice", True)),
        compute_hd95=bool(_cfg_get(cfg.metrics, "final_compute_hd95", True)),
        hd95_empty_value=float(_cfg_get(cfg.metrics, "hd95_empty_value", 1000.0)),
        composite_weights=weights,
    )
    final_metrics["best_metric"] = float(best_metric)
    final_metrics["fold"] = int(fold)
    final_metrics["checkpoint"] = str(best_path if best_path.exists() else out_dir / "latest.pth")
    for name in ("final_val_summary.json", "final_test_summary.json"):
        with (out_dir / name).open("w", encoding="utf-8") as f:
            json.dump(final_metrics, f, indent=2, ensure_ascii=False)
    print(f"[Done] Saved final summary to {out_dir / 'final_val_summary.json'}")


if __name__ == "__main__":
    main()

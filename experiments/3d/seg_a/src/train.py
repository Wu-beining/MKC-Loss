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

from src.datasets.seg_a_dataset import SegADataset3D
from src.datasets.split import discover_seg_a_pairs, load_cv_split
from src.engine.train_one_epoch import train_one_epoch
from src.engine.validate import validate
from src.losses.factory import build_loss
from src.models import build_model
from src.test import evaluate_checkpoint
from src.utils.checkpoint import load_checkpoint, save_checkpoint
from src.utils.config import load_config
from src.utils.logger import ExperimentLogger
from src.utils.mask_map import MaskMapper, inspect_mask_values
from src.utils.mkc_cache_3d import default_cache_dir
from src.utils.seed import set_seed
from src.utils.selection import get_selection_config, is_better_candidate


def _enable_live_logging() -> None:
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is None or not hasattr(stream, "reconfigure"):
            continue
        try:
            stream.reconfigure(line_buffering=True, write_through=True)
        except TypeError:
            stream.reconfigure(line_buffering=True)


def _log(message: str) -> None:
    print(message, flush=True)


def _resolve_path(path_like: str | Path) -> Path:
    path = Path(path_like)
    if path.is_absolute():
        return path
    return ROOT / path


def _resolved_exp_name(exp_name: str, fold: int) -> str:
    suffix = f"_fold{fold}"
    return exp_name if exp_name.endswith(suffix) else f"{exp_name}{suffix}"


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


def _balanced_val_subset(val_ids, pairs, max_cases: int):
    if max_cases <= 0 or len(val_ids) <= max_cases:
        return val_ids
    source_by_id = {item["case_id"]: item.get("source", "") for item in pairs}
    by_source = {}
    for case_id in val_ids:
        by_source.setdefault(source_by_id.get(case_id, ""), []).append(case_id)

    selected = []
    sources = sorted(by_source)
    while len(selected) < max_cases and any(by_source.values()):
        for source in sources:
            if by_source[source] and len(selected) < max_cases:
                selected.append(by_source[source].pop(0))
    return selected


def build_optimizer(cfg_train, model: torch.nn.Module):
    opt_name = str(cfg_train.optimizer).lower()
    lr = float(cfg_train.lr)
    wd = float(cfg_train.weight_decay)

    if opt_name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    if opt_name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    raise ValueError(f"Unsupported optimizer: {cfg_train.optimizer}")


def build_scheduler(cfg_train, optimizer):
    sch = str(cfg_train.scheduler).lower()
    if sch == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(cfg_train.epochs))
    if sch in {"none", "null", ""}:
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
    t = (epoch - warmup_epochs) / float(ramp_epochs)
    t = max(0.0, min(1.0, t))
    return 0.5 - 0.5 * math.cos(math.pi * t)


def _mkc_calibration_stats(train_metrics, mkc_module, target_ratio: float = 0.10):
    eps = 1e-8
    loss_dice = float(train_metrics.get("loss_dice", 0.0))
    loss_ce = float(train_metrics.get("loss_ce", 0.0))
    loss_sacmc = float(train_metrics.get("loss_sacmc", 0.0))
    loss_otgc = float(train_metrics.get("loss_otgc", 0.0))

    base_loss = float(getattr(mkc_module, "w_dice", 1.0)) * loss_dice + float(getattr(mkc_module, "alpha", 1.0)) * loss_ce

    return {
        "mkc_base_loss": base_loss,
        "mkc_sacmc_to_base": loss_sacmc / max(base_loss, eps),
        "mkc_otgc_to_base": loss_otgc / max(base_loss, eps),
        "mkc_sacmc_weighted_to_base": float(getattr(mkc_module, "gamma", 0.0)) * loss_sacmc / max(base_loss, eps),
        "mkc_otgc_weighted_to_base": float(getattr(mkc_module, "beta", 0.0)) * loss_otgc / max(base_loss, eps),
        "mkc_reco_gamma_r0p1": target_ratio * base_loss / max(loss_sacmc, eps),
        "mkc_reco_beta_r0p1": target_ratio * base_loss / max(loss_otgc, eps),
    }


def _configure_cpu_threads(cfg_train) -> None:
    num_threads = int(getattr(cfg_train, "torch_num_threads", 2))
    if num_threads > 0:
        torch.set_num_threads(num_threads)
        try:
            torch.set_num_interop_threads(max(1, min(2, num_threads)))
        except RuntimeError:
            pass
        _log(f"[Startup] Torch CPU threads: {torch.get_num_threads()}")


def main() -> None:
    _enable_live_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--fold", type=int, default=None)
    args = parser.parse_args()

    _log(f"[Startup] Loading config from {args.config}")
    cfg = load_config(args.config)
    _configure_cpu_threads(cfg.train)
    fold = int(args.fold if args.fold is not None else getattr(cfg.dataset, "fold", 0))
    cfg.dataset.fold = fold
    cfg.log.exp_name = _resolved_exp_name(str(cfg.log.exp_name), fold)

    _log(f"[Startup] Preparing fold {fold} with seed base {int(cfg.dataset.seed)}")
    set_seed(int(cfg.dataset.seed) + fold)

    out_dir = _resolve_path(cfg.log.out_dir) / cfg.log.exp_name
    out_dir.mkdir(parents=True, exist_ok=True)

    with (out_dir / "used_config.json").open("w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _log(f"[Startup] Using device: {device}")

    selection_metric, composite_weights = get_selection_config(cfg)
    _log(f"[Startup] Validation selection metric: {selection_metric}")
    _log(f"[Startup] Composite weights: {composite_weights}")

    mkc_cache_dir = None
    if str(cfg.loss.name).lower() == "mkc":
        sigma = float(getattr(cfg.loss, "mkc_ctm_smooth_sigma", 1.0))
        mkc_cache_dir = str(getattr(cfg.loss, "mkc_cache_dir", "") or default_cache_dir(ROOT, sigma))
        mkc_cache_dir = str(_resolve_path(mkc_cache_dir))
        _log("[Startup] MKC GT cache: enabled for training patches")
        _log(f"[Startup] MKC GT cache dir: {mkc_cache_dir}")

    _log("[Data] Discovering paired SEG_A cases...")
    data_root = _resolve_path(cfg.dataset.root)
    split_json = _resolve_path(cfg.dataset.split_json)
    pairs = discover_seg_a_pairs(
        data_root=data_root,
        subsets=list(getattr(cfg.dataset, "subsets", [])) or None,
    )
    _log(f"[Data] Found {len(pairs)} paired cases")

    _log(f"[Data] Loading CV split from {split_json}")
    train_ids, val_ids, test_ids = load_cv_split(split_json=split_json, fold=fold)
    _log(f"[Data] Dataset split fold {fold} -> train: {len(train_ids)}, val: {len(val_ids)}, test: {len(test_ids)}")
    train_val_max_cases = int(getattr(cfg.dataset, "train_val_max_cases", 0))
    train_val_ids = val_ids
    if train_val_max_cases > 0 and len(val_ids) > train_val_max_cases:
        train_val_ids = _balanced_val_subset(val_ids, pairs, train_val_max_cases)
        _log(
            f"[Data] Training-time validation uses fixed subset: "
            f"{len(train_val_ids)}/{len(val_ids)} val cases"
        )

    allowed_vals = [int(v) for v in cfg.dataset.mask_values]
    skip_mask_value_scan = bool(getattr(cfg.dataset, "skip_mask_value_scan", False))
    if skip_mask_value_scan:
        found_vals = allowed_vals[:]
        _log(f"[Data] Mask value scan skipped by config. Using declared values: {found_vals}")
    else:
        _log("[Data] Scanning mask values across all paired labels...")
        mask_paths = [Path(item["mask"]) for item in pairs]
        found_vals = inspect_mask_values(mask_paths)
        _log(f"[Data] Mask unique values found: {found_vals}")
        unknown = [value for value in found_vals if value not in allowed_vals]
        if unknown:
            raise RuntimeError(f"Unknown mask values: {unknown}, allowed: {allowed_vals}")

    positive_vals = [int(v) for v in getattr(cfg.dataset, "positive_values", [])]
    mapper = MaskMapper(allowed_vals, positive_values=positive_vals)
    clip_range = _get_clip_range(cfg.preprocess)

    _log("[Data] Building train/val datasets...")
    cache_cases_train = bool(getattr(cfg.dataset, "cache_cases_train", False))
    cache_cases_val = bool(getattr(cfg.dataset, "cache_cases_val", False))
    _log(f"[Data] Case cache policy -> train: {cache_cases_train}, val: {cache_cases_val}")

    train_ds = SegADataset3D(
        pairs=pairs,
        case_ids=train_ids,
        mask_mapper=mapper,
        mode="train",
        patch_size=tuple(cfg.input.patch_size),
        train_samples_per_volume=int(cfg.input.train_samples_per_volume),
        foreground_sample_prob=float(cfg.input.foreground_sample_prob),
        intensity_clip=clip_range,
        use_zscore=bool(cfg.preprocess.zscore),
        clip_mode=str(_cfg_get(cfg.preprocess, "clip_mode", "percentile")),
        percentile_clip=tuple(_cfg_get(cfg.preprocess, "percentile_clip", [0.5, 99.5])),
        target_spacing=tuple(_cfg_get(cfg.preprocess, "target_spacing", [])) or None,
        resample_mode_image=str(_cfg_get(cfg.preprocess, "resample_mode_image", "linear")),
        enable_mkc_cache=str(cfg.loss.name).lower() == "mkc",
        mkc_ctm_smooth_sigma=float(getattr(cfg.loss, "mkc_ctm_smooth_sigma", 1.0)),
        cache_cases=cache_cases_train,
        mkc_cache_dir=mkc_cache_dir,
    )
    val_ds = SegADataset3D(
        pairs=pairs,
        case_ids=train_val_ids,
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
        cache_cases=cache_cases_val,
        enable_mkc_cache=False,
    )
    _log(f"[Data] Dataset objects ready -> train samples: {len(train_ds)}, val volumes: {len(val_ds)}")

    _log("[Data] Building dataloaders...")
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
    _log(
        f"[Data] Dataloaders ready -> batch_size={int(cfg.train.batch_size)}, "
        f"num_workers={int(cfg.train.num_workers)}"
    )

    _log("[Model] Building model, loss, optimizer, scheduler...")
    model = build_model(cfg.model).to(device)
    criterion = build_loss(cfg.loss, num_classes=int(cfg.dataset.num_classes))
    mkc_module = _get_mkc_module(criterion)
    target_gamma = float(getattr(cfg.loss, "gamma", 0.0))
    target_beta = float(getattr(cfg.loss, "beta", 0.0))
    mkc_warmup_epochs = int(getattr(cfg.train, "mkc_warmup_epochs", 15))
    mkc_ramp_epochs = int(getattr(cfg.train, "mkc_ramp_epochs", 45))
    optimizer = build_optimizer(cfg.train, model)
    scheduler = build_scheduler(cfg.train, optimizer)

    amp_enabled = bool(cfg.train.amp) and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    _log("[Model] Model stack ready")

    start_epoch = 1
    best_metric = float("-inf")
    best_metrics = None

    if args.resume:
        resume_path = Path(args.resume)
        if resume_path.exists():
            _log(f"[Resume] Loading checkpoint from {resume_path}")
            ckpt = load_checkpoint(
                resume_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                map_location=device.type,
            )
            start_epoch = int(ckpt.get("epoch", 0)) + 1
            best_metric = float(ckpt.get("best_metric", float("-inf")))
            _log(f"[Resume] Resumed from {resume_path}, start_epoch={start_epoch}, best_metric={best_metric:.4f}")

    logger = ExperimentLogger(
        out_dir=out_dir,
        use_tensorboard=bool(cfg.log.use_tensorboard),
        use_csv=bool(cfg.log.csv_log),
    )

    epochs = int(cfg.train.epochs)
    eval_every = int(cfg.train.eval_every)
    save_every = int(cfg.train.save_every)
    _log(f"[Train] Starting training loop: epochs={epochs}, eval_every={eval_every}, save_every={save_every}")

    try:
        for epoch in range(start_epoch, epochs + 1):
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

            merged = {f"train_{key}": value for key, value in train_metrics.items()}
            if mkc_module is not None:
                merged["mkc_gamma"] = float(mkc_module.gamma)
                merged["mkc_beta"] = float(mkc_module.beta)
                merged.update(_mkc_calibration_stats(train_metrics, mkc_module))

            if epoch % eval_every == 0:
                val_metrics = validate(
                    model=model,
                    loader=val_loader,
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
                merged.update({f"val_{key}": value for key, value in val_metrics.items()})

                if is_better_candidate(val_metrics, best_metrics):
                    best_metrics = dict(val_metrics)
                    best_metric = float(val_metrics["composite_score"])
                    save_checkpoint(
                        path=out_dir / "best.pth",
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        scaler=scaler,
                        epoch=epoch,
                        best_metric=best_metric,
                        config=cfg,
                    )

            if scheduler is not None:
                scheduler.step()

            if epoch % save_every == 0:
                save_checkpoint(
                    path=out_dir / "latest.pth",
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    epoch=epoch,
                    best_metric=best_metric,
                    config=cfg,
                )

            logger.log(epoch=epoch, metrics=merged)

            if "val_composite_score" in merged:
                val_status = (
                    f"val_composite={merged['val_composite_score']:.4f} "
                    f"val_dice_no_bg={merged.get('val_dice_mean_no_bg', 0.0):.4f}"
                )
            else:
                val_status = f"val=not_eval(next@{eval_every})"
            best_status = f"{best_metric:.4f}" if math.isfinite(best_metric) else "pending"
            _log(
                f"Epoch [{epoch}/{epochs}] "
                f"train_loss={merged.get('train_loss_total', 0.0):.4f} "
                f"{val_status} "
                f"best={best_status}"
            )

    finally:
        logger.close()

    best_ckpt = out_dir / "best.pth"
    final_ckpt = best_ckpt if best_ckpt.exists() else (out_dir / "latest.pth")

    final_eval_split = str(getattr(cfg.dataset, "final_eval_split", "val")).lower()
    if final_eval_split not in {"train", "val", "test"}:
        raise ValueError(f"Unsupported dataset.final_eval_split: {final_eval_split}")

    cfg.metrics.compute_cldice = bool(getattr(cfg.metrics, "final_compute_cldice", getattr(cfg.metrics, "compute_cldice", True)))
    cfg.metrics.compute_hd95 = bool(getattr(cfg.metrics, "final_compute_hd95", getattr(cfg.metrics, "compute_hd95", True)))
    final_metrics = evaluate_checkpoint(cfg, ckpt_path=final_ckpt, split=final_eval_split, fold=fold)
    final_metrics["fold"] = int(fold)
    final_metrics["selection_metric"] = selection_metric
    with (out_dir / f"final_{final_eval_split}_summary.json").open("w", encoding="utf-8") as f:
        json.dump(final_metrics, f, indent=2, ensure_ascii=False)

    _log(f"Final {final_eval_split} metrics:")
    _log(json.dumps(final_metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.datasets.seg_a_dataset import load_nrrd_label
from src.datasets.split import discover_seg_a_pairs, load_cv_split
from src.utils.config import load_config
from src.utils.mask_map import MaskMapper
from src.utils.mkc_cache_3d import build_mkc_supervision, cache_file_path, default_cache_dir, save_mkc_cache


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


def _cfg_get(cfg_obj, key: str, default):
    try:
        return getattr(cfg_obj, key)
    except AttributeError:
        return default


def _resample_mask_if_needed(mask_np, spacing, target_spacing):
    if not target_spacing:
        return mask_np
    if len(spacing) != 3 or any(float(v) <= 0 for v in spacing):
        return mask_np

    d, h, w = [int(v) for v in mask_np.shape]
    td, th, tw = [float(v) for v in target_spacing]
    sd, sh, sw = [float(v) for v in spacing]
    out_size = (
        max(1, int(round(d * sd / td))),
        max(1, int(round(h * sh / th))),
        max(1, int(round(w * sw / tw))),
    )
    if out_size == (d, h, w):
        return mask_np
    y = torch.from_numpy(mask_np).unsqueeze(0).unsqueeze(0).float()
    y = torch.nn.functional.interpolate(y, size=out_size, mode="nearest")
    return y.squeeze(0).squeeze(0).numpy().astype(mask_np.dtype, copy=False)


def select_pairs(cfg, split: str, fold: int):
    pairs = discover_seg_a_pairs(
        data_root=_resolve_path(cfg.dataset.root),
        subsets=list(getattr(cfg.dataset, "subsets", [])) or None,
    )
    if split == "all":
        return pairs

    train_ids, val_ids, test_ids = load_cv_split(
        split_json=_resolve_path(cfg.dataset.split_json),
        fold=fold,
    )
    if split == "train":
        keep = set(train_ids)
    elif split == "val":
        keep = set(val_ids)
    else:
        keep = set(test_ids)
    return [pair for pair in pairs if pair["case_id"] in keep]


def main() -> None:
    _enable_live_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--split", type=str, default="all", choices=["all", "train", "val", "test"])
    parser.add_argument("--out_dir", type=str, default="")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max_cases", type=int, default=0)
    args = parser.parse_args()

    cfg = load_config(args.config)
    mapper = MaskMapper(
        list(cfg.dataset.mask_values),
        positive_values=[int(v) for v in getattr(cfg.dataset, "positive_values", [])],
    )
    sigma = float(getattr(cfg.loss, "mkc_ctm_smooth_sigma", 1.0))

    if args.out_dir:
        out_dir = _resolve_path(args.out_dir)
    elif getattr(cfg.loss, "mkc_cache_dir", ""):
        out_dir = _resolve_path(cfg.loss.mkc_cache_dir)
    else:
        out_dir = default_cache_dir(ROOT, sigma)
    out_dir.mkdir(parents=True, exist_ok=True)

    _log("[Cache] Discovering SEG_A pairs for MKC cache generation...")
    pairs = select_pairs(cfg, split=args.split, fold=int(args.fold))
    if int(args.max_cases) > 0:
        pairs = pairs[: int(args.max_cases)]
    _log(f"[Cache] Precomputing MKC cache for {len(pairs)} cases -> {out_dir}")

    manifest = {
        "config": args.config,
        "fold": int(args.fold),
        "split": args.split,
        "source_label_root": str(_resolve_path(cfg.dataset.root)),
        "ctm_smooth_sigma": sigma,
        "num_classes": int(cfg.dataset.num_classes),
        "ignore_background": bool(getattr(cfg.loss, "ignore_background", True)),
        "axis_order": "cache tensors are Z,Y,X",
        "cases": [],
    }

    for idx, pair in enumerate(pairs, 1):
        case_id = pair["case_id"]
        dst = cache_file_path(out_dir, case_id)
        if dst.exists() and not args.overwrite:
            _log(f"[{idx}/{len(pairs)}] skip {case_id} (exists)")
            manifest["cases"].append(case_id)
            continue

        mask_np, spacing = load_nrrd_label(pair["mask"])
        mask_np = _resample_mask_if_needed(
            mask_np,
            spacing=spacing,
            target_spacing=tuple(_cfg_get(cfg.preprocess, "target_spacing", [])) or None,
        )
        mask_np = mapper.map_mask(mask_np)
        mkc_cache = build_mkc_supervision(
            mask_np=mask_np,
            num_classes=int(cfg.dataset.num_classes),
            ignore_background=bool(getattr(cfg.loss, "ignore_background", True)),
            ctm_smooth_sigma=sigma,
        )
        save_mkc_cache(
            dst,
            mkc_cache,
            case_id=case_id,
            ctm_smooth_sigma=sigma,
            num_classes=int(cfg.dataset.num_classes),
            ignore_background=bool(getattr(cfg.loss, "ignore_background", True)),
        )
        _log(f"[{idx}/{len(pairs)}] wrote {case_id} -> {dst.name}")
        manifest["cases"].append(case_id)

    manifest_path = out_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    _log(f"Manifest saved to {manifest_path}")


if __name__ == "__main__":
    main()

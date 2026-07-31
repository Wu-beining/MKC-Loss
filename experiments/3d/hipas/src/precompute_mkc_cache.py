from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.datasets.io_nifti import load_nifti_label
from src.datasets.split import create_or_load_split, discover_pairs_nnunet_single
from src.utils.config import load_config
from src.utils.mask_map import MaskMapper
from src.utils.mkc_cache_3d import build_mkc_supervision, cache_file_path, default_cache_dir, save_mkc_cache


def select_pairs(cfg, split: str):
    pairs = discover_pairs_nnunet_single(Path(cfg.dataset.root))
    if split == 'all':
        return pairs

    case_ids = [p['case_id'] for p in pairs]
    train_ids, val_ids = create_or_load_split(
        split_json=Path(cfg.dataset.split_json),
        case_ids=case_ids,
        split_ratio=float(cfg.dataset.split_ratio),
        seed=int(cfg.dataset.seed),
    )
    keep = set(train_ids if split == 'train' else val_ids)
    return [p for p in pairs if p['case_id'] in keep]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--split', type=str, default='all', choices=['all', 'train', 'val'])
    parser.add_argument('--out_dir', type=str, default='')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()

    cfg = load_config(args.config)
    mapper = MaskMapper(list(cfg.dataset.mask_values))
    sigma = float(getattr(cfg.loss, 'mkc_ctm_smooth_sigma', 1.0))

    if args.out_dir:
        out_dir = Path(args.out_dir)
    else:
        out_dir = default_cache_dir(ROOT, sigma)
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = select_pairs(cfg, split=args.split)
    print(f'Precomputing MKC cache for {len(pairs)} cases -> {out_dir}')

    manifest = {
        'config': args.config,
        'split': args.split,
        'ctm_smooth_sigma': sigma,
        'num_classes': int(cfg.dataset.num_classes),
        'ignore_background': bool(getattr(cfg.loss, 'ignore_background', True)),
        'cases': [],
    }

    for idx, pair in enumerate(pairs, 1):
        case_id = pair['case_id']
        dst = cache_file_path(out_dir, case_id)
        if dst.exists() and not args.overwrite:
            print(f'[{idx}/{len(pairs)}] skip {case_id} (exists)')
            manifest['cases'].append(case_id)
            continue

        mask_np, _, _ = load_nifti_label(pair['mask'])
        mask_np = mapper.map_mask(mask_np.astype('int16'))
        mkc_cache = build_mkc_supervision(
            mask_np=mask_np,
            num_classes=int(cfg.dataset.num_classes),
            ignore_background=bool(getattr(cfg.loss, 'ignore_background', True)),
            ctm_smooth_sigma=sigma,
        )
        save_mkc_cache(
            dst,
            mkc_cache,
            case_id=case_id,
            ctm_smooth_sigma=sigma,
            num_classes=int(cfg.dataset.num_classes),
            ignore_background=bool(getattr(cfg.loss, 'ignore_background', True)),
        )
        print(f'[{idx}/{len(pairs)}] wrote {case_id} -> {dst.name}')
        manifest['cases'].append(case_id)

    manifest_path = out_dir / 'manifest.json'
    with manifest_path.open('w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f'Manifest saved to {manifest_path}')


if __name__ == '__main__':
    main()

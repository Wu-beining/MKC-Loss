from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

try:
    from skimage.morphology import skeletonize_3d as _skeletonize_3d
except ImportError:  # pragma: no cover
    from skimage.morphology import skeletonize as _skeletonize_3d


def build_single_class_skeleton_ctm(mask_np: np.ndarray, ctm_smooth_sigma: float) -> Tuple[np.ndarray, np.ndarray]:
    mask_bool = mask_np.astype(bool)
    skel = np.zeros(mask_np.shape, dtype=np.float32)
    ctm = np.zeros(mask_np.shape, dtype=np.float32)

    if not np.any(mask_bool):
        return skel, ctm

    skel = _skeletonize_3d(mask_bool).astype(np.float32)
    ctm = mask_bool.astype(np.float32)
    if ctm_smooth_sigma > 0:
        ctm = gaussian_filter(ctm, sigma=ctm_smooth_sigma)
    ctm = ctm * mask_bool.astype(np.float32)
    return skel, ctm


def build_mkc_supervision(
    mask_np: np.ndarray,
    num_classes: int,
    ignore_background: bool = True,
    ctm_smooth_sigma: float = 1.0,
) -> Dict[str, torch.Tensor]:
    class_indices: List[int] = list(range(int(num_classes)))
    if ignore_background and num_classes > 1:
        class_indices = class_indices[1:]

    if not class_indices:
        shape = (0,) + tuple(mask_np.shape)
        return {
            'skeleton': torch.zeros(shape, dtype=torch.float32),
            'ctm': torch.zeros(shape, dtype=torch.float32),
        }

    skeletons = []
    ctms = []
    for cls_idx in class_indices:
        skel, ctm = build_single_class_skeleton_ctm(mask_np == cls_idx, ctm_smooth_sigma=ctm_smooth_sigma)
        skeletons.append(torch.from_numpy(skel))
        ctms.append(torch.from_numpy(ctm))

    return {
        'skeleton': torch.stack(skeletons, dim=0).float(),
        'ctm': torch.stack(ctms, dim=0).float(),
    }


def normalize_cache_dir_name(ctm_smooth_sigma: float) -> str:
    return f"sigma_{ctm_smooth_sigma:.2f}".replace('.', 'p')


def default_cache_dir(project_root: Path, ctm_smooth_sigma: float) -> Path:
    return project_root / 'data' / 'mkc_cache' / normalize_cache_dir_name(ctm_smooth_sigma)


def cache_file_path(cache_dir: Path, case_id: str) -> Path:
    return cache_dir / f'{case_id}.pt'


def save_mkc_cache(
    cache_path: Path,
    mkc_cache: Dict[str, torch.Tensor],
    *,
    case_id: str,
    ctm_smooth_sigma: float,
    num_classes: int,
    ignore_background: bool,
) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    skeleton = (mkc_cache['skeleton'].cpu() > 0).to(torch.uint8)
    ctm = mkc_cache['ctm'].cpu().clamp(0.0, 1.0)
    ctm_q = (ctm * 255.0).round().to(torch.uint8)
    payload = {
        'cache_format': 'quantized_uint8_v1',
        'case_id': case_id,
        'ctm_smooth_sigma': float(ctm_smooth_sigma),
        'num_classes': int(num_classes),
        'ignore_background': bool(ignore_background),
        'ctm_quantization': 'uint8_0_255',
        'skeleton': skeleton,
        'ctm': ctm_q,
    }
    torch.save(payload, cache_path)


def load_mkc_cache(cache_path: Path) -> Dict[str, torch.Tensor]:
    payload = torch.load(cache_path, map_location='cpu', weights_only=False)
    skeleton = payload['skeleton']
    ctm = payload['ctm']
    if payload.get('ctm_quantization') == 'uint8_0_255':
        ctm = ctm.float() / 255.0
    else:
        ctm = ctm.float()
    return {
        'skeleton': skeleton.float(),
        'ctm': ctm,
    }

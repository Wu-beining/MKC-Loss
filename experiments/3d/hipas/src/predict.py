from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.datasets.io_nifti import load_nifti, save_nifti
from src.engine.infer_sliding_window import sliding_window_predict_3d
from src.models import build_model
from src.utils.checkpoint import load_checkpoint
from src.utils.config import load_config
from src.utils.preprocess_ct import preprocess_ct


def iter_input_images(input_dir: Path):
    for p in sorted(input_dir.iterdir()):
        if p.is_file() and p.name.endswith("_0000.nii.gz"):
            yield p


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--input_dir", type=str, required=True)
    parser.add_argument("--save_dir", type=str, required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        raise FileNotFoundError(f"Input dir not found: {input_dir}")

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg.model).to(device)
    load_checkpoint(ckpt_path, model=model, map_location=device.type)
    model.eval()

    hu_clip = tuple(cfg.preprocess.hu_clip)
    use_zscore = bool(cfg.preprocess.zscore)

    with torch.no_grad():
        for img_path in iter_input_images(input_dir):
            arr, affine, header = load_nifti(img_path)
            arr = preprocess_ct(arr, hu_clip=hu_clip, use_zscore=use_zscore)

            x = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).float().to(device)
            logits = sliding_window_predict_3d(
                model=model,
                image=x,
                patch_size=tuple(cfg.input.patch_size),
                overlap=float(cfg.input.sw_overlap),
            )
            pred = torch.argmax(logits, dim=1)[0].cpu().numpy().astype(np.uint8)

            case_id = img_path.name.replace("_0000.nii.gz", "")
            out_path = save_dir / f"{case_id}_pred.nii.gz"
            save_nifti(out_path, pred, affine=affine, header=header)
            print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()

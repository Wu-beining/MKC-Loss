from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.engine.infer import sliding_window_predict
from src.models import build_model
from src.utils.checkpoint import load_checkpoint
from src.utils.config import load_config

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


COLORS = np.array(
    [
        [0, 0, 0],      # bg
        [255, 80, 80],  # artery
        [80, 255, 120], # vein
    ],
    dtype=np.uint8,
)


def load_gray_tensor(path: Path) -> torch.Tensor:
    arr = np.array(Image.open(path).convert("L"), dtype=np.float32) / 255.0
    x = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
    return x


def save_overlay(gray: np.ndarray, pred_idx: np.ndarray, out_path: Path) -> None:
    color_mask = COLORS[pred_idx]
    gray_3 = np.stack([gray, gray, gray], axis=-1)
    blend = (0.55 * gray_3 + 0.45 * color_mask).astype(np.uint8)
    Image.fromarray(blend).save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--input", type=str, required=True, help="Input image directory")
    parser.add_argument("--save_dir", type=str, required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    in_dir = Path(args.input)
    if not in_dir.exists():
        raise FileNotFoundError(f"Input dir not found: {in_dir}")

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model(
        in_channels=int(cfg.input.in_channels),
        num_classes=int(cfg.dataset.num_classes),
    ).to(device)
    load_checkpoint(ckpt_path, model=model, map_location=device.type)
    model.eval()

    files = sorted([p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS])
    if not files:
        raise RuntimeError(f"No images found in {in_dir}")

    with torch.no_grad():
        for p in tqdm(files, desc="Predict"):
            x = load_gray_tensor(p).to(device)
            logits = sliding_window_predict(
                model=model,
                image=x,
                patch_size=tuple(cfg.input.patch_size),
                stride_ratio=float(cfg.input.val_stride_ratio),
            )
            pred = torch.argmax(logits, dim=1)[0].cpu().numpy().astype(np.uint8)

            idx_path = save_dir / f"{p.stem}_pred_idx.png"
            Image.fromarray(pred, mode="L").save(idx_path)

            gray = (x[0, 0].cpu().numpy() * 255.0).astype(np.uint8)
            overlay_path = save_dir / f"{p.stem}_overlay.png"
            save_overlay(gray=gray, pred_idx=pred, out_path=overlay_path)

    print(f"Prediction done. Saved to: {save_dir}")


if __name__ == "__main__":
    main()

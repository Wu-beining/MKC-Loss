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

IMG_EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}


def load_image(path: Path, in_channels: int) -> torch.Tensor:
    if in_channels == 1:
        arr = np.array(Image.open(path).convert('L'), dtype=np.float32) / 255.0
        return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
    arr = np.array(Image.open(path).convert('RGB'), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def save_overlay(orig_rgb: np.ndarray, pred_bin: np.ndarray, out_path: Path) -> None:
    color = np.zeros_like(orig_rgb)
    color[..., 1] = 255
    alpha = (pred_bin > 0).astype(np.float32)[..., None]
    overlay = (orig_rgb * (1.0 - 0.45 * alpha) + color * (0.45 * alpha)).astype(np.uint8)
    Image.fromarray(overlay).save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--input_dir', type=str, required=True)
    parser.add_argument('--save_dir', type=str, required=True)
    parser.add_argument('--mask_255', action='store_true', help='save mask as 0/255 instead of 0/1')
    args = parser.parse_args()

    cfg = load_config(args.config)
    in_channels = int(cfg.input.in_channels)

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        raise FileNotFoundError(f'Checkpoint not found: {ckpt_path}')

    in_dir = Path(args.input_dir)
    if not in_dir.exists():
        raise FileNotFoundError(f'Input dir not found: {in_dir}')

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_model(in_channels=in_channels, num_classes=int(cfg.dataset.num_classes)).to(device)
    load_checkpoint(ckpt_path, model=model, map_location=device.type)
    model.eval()

    files = sorted([p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS])
    if not files:
        raise RuntimeError(f'No images in {in_dir}')

    with torch.no_grad():
        for p in tqdm(files, desc='Predict'):
            x = load_image(p, in_channels=in_channels).to(device)
            if str(cfg.input.val_mode) == 'sliding_window':
                logits = sliding_window_predict(
                    model=model,
                    image=x,
                    patch_size=tuple(cfg.input.patch_size),
                    stride_ratio=float(cfg.input.val_stride_ratio),
                )
            else:
                logits = model(x)
            pred = torch.argmax(logits, dim=1)[0].cpu().numpy().astype(np.uint8)

            mask = pred * 255 if args.mask_255 else pred
            Image.fromarray(mask, mode='L').save(save_dir / f'{p.stem}_pred.png')

            orig_rgb = np.array(Image.open(p).convert('RGB'), dtype=np.uint8)
            save_overlay(orig_rgb, pred, save_dir / f'{p.stem}_overlay.png')

    print(f'Saved predictions to: {save_dir}')


if __name__ == '__main__':
    main()

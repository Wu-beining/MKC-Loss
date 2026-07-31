from __future__ import annotations

from typing import Any

from src.models.transunet import TransUNet
from src.models.unet import UNet


def _get(cfg: Any, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def build_model(in_channels: int, num_classes: int, base_ch: int = 32, cfg_model: Any = None):
    name = str(_get(cfg_model, "name", "unet")).lower()
    base_ch = int(_get(cfg_model, "base_ch", base_ch))

    if name in {"transunet", "trans_unet"}:
        image_size = _get(cfg_model, "image_size", (256, 256))
        return TransUNet(
            in_channels=in_channels,
            num_classes=num_classes,
            image_size=tuple(int(v) for v in image_size),
            base_ch=base_ch,
            transformer_layers=int(_get(cfg_model, "transformer_layers", 4)),
            transformer_heads=int(_get(cfg_model, "transformer_heads", 8)),
            mlp_ratio=float(_get(cfg_model, "mlp_ratio", 4.0)),
            dropout=float(_get(cfg_model, "dropout", 0.1)),
        )

    if name not in {"unet", "unet2d", "unet_2d"}:
        raise ValueError(f"Unsupported model.name={name!r}")
    return UNet(in_channels=in_channels, num_classes=num_classes, base_ch=base_ch)

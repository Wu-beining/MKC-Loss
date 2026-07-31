from src.models.transunet import TransUNet
from src.models.unet import UNet


def _cfg_get(cfg_model, key: str, default):
    if cfg_model is None:
        return default
    try:
        return getattr(cfg_model, key)
    except AttributeError:
        return default


def build_model(in_channels: int, num_classes: int, cfg_model=None):
    name = str(_cfg_get(cfg_model, 'name', 'unet')).lower()
    if name in {'transunet', 'trans_unet'}:
        image_size = tuple(int(v) for v in _cfg_get(cfg_model, 'image_size', [512, 512]))
        return TransUNet(
            in_channels=in_channels,
            num_classes=num_classes,
            image_size=image_size,
            base_ch=int(_cfg_get(cfg_model, 'base_ch', 24)),
            transformer_layers=int(_cfg_get(cfg_model, 'transformer_layers', 4)),
            transformer_heads=int(_cfg_get(cfg_model, 'transformer_heads', 8)),
            mlp_ratio=float(_cfg_get(cfg_model, 'mlp_ratio', 4.0)),
            dropout=float(_cfg_get(cfg_model, 'dropout', 0.1)),
        )
    return UNet(in_channels=in_channels, num_classes=num_classes)

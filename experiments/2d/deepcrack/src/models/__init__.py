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
    name = str(_cfg_get(cfg_model, "name", "unet")).lower()
    if name in {"transunet", "trans_unet"}:
        image_size = tuple(int(v) for v in _cfg_get(cfg_model, "image_size", [384, 544]))
        return TransUNet(
            in_channels=in_channels,
            num_classes=num_classes,
            image_size=image_size,
            base_ch=int(_cfg_get(cfg_model, "base_ch", 32)),
            transformer_layers=int(_cfg_get(cfg_model, "transformer_layers", 4)),
            transformer_heads=int(_cfg_get(cfg_model, "transformer_heads", 8)),
            mlp_ratio=float(_cfg_get(cfg_model, "mlp_ratio", 4.0)),
            dropout=float(_cfg_get(cfg_model, "dropout", 0.1)),
        )
    if name in {"segmenter_vit", "segmenter", "vit"}:
        from src.models.segmenter_vit import SegmenterViT

        image_size = tuple(int(v) for v in _cfg_get(cfg_model, "image_size", [384, 384]))
        pretrained_path = _cfg_get(cfg_model, "pretrained_path", None)
        if pretrained_path in {"", "none", "None"}:
            pretrained_path = None
        return SegmenterViT(
            in_channels=in_channels,
            num_classes=num_classes,
            image_size=image_size,
            patch_size=int(_cfg_get(cfg_model, "patch_size", 16)),
            d_model=int(_cfg_get(cfg_model, "d_model", 384)),
            n_layers=int(_cfg_get(cfg_model, "n_layers", 8)),
            n_heads=int(_cfg_get(cfg_model, "n_heads", 6)),
            dropout=float(_cfg_get(cfg_model, "dropout", 0.1)),
            drop_path_rate=float(_cfg_get(cfg_model, "drop_path_rate", 0.0)),
            decoder=str(_cfg_get(cfg_model, "decoder", "mask_transformer")),
            decoder_layers=int(_cfg_get(cfg_model, "decoder_layers", 2)),
            pretrained=bool(_cfg_get(cfg_model, "pretrained", False)),
            pretrained_model=str(_cfg_get(cfg_model, "pretrained_model", "vit_small_patch16_224.augreg_in1k")),
            pretrained_path=pretrained_path,
        )
    return UNet(in_channels=in_channels, num_classes=num_classes)

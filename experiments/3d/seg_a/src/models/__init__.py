from src.models.unet3d import UNet3D


def build_model(cfg_model):
    return UNet3D(
        in_channels=int(cfg_model.in_channels),
        num_classes=int(cfg_model.num_classes),
        base_ch=int(cfg_model.base_ch),
        depth=int(cfg_model.depth),
        norm=str(cfg_model.norm),
        dropout=float(cfg_model.dropout),
    )

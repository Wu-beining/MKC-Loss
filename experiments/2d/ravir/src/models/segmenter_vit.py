from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn


def _add_official_segmenter_to_path() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    official_root = repo_root / "comparsion_experiments" / "segmenter-official"
    if not official_root.exists():
        raise FileNotFoundError(f"Official Segmenter repo not found: {official_root}")
    if str(official_root) not in sys.path:
        sys.path.insert(0, str(official_root))


_add_official_segmenter_to_path()

from segm.model.decoder import DecoderLinear, MaskTransformer  # noqa: E402
from segm.model.segmenter import Segmenter  # noqa: E402
from segm.model.utils import resize_pos_embed  # noqa: E402
from segm.model.vit import VisionTransformer  # noqa: E402


def _extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ("model", "state_dict", "module"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                checkpoint = checkpoint[key]
                break
    return {k.replace("module.", "", 1): v for k, v in checkpoint.items()}


def _adapt_patch_embed_weight(weight: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if weight.shape == target.shape:
        return weight
    if weight.ndim != 4 or target.ndim != 4:
        return weight
    if weight.shape[0] != target.shape[0] or weight.shape[2:] != target.shape[2:]:
        return weight

    source_channels = weight.shape[1]
    target_channels = target.shape[1]
    if source_channels == 3 and target_channels == 1:
        # Equivalent to feeding a grayscale image repeated over RGB channels.
        return weight.sum(dim=1, keepdim=True)
    if target_channels == 3 and source_channels == 1:
        return weight.repeat(1, 3, 1, 1) / 3.0
    if source_channels != target_channels:
        return weight.mean(dim=1, keepdim=True).repeat(1, target_channels, 1, 1)
    return weight


def _load_timm_pretrained_encoder(
    encoder: VisionTransformer,
    model_name: str,
    checkpoint_path: str | None = None,
) -> None:
    if checkpoint_path:
        state_dict = _extract_state_dict(torch.load(checkpoint_path, map_location="cpu"))
        source = checkpoint_path
    else:
        try:
            import timm
        except ImportError as exc:  # pragma: no cover - dependency is expected in this env.
            raise ImportError("timm is required for SegmenterViT pretrained loading") from exc

        pretrained_model = timm.create_model(model_name, pretrained=True, num_classes=encoder.n_cls)
        state_dict = _extract_state_dict(pretrained_model.state_dict())
        source = model_name

    target_state = encoder.state_dict()
    filtered = {}
    skipped = []
    for key, value in state_dict.items():
        if key not in target_state:
            continue
        if key == "pos_embed" and value.shape != target_state[key].shape:
            value = resize_pos_embed(
                value,
                None,
                encoder.patch_embed.grid_size,
                1 + int(getattr(encoder, "distilled", False)),
            )
        if key == "patch_embed.proj.weight":
            value = _adapt_patch_embed_weight(value, target_state[key])
        if value.shape == target_state[key].shape:
            filtered[key] = value
        else:
            skipped.append((key, tuple(value.shape), tuple(target_state[key].shape)))

    incompatible = encoder.load_state_dict(filtered, strict=False)
    print(
        "[SegmenterViT] Loaded pretrained encoder "
        f"from {source}: {len(filtered)} tensors, "
        f"missing={len(incompatible.missing_keys)}, skipped={len(skipped)}"
    )


class SegmenterViT(nn.Module):
    """Thin wrapper around the official Segmenter ViT modules."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        image_size: tuple[int, int] = (256, 256),
        patch_size: int = 16,
        d_model: int = 192,
        n_layers: int = 6,
        n_heads: int = 3,
        dropout: float = 0.1,
        drop_path_rate: float = 0.0,
        decoder: str = "linear",
        decoder_layers: int = 2,
        pretrained: bool = False,
        pretrained_model: str = "vit_small_patch16_224.augreg_in1k",
        pretrained_path: str | None = None,
    ) -> None:
        super().__init__()
        encoder = VisionTransformer(
            image_size=image_size,
            patch_size=patch_size,
            n_layers=n_layers,
            d_model=d_model,
            d_ff=4 * d_model,
            n_heads=n_heads,
            n_cls=1000,
            dropout=dropout,
            drop_path_rate=drop_path_rate,
            distilled=False,
            channels=in_channels,
        )
        if pretrained:
            _load_timm_pretrained_encoder(
                encoder=encoder,
                model_name=pretrained_model,
                checkpoint_path=pretrained_path,
            )
        if decoder == "mask_transformer":
            seg_decoder = MaskTransformer(
                n_cls=num_classes,
                patch_size=patch_size,
                d_encoder=d_model,
                n_layers=decoder_layers,
                n_heads=max(1, d_model // 64),
                d_model=d_model,
                d_ff=4 * d_model,
                drop_path_rate=drop_path_rate,
                dropout=dropout,
            )
        else:
            seg_decoder = DecoderLinear(
                n_cls=num_classes,
                patch_size=patch_size,
                d_encoder=d_model,
            )
        self.net = Segmenter(encoder=encoder, decoder=seg_decoder, n_cls=num_classes)

    def forward(self, x):
        return self.net(x)

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn


def _norm_layer(norm: str, ch: int):
    norm = norm.lower()
    if norm == "batch":
        return nn.BatchNorm3d(ch)
    if norm == "instance":
        return nn.InstanceNorm3d(ch, affine=True)
    raise ValueError(f"Unsupported norm: {norm}")


class DoubleConv3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, norm: str = "instance", dropout: float = 0.0) -> None:
        super().__init__()
        layers: List[nn.Module] = [
            nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            _norm_layer(norm, out_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            _norm_layer(norm, out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout3d(p=float(dropout)))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Down3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, norm: str, dropout: float) -> None:
        super().__init__()
        self.pool = nn.MaxPool3d(2)
        self.conv = DoubleConv3D(in_ch, out_ch, norm=norm, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x))


class Up3D(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, norm: str, dropout: float) -> None:
        super().__init__()
        self.up = nn.ConvTranspose3d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv3D(in_ch // 2 + skip_ch, out_ch, norm=norm, dropout=dropout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)

        diff_d = skip.size(2) - x.size(2)
        diff_h = skip.size(3) - x.size(3)
        diff_w = skip.size(4) - x.size(4)
        x = nn.functional.pad(
            x,
            [
                diff_w // 2,
                diff_w - diff_w // 2,
                diff_h // 2,
                diff_h - diff_h // 2,
                diff_d // 2,
                diff_d - diff_d // 2,
            ],
        )

        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class UNet3D(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 3,
        base_ch: int = 32,
        depth: int = 5,
        norm: str = "instance",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if depth != 5:
            raise ValueError("This baseline UNet3D currently supports depth=5")

        chs = [base_ch, base_ch * 2, base_ch * 4, base_ch * 8, base_ch * 16]

        self.inc = DoubleConv3D(in_channels, chs[0], norm=norm, dropout=dropout)
        self.down1 = Down3D(chs[0], chs[1], norm=norm, dropout=dropout)
        self.down2 = Down3D(chs[1], chs[2], norm=norm, dropout=dropout)
        self.down3 = Down3D(chs[2], chs[3], norm=norm, dropout=dropout)
        self.down4 = Down3D(chs[3], chs[4], norm=norm, dropout=dropout)

        self.up1 = Up3D(chs[4], chs[3], chs[3], norm=norm, dropout=dropout)
        self.up2 = Up3D(chs[3], chs[2], chs[2], norm=norm, dropout=dropout)
        self.up3 = Up3D(chs[2], chs[1], chs[1], norm=norm, dropout=dropout)
        self.up4 = Up3D(chs[1], chs[0], chs[0], norm=norm, dropout=dropout)

        self.outc = nn.Conv3d(chs[0], num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x)

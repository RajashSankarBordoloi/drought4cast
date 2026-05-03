# models/encoder.py

"""
Spatial Encoder -- shared across timesteps.
Block 1: 20 -> 32, full resolution (skip1)
Block 2: 32 -> 64, stride-2 downsampling (skip2)

Each block now includes a Squeeze-and-Excitation (SE) channel attention
module that learns per-channel importance weights. This lets the model
amplify soil moisture channels and suppress less relevant features
without wasting conv capacity figuring out channel importance spatially.

Dropout2d after each block for regularization.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from typing import Tuple


class SqueezeExcitation(nn.Module):
    """
    Channel attention: GlobalAvgPool -> FC down -> ReLU -> FC up -> Sigmoid.
    Rescales each channel by a learned importance weight.

    For 32 channels with reduction=4: 32 -> 8 -> 32 = 512 parameters.
    """

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(channels // reduction, 4)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, H, W) -> (B, C, H, W) rescaled."""
        B, C, H, W = x.shape
        # Global average pool: (B, C, H, W) -> (B, C)
        s = x.mean(dim=(2, 3))
        # Channel weights: (B, C) -> (B, C, 1, 1)
        s = self.fc(s).unsqueeze(-1).unsqueeze(-1)
        return x * s


class DepthwiseSeparableBlock(nn.Module):
    """Depthwise conv -> pointwise conv -> GroupNorm -> GELU -> SE -> Dropout2d.

    dw_kernel=3 (default): 3×3 depthwise — mixes spatially adjacent pixels.
    dw_kernel=1           : 1×1 depthwise — zero spatial mixing; per-pixel channel
                            scaling only. Use for block1 to prevent the encoder from
                            blurring SEV hotspots with ND-majority neighbours before
                            the temporal module runs.
    """

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1,
                 groups_norm: int = 8, dropout: float = 0.1,
                 se_reduction: int = 4, dw_kernel: int = 3):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, dw_kernel, stride=stride,
                            padding=dw_kernel // 2, groups=in_ch, bias=False)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.norm = nn.GroupNorm(groups_norm, out_ch)
        self.act = nn.GELU()
        self.se = SqueezeExcitation(out_ch, reduction=se_reduction)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.norm(self.pw(self.dw(x))))
        x = self.se(x)       # channel attention after activation
        x = self.drop(x)
        return x


class SpatialEncoder(nn.Module):
    """
    Returns:
        feat   (B, 64, H', W') -- downsampled
        skip1  (B, 32, H,  W ) -- full-res for decoder
        skip2  (B, 64, H', W') -- post-block2 for decoder (multi-scale skip)
    """

    def __init__(self, in_ch: int = 20, mid_ch: int = 32,
                 out_ch: int = 64, groups: int = 8, dropout: float = 0.1,
                 block1_dw_kernel: int = 3):
        super().__init__()
        self.block1 = DepthwiseSeparableBlock(in_ch, mid_ch, stride=1,
                                               groups_norm=groups, dropout=dropout,
                                               se_reduction=4,
                                               dw_kernel=block1_dw_kernel)
        self.block2 = DepthwiseSeparableBlock(mid_ch, out_ch, stride=2,
                                               groups_norm=groups, dropout=dropout,
                                               se_reduction=4,
                                               dw_kernel=3)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """x: (B, 20, H, W) -> feat (B,64,H',W'), skip1 (B,32,H,W), skip2 (B,64,H',W')"""
        assert x.ndim == 4, f"Encoder expects 4-D, got {x.ndim}-D"
        skip1 = self.block1(x)       # (B, 32, H, W)  -- SE-weighted
        feat  = self.block2(skip1)   # (B, 64, H', W') -- SE-weighted
        skip2 = feat
        return feat, skip1, skip2
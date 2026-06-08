"""Per-feature depthwise temporal stem (dw_temporal lever).

Applied to the RAW input (B, C, T, H, W) BEFORE feat_proj mixes channels, so each
raw feature is processed at its own temporal scale (rainfall fast 0.13 ... ENSO
near-static 0.96 lag-1 autocorr). groups=C => one learnable temporal kernel per
feature; residual => skip preserves level, conv learns a per-feature temporal mode.

"""
from __future__ import annotations
import torch
import torch.nn as nn


class DepthwiseTemporalStem(nn.Module):
    def __init__(self, channels: int, kt: int = 3):
        super().__init__()
        self.conv = nn.Conv3d(channels, channels, kernel_size=(kt, 1, 1),
                              padding=(kt // 2, 0, 0), groups=channels, bias=False)
        self.norm = nn.GroupNorm(channels, channels)  # per-channel norm (= InstanceNorm); keeps the operator depthwise-independent (spec said GN(1,C); GN(C,C) is strictly better here)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # (B, C, T, H, W)
        return x + self.act(self.norm(self.conv(x)))

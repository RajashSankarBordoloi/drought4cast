# models/decoder.py

"""
Spatial Decoder -- UNet-style with MULTI-SCALE skip connections.

Two skip paths:
  skip2 (64ch, H', W') -- added at bottleneck resolution
  skip1 (32ch, H,  W ) -- concatenated after upsample

Output: raw logits (B, 3, H, W) for 3-class drought severity.
No activation -- softmax/argmax applied by loss and metrics respectively.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialDecoder(nn.Module):

    def __init__(self, in_ch: int = 64, mid_ch: int = 32,
                 target_h: int = 129, target_w: int = 135,
                 dropout: float = 0.15):
        super().__init__()
        self.target_h = target_h
        self.target_w = target_w

        # Fuse conditioned latent (64) + skip2 (64) -> 64
        self.skip2_fuse = nn.Sequential(
            nn.Conv2d(in_ch * 2, in_ch, 1, bias=False),
            nn.GroupNorm(8, in_ch),
            nn.GELU(),
            nn.Dropout2d(dropout),
        )

        # After upsample to full res: 64 -> 32
        self.up_conv = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, 3, padding=1, bias=False),
            nn.GroupNorm(8, mid_ch),
            nn.GELU(),
            nn.Dropout2d(dropout),
        )

        # After cat with skip1 (32+32=64) -> 32
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(mid_ch * 2, mid_ch, 3, padding=1, bias=False),
            nn.GroupNorm(8, mid_ch),
            nn.GELU(),
        )

        # Final head — 3 logits per pixel (SEV / MOD / ND)
        self.head = nn.Conv2d(mid_ch, 3, 1)

    def forward(self, z_prime: torch.Tensor, skip1: torch.Tensor,
                skip2: torch.Tensor) -> torch.Tensor:
        """
        z_prime: (B, 64, H', W') -- conditioned latent
        skip1:   (B, 32, H,  W ) -- full-res encoder skip
        skip2:   (B, 64, H', W') -- downsampled encoder skip
        Returns: (B, 3, H, W) raw logits, no activation
        """
        # Fuse at bottleneck resolution
        z = self.skip2_fuse(torch.cat([z_prime, skip2], dim=1))

        # Upsample to full resolution
        up = F.interpolate(z, size=(self.target_h, self.target_w),
                           mode="bilinear", align_corners=False)
        up = self.up_conv(up)

        assert up.shape[2:] == skip1.shape[2:], \
            f"Spatial mismatch: up {up.shape[2:]} vs skip {skip1.shape[2:]}"

        fused = torch.cat([up, skip1], dim=1)
        fused = self.fuse_conv(fused)
        return self.head(fused)    # (B, 3, H, W) raw logits
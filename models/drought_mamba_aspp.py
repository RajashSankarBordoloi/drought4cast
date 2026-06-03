# models/drought_mamba_aspp.py

"""
DroughtMambaASPP — Fix A: replaces local_refine (3×3 DW-sep, RF=5×5=1.25°) with an
Atrous Spatial Pyramid Pooling (ASPP) module (RF up to 33×33=8.25°).

Motivation: the drought movement in 2018 was ~8° (central India → south India over 3
months). The base mamba_dual architecture's post-Mamba spatial refinement has a 1.25°
receptive field — it cannot see a drought cluster 30 pixels away. ASPP adds four
parallel dilated convolutions (dilations 1, 4, 8, 16) plus a global-average-pool branch
so every pixel attends to context at 0.75°, 2.25°, 4.25°, 8.25°, and all-India scales.

All other architecture choices (dual-stream Mamba, persist_branch, loss, training) are
identical to mamba_dual. DroughtMambaASPP is a drop-in replacement — same forward
signature, same output format.

New backbone name: "mamba_aspp" in train_multiseed.py.
Does NOT modify drought_mamba.py.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import CRISPConfig
from models.drought_mamba import DroughtMamba


# ---------------------------------------------------------------------------
# ASPP module
# ---------------------------------------------------------------------------

class ASPPModule(nn.Module):
    """
    Atrous Spatial Pyramid Pooling.

    Five parallel branches over input (B, in_ch, H, W):
      • dilation=1  → effective 3×3  = 0.75° context
      • dilation=4  → effective 9×9  = 2.25° context
      • dilation=8  → effective 17×17 = 4.25° context
      • dilation=16 → effective 33×33 = 8.25° context  (covers drought movement)
      • global avg pool → broadcast  (whole-India summary)

    Output: (B, out_ch, H, W) — a residual delta, used as:
        spatial_local = z_attn + self.local_refine(z_attn)
    which is identical to how the original DWSep block was used.
    """

    def __init__(self, in_ch: int = 32, out_ch: int = 32, norm_groups: int = 8):
        super().__init__()
        mid = out_ch  # each branch projects to out_ch channels

        # Four dilated convolution branches
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_ch, mid, kernel_size=3,
                          padding=d, dilation=d, bias=False),
                nn.GroupNorm(norm_groups, mid),
                nn.GELU(),
            )
            for d in [1, 4, 8, 16]
        ])

        # Global average pool branch
        self.global_branch = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, mid, kernel_size=1, bias=False),
            nn.GroupNorm(norm_groups, mid),
            nn.GELU(),
        )

        # Fuse all 5 branches: 5*mid → out_ch
        self.fuse = nn.Sequential(
            nn.Conv2d(5 * mid, out_ch, kernel_size=1, bias=False),
            nn.GroupNorm(norm_groups, out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H, W = x.shape[-2:]
        outs = [b(x) for b in self.branches]
        g = F.interpolate(
            self.global_branch(x), size=(H, W),
            mode="bilinear", align_corners=False,
        )
        outs.append(g)
        return self.fuse(torch.cat(outs, dim=1))   # (B, out_ch, H, W)


# ---------------------------------------------------------------------------
# DroughtMambaASPP
# ---------------------------------------------------------------------------

class DroughtMambaASPP(DroughtMamba):
    """
    Identical to DroughtMamba (mamba_dual) except local_refine is replaced with ASPP.

    The parent __init__ builds local_refine as a DepthwiseSeparableBlock(32→32, k=3).
    We immediately overwrite it with ASPPModule after super().__init__().
    The parent forward() is inherited unchanged — it calls self.local_refine(z_attn)
    and adds the residual, which works correctly with ASPPModule.
    """

    def __init__(self, cfg: CRISPConfig):
        super().__init__(cfg)
        self.local_refine = ASPPModule(
            in_ch=cfg.feat_channels,
            out_ch=cfg.feat_channels,
            norm_groups=cfg.norm_groups,
        )

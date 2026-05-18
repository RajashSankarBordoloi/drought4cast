# models/v3_tc_stream.py
"""
EXP-03: DroughtNet v3 with a dedicated TC Mamba stream.

The 6 teleconnection indices (channels 17-22 in standard x) are extracted
from the per-pixel encoder and processed as a 12-month global sequence via
a 1D Mamba. The resulting summary vector is broadcast as an additive bias
on h_fused, giving the model a clean path to integrate ENSO/IOD precursors
without the 4949x duplication of the standard per-pixel processing.

Input:
  x      : (B, 25, T=6, H=129, W=135)  — standard 31 channels minus 6 TC
  x_tc12 : (B, 6, 12)                  — TC indices for last 12 months

Forward:
  1. Backbone (v3_temporal, 25 ch): x -> h_fused (B, 32, H, W)
  2. TC stream: x_tc12 -> tc_proj -> LayerNorm -> MambaSSM -> last step -> (B, 32)
  3. Broadcast add: h_fused += tc_summary[:, :, None, None]
  4. head: h_fused -> logits (B, 3, H, W)
"""
from __future__ import annotations

import copy
from typing import Dict

import torch
import torch.nn as nn

from config import CRISPConfig
from models.v2_drought_net import DroughtNetV2

try:
    from mamba_ssm import Mamba as MambaSSM
    _MAMBA_AVAILABLE = True
except ImportError:
    _MAMBA_AVAILABLE = False


class DroughtNetV3TCStream(nn.Module):
    """
    v3_temporal backbone (25 input channels) + TC Mamba stream.
    """

    def __init__(self, cfg: CRISPConfig):
        super().__init__()

        if not _MAMBA_AVAILABLE:
            raise ImportError(
                "mamba_ssm is required for DroughtNetV3TCStream.\n"
                "Install: pip install mamba-ssm  (requires CUDA >= 11.6)"
            )

        # Build v3_temporal backbone with 25 input channels (TC removed)
        backbone_cfg = copy.copy(cfg)
        backbone_cfg.total_in_channels = 25
        backbone_cfg.use_patch_transformer = False
        backbone_cfg.use_two_stream = True
        backbone_cfg.use_hilbert_spatial = False
        self.backbone = DroughtNetV2(backbone_cfg)

        # TC stream components
        d = cfg.enc_block1_out  # 32
        self.tc_proj      = nn.Linear(6, d, bias=False)   # (B, 12, 6) -> (B, 12, 32)
        self.tc_norm      = nn.LayerNorm(d)
        self.tc_mamba_ssm = MambaSSM(
            d_model=d,
            d_state=cfg.mamba_d_state,   # 16
            d_conv=cfg.mamba_d_conv,     # 4
            expand=1,                    # keep d_inner=32; 12-step seq is short
        )
        self.tc_drop = nn.Dropout(0.15)

    def forward(
        self, x: torch.Tensor, x_tc12: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        x      : (B, 25, T=6, H=129, W=135)
        x_tc12 : (B, 6, 12)
        Returns: {"logits": (B, 3, H, W)}
        """
        # 1. Backbone: spatial + temporal Mamba (no TC channels)
        h_fused = self.backbone._shared_forward(x)   # (B, 32, H, W)

        # 2. TC stream: project 6 TC channels -> 32 per step, then Mamba
        tc_in   = x_tc12.permute(0, 2, 1)            # (B, 12, 6)
        tc_feat = self.tc_proj(tc_in)                 # (B, 12, 32)
        # Pre-norm Mamba + residual (standard Mamba block pattern)
        tc_feat = tc_feat + self.tc_drop(
            self.tc_mamba_ssm(self.tc_norm(tc_feat))
        )                                             # (B, 12, 32)
        tc_summary = tc_feat[:, -1, :]               # (B, 32) — last step

        # 3. Broadcast TC summary as additive bias on h_fused
        h_fused = h_fused + tc_summary[:, :, None, None]  # (B, 32, H, W)

        # 4. Classification head (shared from backbone)
        logits = self.backbone.head(h_fused)          # (B, 3, H, W)
        return {"logits": logits}

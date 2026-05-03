# models/crisp_st_model.py

"""
Complete model assembly.

All components wired together:
  1. Spatial Encoder with SE channel attention (shared across timesteps)
  2. 2-Layer ConvGRU for hierarchical temporal reasoning
  3. Temporal Attention over all hidden states (replaces last-state-only)
  4. Global Hydrological State (conditioning only — no physics loss)
  5. Persistence shortcut (raw last timestep injected into skip1)
  6. Multi-scale decoder with 3-class logit output

Information flow:
  Input (B, 30, T, H, W)
    |
    v
  Encoder (per timestep, SE-weighted) -> encoded, skip1s, skip2s
    |
    v
  2-Layer ConvGRU -> all_h [T tensors]
    |                  |
    v                  v
  Temporal Attention  Global State
    |                  |
    v                  v
  z_attn (B,64,H',W')  s_T (B,32) -> project to 64ch
    |                  |
    +------ add -------+
    |
    v
  z_prime (B, 64, H', W')
    |
    v
  Decoder(z_prime, skip1 + persistence, skip2_mean) -> logits (B, 3, H, W)

Forward returns: {"logits": (B, 3, H, W)}  -- raw, no softmax/sigmoid.
Loss applies softmax internally; metrics use argmax for hard predictions.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from typing import Dict, List

from models.encoder import SpatialEncoder
from models.convgru import ConvGRU
from models.temporal_attention import TemporalAttention
from models.global_state import GlobalHydrologicalState
from models.decoder import SpatialDecoder
from config import CRISPConfig


class CRISPSTDroughtNet(nn.Module):

    def __init__(self, cfg: CRISPConfig):
        super().__init__()
        self.cfg = cfg

        self.encoder = SpatialEncoder(
            in_ch=cfg.total_in_channels,
            mid_ch=cfg.enc_block1_out,
            out_ch=cfg.enc_block2_out,
            groups=cfg.enc_groups,
            dropout=0.1,
            block1_dw_kernel=cfg.enc_block1_dw_kernel,
        )

        self.convgru = ConvGRU(
            input_ch=cfg.enc_block2_out,
            hidden_ch=cfg.convgru_hidden,
            kernel=cfg.convgru_kernel,
            padding=(cfg.convgru_kernel - 1) // 2,
            num_layers=cfg.convgru_layers,
            dropout=cfg.convgru_dropout,
        )

        # Temporal attention replaces last-state-only aggregation
        self.temporal_attention = TemporalAttention(
            hidden_ch=cfg.convgru_hidden,
            reduction=4,
        )

        self.global_state = GlobalHydrologicalState(
            input_size=cfg.global_gru_input,
            hidden_size=cfg.global_gru_hidden,
        )

        self.global_proj = nn.Linear(cfg.global_gru_hidden, cfg.convgru_hidden)

        self.decoder = SpatialDecoder(
            in_ch=cfg.convgru_hidden,
            mid_ch=cfg.dec_mid,
            target_h=cfg.spatial_h,
            target_w=cfg.spatial_w,
            dropout=cfg.decoder_dropout,
        )

        # Persistence shortcut: raw last timestep -> skip1 space
        self.persistence_proj = nn.Sequential(
            nn.Conv2d(cfg.total_in_channels, cfg.enc_block1_out, 1, bias=False),
            nn.GroupNorm(8, cfg.enc_block1_out),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        x: (B, 30, T, H, W)
        Returns: {"logits": (B, 3, H, W)} -- raw class logits, no activation.
        """
        B, C, T, H, W = x.shape
        assert C == self.cfg.total_in_channels, \
            f"Expected {self.cfg.total_in_channels} input channels, got {C}"
        assert (H, W) == (self.cfg.spatial_h, self.cfg.spatial_w)

        # -- Encode each timestep (shared encoder with SE attention) --------
        encoded: List[torch.Tensor] = []
        skip1_accum: List[torch.Tensor] = []
        skip2_accum: List[torch.Tensor] = []

        for t in range(T):
            feat_t, skip1_t, skip2_t = self.encoder(x[:, :, t, :, :])
            encoded.append(feat_t)
            skip1_accum.append(skip1_t)
            skip2_accum.append(skip2_t)

        # -- Persistence shortcut -------------------------------------------
        x_last = x[:, :, -1, :, :]                         # (B, 30, H, W)
        persist = self.persistence_proj(x_last)             # (B, 32, H, W)
        skip1_final = skip1_accum[-1] + persist             # additive fusion

        # Mean across time for skip2
        skip2_mean = torch.stack(skip2_accum, dim=0).mean(dim=0)

        # -- 2-Layer ConvGRU ------------------------------------------------
        z_final, all_h = self.convgru(encoded)
        # z_final is last layer's last timestep -- NOT used directly anymore

        # -- Temporal Attention (replaces last-state-only) ------------------
        # Learns per-pixel, per-timestep importance weights across all T states
        z_attn = self.temporal_attention(all_h)             # (B, 64, H', W')

        # -- Global Hydrological State --------------------------------------
        s_T = self.global_state(all_h)
        assert s_T.shape == (B, self.cfg.global_gru_hidden)

        # -- Conditioning injection -----------------------------------------
        s_proj = self.global_proj(s_T)
        z_prime = z_attn + s_proj[:, :, None, None]

        # -- Decode with multi-scale skips + persistence --------------------
        logits = self.decoder(z_prime, skip1_final, skip2_mean)
        assert logits.shape == (B, 3, H, W), \
            f"Expected logits (B,3,H,W), got {tuple(logits.shape)}"

        return {"logits": logits}
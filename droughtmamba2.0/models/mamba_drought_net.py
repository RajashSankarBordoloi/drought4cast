# models/mamba_drought_net.py

"""
DroughtMamba — true Mamba spatiotemporal backbone.

Replaces CRISPSTDroughtNet (ConvGRU) with a literature-grounded design:

  Temporal-first (per-pixel, no spatial mixing)
    → Spatial-second (bidirectional, Hilbert-ordered)

Information flow:
  Input (B, 30, T, H, W)
    │
    ▼ SpatialEncoder (per timestep, shared, SE-weighted)
    │   → encoded T×(B, 64, H', W'),  skip1s,  skip2s
    │
    ▼ TemporalMambaBlock                      ← replaces ConvGRU + TemporalAttention
    │   reshape: (B·H'·W', T=6, 64)
    │   Mamba(expand=1) + pre-norm + residual
    │   ZERO spatial mixing during temporal step
    │   → all_h T×(B, 64, H', W'),  z_attn = all_h[-1]
    │
    ▼ GlobalHydrologicalState (unchanged)
    │   spatial_mean(all_h) → GRU(64→32) → linear(32→64) → broadcast add
    │   → z_prime (B, 64, H', W')
    │
    ▼ SpatialMambaLayer                       ← bidirectional, Hilbert-ordered
    │   Hilbert-flatten: (B, H'·W', 64)
    │   Mamba_fwd(norm(x)) + Mamba_bwd(norm(x).flip(1)).flip(1)
    │   x + dropout(y_fwd + y_bwd)  → refold: (B, 64, H', W')
    │
    ▼ SpatialDecoder (unchanged)
        persistence shortcut + multi-scale skips → logits (B, 3, H, W)

Design decisions (literature-grounded):
  expand=1 for temporal  — T=6 is short; larger inner dim adds memory, no benefit
  expand=2 for spatial   — L=4420 tokens; standard for vision Mamba (VMamba, VMRNN)
  Hilbert curve ordering — sea-ice Mamba (2602.13522): Hilbert > raster for 2D climate
  Bidirectional spatial  — VMamba (2401.10166), VMRNN (2403.16536)
  dropout=0.15           — MambaTS (2405.16440): 0.2–0.3 prevents overfitting ~300 samples
  Temporal-first         — MetMamba (2408.06400), ST-Mamba (2404.13257)

Forward returns: {"logits": (B, 3, H, W)} — same contract as CRISPSTDroughtNet.
Requires CUDA (mamba_ssm kernels).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List

try:
    from mamba_ssm import Mamba as MambaSSM
    _MAMBA_AVAILABLE = True
except ImportError:
    _MAMBA_AVAILABLE = False

from models.encoder import SpatialEncoder
from models.temporal_mamba import TemporalMambaBlock
from models.global_state import GlobalHydrologicalState
from models.decoder import SpatialDecoder
from config import CRISPConfig


# ── Hilbert curve ordering ─────────────────────────────────────────────────────

def _hilbert_order(H: int, W: int) -> torch.Tensor:
    """
    Precompute Hilbert curve ordering for an H×W grid.

    Returns a 1-D long tensor of length H*W whose values are flat pixel
    indices (row-major) sorted by position along the Hilbert curve.

    Example: hilbert_order[0] = flat index of the first pixel visited by
    the curve.  Use x[:, hilbert_order] to reorder a (B, H*W, C) tensor.

    Why Hilbert: its space-filling fractal dimension = 2, so pixels that
    are neighbours in 2D stay close in the 1D ordering.  Raster scan
    breaks vertical adjacency — pixel (i,j) and (i+1,j) are W positions
    apart in the sequence, forcing the SSM to propagate state across an
    entire row before connecting them.
    """

    def _xy2d(n: int, x: int, y: int) -> int:
        """Hilbert distance for point (x, y) in n×n grid (n = power of 2)."""
        d = 0
        s = n >> 1
        while s > 0:
            rx = 1 if (x & s) else 0
            ry = 1 if (y & s) else 0
            d += s * s * ((3 * rx) ^ ry)
            if ry == 0:               # rotate quadrant
                if rx == 1:
                    x = s - 1 - x
                    y = s - 1 - y
                x, y = y, x
            s >>= 1
        return d

    # Smallest power of 2 that covers both H and W
    p = 1
    while p < max(H, W):
        p <<= 1

    pairs: list = []
    for i in range(H):
        for j in range(W):
            pairs.append((_xy2d(p, i, j), i * W + j))

    pairs.sort()                      # sort by Hilbert distance
    flat_indices = [idx for _, idx in pairs]
    return torch.tensor(flat_indices, dtype=torch.long)


# ── Bidirectional Spatial Mamba ────────────────────────────────────────────────

class SpatialMambaLayer(nn.Module):
    """
    Bidirectional Spatial Mamba over the bottleneck feature map.

    Pixels are reordered along the Hilbert curve before the SSM scan,
    then restored to their original spatial positions afterward.

    Forward scan:  Hilbert order (top-left → space-filling → bottom-right)
    Backward scan: reversed Hilbert order

    Input/output: (B, C, H', W')

    Parameters
    ----------
    d_model : int   Channel dimension (= enc_block2_out = 64).
    Hp, Wp  : int   Bottleneck spatial size (H', W') — needed for Hilbert precompute.
    d_state : int   SSM state size N (default 16).
    d_conv  : int   Depthwise conv kernel over the spatial sequence (default 4).
    expand  : int   Inner expansion; d_inner = d_model × expand (default 2).
    dropout : float Applied to combined fwd+bwd before residual add (default 0.1).
    """

    def __init__(
        self,
        d_model: int,
        Hp:      int,
        Wp:      int,
        d_state: int   = 16,
        d_conv:  int   = 4,
        expand:  int   = 2,
        dropout: float = 0.1,
    ):
        super().__init__()

        if not _MAMBA_AVAILABLE:
            raise ImportError(
                "mamba_ssm is not installed.\n"
                "Install: pip install mamba-ssm  (CUDA ≥ 11.6 required)"
            )

        # Precompute Hilbert ordering and its inverse — registered as buffers
        # so they automatically move to GPU with .to(device) / .cuda()
        order     = _hilbert_order(Hp, Wp)        # (H'*W',) — Hilbert→flat
        inv_order = torch.argsort(order)           # (H'*W',) — flat→Hilbert
        self.register_buffer("hilbert_order", order)
        self.register_buffer("hilbert_inv",   inv_order)

        self.norm     = nn.LayerNorm(d_model)
        self.mamba_fwd = MambaSSM(
            d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand,
        )
        self.mamba_bwd = MambaSSM(
            d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand,
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z : (B, C, H', W') → (B, C, H', W')"""
        B, C, H, W = z.shape

        # Flatten spatial → (B, H'*W', C), then Hilbert-reorder
        x = z.flatten(2).transpose(1, 2)            # (B, L, C)  raster
        x = x[:, self.hilbert_order, :]              # (B, L, C)  Hilbert order

        # Bidirectional scan (shared pre-norm)
        xn    = self.norm(x)
        y_fwd = self.mamba_fwd(xn)                  # forward  Hilbert scan
        y_bwd = self.mamba_bwd(xn.flip(1)).flip(1)  # backward Hilbert scan

        # Residual
        out = x + self.drop(y_fwd + y_bwd)          # (B, L, C)

        # Restore original raster order and refold
        out = out[:, self.hilbert_inv, :]            # (B, L, C)  raster order
        return out.transpose(1, 2).reshape(B, C, H, W)


# ── Full model ─────────────────────────────────────────────────────────────────

class MambaDroughtNet(nn.Module):
    """
    DroughtMamba: temporal-first per-pixel Mamba + bidirectional spatial Mamba.

    Drop-in replacement for CRISPSTDroughtNet:
      forward(x) → {"logits": (B, 3, H, W)}

    Requires CUDA.
    """

    def __init__(self, cfg: CRISPConfig):
        super().__init__()
        self.cfg = cfg

        # Bottleneck spatial size after stride-2 encoder block
        # Formula: floor((in + 2*pad - kernel) / stride) + 1
        #          = floor((in + 2 - 3) / 2) + 1  = (in - 1) // 2 + 1
        self._Hp = (cfg.spatial_h - 1) // 2 + 1   # 65
        self._Wp = (cfg.spatial_w - 1) // 2 + 1   # 68

        # -- Spatial encoder (unchanged) --------------------------------------
        self.encoder = SpatialEncoder(
            in_ch=cfg.total_in_channels,
            mid_ch=cfg.enc_block1_out,
            out_ch=cfg.enc_block2_out,
            groups=cfg.enc_groups,
            dropout=0.1,
            block1_dw_kernel=cfg.enc_block1_dw_kernel,
        )

        # -- Temporal Mamba (replaces ConvGRU + TemporalAttention) ------------
        # expand=1: T=6 is very short; larger inner dim adds memory, no benefit
        self.temporal_mamba = TemporalMambaBlock(
            d_model=cfg.enc_block2_out,   # 64
            d_state=cfg.mamba_d_state,    # 16
            d_conv=cfg.mamba_d_conv,      # 4
            expand=1,
            dropout=cfg.mamba_dropout,    # 0.15
        )

        # -- Global hydrological conditioning (unchanged) ---------------------
        self.global_state = GlobalHydrologicalState(
            input_size=cfg.global_gru_input,
            hidden_size=cfg.global_gru_hidden,
        )
        self.global_proj = nn.Linear(cfg.global_gru_hidden, cfg.enc_block2_out)

        # -- Spatial Mamba: bidirectional Hilbert scan (replaces raster) ------
        # expand=2: L=4420 tokens; standard for vision Mamba
        self.spatial_mamba = SpatialMambaLayer(
            d_model=cfg.enc_block2_out,   # 64
            Hp=self._Hp,                  # 65
            Wp=self._Wp,                  # 68
            d_state=cfg.mamba_d_state,    # 16
            d_conv=cfg.mamba_d_conv,      # 4
            expand=cfg.mamba_expand,      # 2
            dropout=cfg.mamba_dropout,    # 0.15
        )

        # -- Spatial decoder (unchanged) --------------------------------------
        self.decoder = SpatialDecoder(
            in_ch=cfg.enc_block2_out,
            mid_ch=cfg.dec_mid,
            target_h=cfg.spatial_h,
            target_w=cfg.spatial_w,
            dropout=cfg.decoder_dropout,
        )

        # -- Persistence shortcut (unchanged) ---------------------------------
        self.persistence_proj = nn.Sequential(
            nn.Conv2d(cfg.total_in_channels, cfg.enc_block1_out, 1, bias=False),
            nn.GroupNorm(8, cfg.enc_block1_out),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        x : (B, 30, T, H, W)
        Returns : {"logits": (B, 3, H, W)} — raw class logits, no activation.
        """
        B, C, T, H, W = x.shape
        assert C == self.cfg.total_in_channels, \
            f"Expected {self.cfg.total_in_channels} input channels, got {C}"
        assert (H, W) == (self.cfg.spatial_h, self.cfg.spatial_w)

        # -- Encode each timestep (shared encoder) ----------------------------
        encoded:     List[torch.Tensor] = []
        skip1_accum: List[torch.Tensor] = []
        skip2_accum: List[torch.Tensor] = []

        for t in range(T):
            feat_t, skip1_t, skip2_t = self.encoder(x[:, :, t, :, :])
            encoded.append(feat_t)
            skip1_accum.append(skip1_t)
            skip2_accum.append(skip2_t)

        # -- Persistence shortcut ---------------------------------------------
        x_last      = x[:, :, -1, :, :]              # (B, 30, H, W)
        persist     = self.persistence_proj(x_last)   # (B, 32, H, W)
        skip1_final = skip1_accum[-1] + persist

        skip2_mean = torch.stack(skip2_accum, dim=0).mean(dim=0)  # (B, 64, H', W')

        # -- Temporal Mamba (zero spatial mixing) -----------------------------
        z_attn, all_h = self.temporal_mamba(encoded)   # (B, 64, H', W')

        # -- Global hydrological conditioning ---------------------------------
        s_T    = self.global_state(all_h)
        assert s_T.shape == (B, self.cfg.global_gru_hidden)
        s_proj = self.global_proj(s_T)
        z_prime = z_attn + s_proj[:, :, None, None]    # (B, 64, H', W')

        # -- Spatial Mamba (bidirectional Hilbert scan) -----------------------
        z_spatial = self.spatial_mamba(z_prime)         # (B, 64, H', W')

        # -- Decode -----------------------------------------------------------
        logits = self.decoder(z_spatial, skip1_final, skip2_mean)
        assert logits.shape == (B, 3, H, W), \
            f"Expected logits (B,3,H,W), got {tuple(logits.shape)}"

        return {"logits": logits}

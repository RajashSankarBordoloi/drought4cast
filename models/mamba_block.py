# models/temporal_mamba.py

"""
Per-pixel Temporal Mamba — drop-in replacement for ConvGRU + TemporalAttention.

Key property: ZERO spatial mixing during temporal processing.
Each of the H'×W' spatial locations is treated as an independent sequence
over T timesteps. The 3×3 ConvGRU kernel that was systematically averaging
SEV drought hotspots with their ND-majority neighbours is eliminated entirely.

Design choices (literature-grounded):
  - expand=1  (d_inner = d_model = 64): T=6 is very short; Mamba's advantage
    is long sequences. Keeping d_inner small halves memory and parameters
    with no loss at T=6.
  - d_state=16: standard SSM state size (Gu & Dao 2023).
  - Pre-norm + residual: standard Mamba block pattern (same as mamba_block.py).
  - dropout=0.15 on selective params: MambaTS (2405.16440) finding — 0.2-0.3
    dropout prevents overfitting on small datasets (~300 samples).
  - Returns ALL T outputs (not just last): GlobalHydrologicalState
    expects all_h list for its basin-scale GRU aggregation.

Interface (identical to ConvGRU + TemporalAttention combined):
  Input:  encoded = List[T × (B, C, H', W')]
  Output: z_attn  (B, C, H', W')          — last Mamba output (integrates all T)
          all_h   List[T × (B, C, H', W')] — all per-timestep outputs

Requires CUDA (mamba_ssm kernels). Smoke test skipped on CPU.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from typing import List, Tuple

try:
    from mamba_ssm import Mamba as MambaSSM
    _MAMBA_AVAILABLE = True
except ImportError:
    _MAMBA_AVAILABLE = False


class TemporalMambaBlock(nn.Module):
    """
    Per-pixel temporal Mamba block.

    Processes T encoded frames independently per spatial location:
        (B·H'·W', T, C) → Mamba → (B·H'·W', T, C)

    Parameters
    ----------
    d_model  : int    Channel dimension (= enc_block2_out = 64).
    d_state  : int    SSM hidden state size N (default 16).
    d_conv   : int    Depthwise conv kernel over the T sequence (default 4).
    expand   : int    Inner expansion; d_inner = d_model × expand.
                      Use 1 for short sequences (T=6); avoids memory overhead.
    dropout  : float  Applied to Mamba output before residual add (default 0.15).
    """

    def __init__(
        self,
        d_model:  int   = 64,
        d_state:  int   = 16,
        d_conv:   int   = 4,
        expand:   int   = 1,
        dropout:  float = 0.15,
    ):
        super().__init__()

        if not _MAMBA_AVAILABLE:
            raise ImportError(
                "mamba_ssm is not installed.\n"
                "Install: pip install mamba-ssm  (requires CUDA ≥ 11.6)\n"
                "Or use --backbone convgru to skip temporal Mamba."
            )

        self.norm  = nn.LayerNorm(d_model)
        self.mamba = MambaSSM(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )
        self.drop  = nn.Dropout(dropout)

    def forward(
        self, encoded: List[torch.Tensor]
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        encoded : List[T × (B, C, H', W')]  — encoder output per timestep

        Returns
        -------
        z_attn : (B, C, H', W')              — last Mamba step (integrates all T)
        all_h  : List[T × (B, C, H', W')]    — all Mamba outputs (for global_state)
        """
        B, C, Hp, Wp = encoded[0].shape
        T = len(encoded)

        # Stack → reshape: each spatial location becomes an independent sequence
        x = torch.stack(encoded, dim=1)               # (B, T, C, H', W')
        x = x.permute(0, 3, 4, 1, 2).contiguous()    # (B, H', W', T, C)
        x = x.reshape(B * Hp * Wp, T, C)              # (B·H'·W', T, C)

        # Pre-norm Mamba + residual (standard Mamba block pattern)
        y = x + self.drop(self.mamba(self.norm(x)))   # (B·H'·W', T, C)

        # Reshape back to spatial maps
        y = y.reshape(B, Hp, Wp, T, C)                # (B, H', W', T, C)
        y = y.permute(0, 3, 4, 1, 2).contiguous()     # (B, T, C, H', W')

        # Reconstruct per-timestep list (compatible with GlobalHydrologicalState)
        all_h  = [y[:, t, :, :, :] for t in range(T)]
        z_attn = all_h[-1]                             # last step integrates all T

        return z_attn, all_h


# ---------------------------------------------------------------------------
# Spatial Mamba (used by DroughtMamba when cfg.spatial_mamba = True)
# ---------------------------------------------------------------------------

def _hilbert_order(H: int, W: int) -> torch.Tensor:
    """Precompute Hilbert curve ordering for an H×W grid."""
    def _xy2d(n: int, x: int, y: int) -> int:
        d = 0
        s = n >> 1
        while s > 0:
            rx = 1 if (x & s) else 0
            ry = 1 if (y & s) else 0
            d += s * s * ((3 * rx) ^ ry)
            if ry == 0:
                if rx == 1:
                    x = s - 1 - x
                    y = s - 1 - y
                x, y = y, x
            s >>= 1
        return d

    p = 1
    while p < max(H, W):
        p <<= 1

    pairs: list = []
    for i in range(H):
        for j in range(W):
            pairs.append((_xy2d(p, i, j), i * W + j))

    pairs.sort()
    flat_indices = [idx for _, idx in pairs]
    return torch.tensor(flat_indices, dtype=torch.long)


class SpatialMambaLayer(nn.Module):
    """Bidirectional spatial Mamba over bottleneck feature map (Hilbert curve order)."""

    def __init__(self, d_model: int, Hp: int, Wp: int,
                 d_state: int = 16, d_conv: int = 4,
                 expand: int = 2, dropout: float = 0.1):
        super().__init__()
        if not _MAMBA_AVAILABLE:
            raise ImportError("mamba_ssm is not installed.")
        order     = _hilbert_order(Hp, Wp)
        inv_order = torch.argsort(order)
        self.register_buffer("hilbert_order", order)
        self.register_buffer("hilbert_inv",   inv_order)
        self.norm      = nn.LayerNorm(d_model)
        self.mamba_fwd = MambaSSM(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.mamba_bwd = MambaSSM(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.drop      = nn.Dropout(dropout)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z : (B, C, H', W') → (B, C, H', W')"""
        B, C, H, W = z.shape
        x   = z.flatten(2).transpose(1, 2)
        x   = x[:, self.hilbert_order, :]
        xn  = self.norm(x)
        out = x + self.drop(self.mamba_fwd(xn) + self.mamba_bwd(xn.flip(1)).flip(1))
        out = out[:, self.hilbert_inv, :]
        return out.transpose(1, 2).reshape(B, C, H, W)

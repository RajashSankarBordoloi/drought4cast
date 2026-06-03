# models/mamba_block.py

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
    d_model  : int    Channel dimension (= fuse_channels = 64).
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


class AxialSpatialMamba(nn.Module):
    """
    4-direction axial spatial Mamba for 2D geographic grids.

    Scans the spatial grid in 4 directions:
      row-forward  (left → right  along each row,    sequence length = W)
      row-backward (right → left  along each row)
      col-forward  (top  → bottom along each column, sequence length = H)
      col-backward (bottom → top  along each column)

    Each pixel receives context from every other pixel in its ENTIRE row
    AND its entire column — true 2D spatial propagation without the 1D
    approximation of Hilbert / raster curves.

    Why axial over Hilbert for geographic patterns:
      - Monsoon / IOD drought tracks are fundamentally row/column-aligned
        (north–south moisture bands, east–west jet streams)
      - Hilbert is a space-filling curve approximation; axial is exact 2D
      - Row scan length (W=135) and col scan length (H=129) are short
        sequences — Mamba excels here (no vanishing gradient, linear time)

    Parameters
    ----------
    d_model : int    Channel dimension of feature maps (= feat_channels = 32).
    d_state  : int   SSM hidden state size N (default 16).
    d_conv   : int   Depthwise conv width inside Mamba (default 4).
    expand   : int   Inner expansion; d_inner = d_model × expand (default 2).
    dropout  : float Dropout on combined row+col output (default 0.1).
    init_zero: bool  Zero-init out_proj so module is identity at training start.

    Input / output: (B, C, H, W) → (B, C, H, W)

    Parameter count (d_model=32, d_state=16, expand=2): ≈ 19,904
      — same as SpatialMambaLayer (Hilbert bidirectional)
    """

    def __init__(self, d_model: int,
                 d_state: int = 16, d_conv: int = 4,
                 expand: int = 2, dropout: float = 0.1,
                 init_zero: bool = True):
        super().__init__()
        if not _MAMBA_AVAILABLE:
            raise ImportError("mamba_ssm is required for AxialSpatialMamba.")
        self.norm      = nn.LayerNorm(d_model)
        self.mamba_row = MambaSSM(d_model=d_model, d_state=d_state,
                                  d_conv=d_conv, expand=expand)
        self.mamba_col = MambaSSM(d_model=d_model, d_state=d_state,
                                  d_conv=d_conv, expand=expand)
        self.drop      = nn.Dropout(dropout)
        if init_zero:
            # Zero-init output projections → module is exact identity at init.
            # Residual pathway is untouched; learning starts from the same point
            # as without this module, then spatial context is added gradually.
            nn.init.zeros_(self.mamba_row.out_proj.weight)
            nn.init.zeros_(self.mamba_col.out_proj.weight)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z : (B, C, H, W) → (B, C, H, W)"""
        B, C, H, W = z.shape
        x  = z.permute(0, 2, 3, 1)        # (B, H, W, C)
        xn = self.norm(x)                  # pre-norm over C

        # ── Row scans (sequence length = W, B*H independent sequences) ──────
        xr       = xn.reshape(B * H, W, C)
        row_out  = self.mamba_row(xr) + self.mamba_row(xr.flip(1)).flip(1)
        row_out  = row_out.reshape(B, H, W, C)

        # ── Column scans (sequence length = H, B*W independent sequences) ───
        xc       = xn.permute(0, 2, 1, 3).contiguous().reshape(B * W, H, C)
        col_out  = self.mamba_col(xc) + self.mamba_col(xc.flip(1)).flip(1)
        col_out  = col_out.reshape(B, W, H, C).permute(0, 2, 1, 3)

        # Residual: original + dropped combined spatial output
        out = x + self.drop(row_out + col_out)   # (B, H, W, C)
        return out.permute(0, 3, 1, 2)            # (B, C, H, W)


class BiTemporalMambaBlock(nn.Module):
    """
    Per-pixel temporal Mamba block with optional stacking and bidirectionality.

    Identical interface to TemporalMambaBlock.  Use this when either
    ``n_layers > 1`` (stacked residual blocks) or ``bidirectional=True``
    (forward + reverse scan over the T axis, both directions summed).

    For n_layers=1 bidirectional=False the behaviour is numerically identical
    to TemporalMambaBlock; the only difference is module names
    (``norms.0`` / ``mambs_fwd.0`` vs ``norm`` / ``mamba``).

    Parameters
    ----------
    n_layers     : int    Number of stacked Mamba layers (default 1).
    bidirectional: bool   Run T-axis scan in both directions and sum (default False).
    """

    def __init__(
        self,
        d_model:       int   = 64,
        d_state:       int   = 16,
        d_conv:        int   = 4,
        expand:        int   = 1,
        dropout:       float = 0.15,
        n_layers:      int   = 1,
        bidirectional: bool  = False,
    ):
        super().__init__()

        if not _MAMBA_AVAILABLE:
            raise ImportError(
                "mamba_ssm is not installed.\n"
                "Install: pip install mamba-ssm  (requires CUDA >= 11.6)"
            )

        self.bidirectional = bidirectional

        self.norms     = nn.ModuleList(
            [nn.LayerNorm(d_model) for _ in range(n_layers)]
        )
        self.mambs_fwd = nn.ModuleList(
            [MambaSSM(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
             for _ in range(n_layers)]
        )
        if bidirectional:
            self.mambs_bwd = nn.ModuleList(
                [MambaSSM(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
                 for _ in range(n_layers)]
            )
        else:
            self.mambs_bwd = None

        self.drop = nn.Dropout(dropout)

    def forward(
        self, encoded: List[torch.Tensor]
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        encoded : List[T × (B, C, H', W')]
        Returns z_attn (B, C, H', W'), all_h List[T × (B, C, H', W')]
        """
        B, C, Hp, Wp = encoded[0].shape
        T = len(encoded)

        x = torch.stack(encoded, dim=1)            # (B, T, C, H', W')
        x = x.permute(0, 3, 4, 1, 2).contiguous() # (B, H', W', T, C)
        x = x.reshape(B * Hp * Wp, T, C)           # (B·H'·W', T, C)

        y = x
        for i, (norm, mamba_fwd) in enumerate(zip(self.norms, self.mambs_fwd)):
            xn = norm(y)
            if self.bidirectional:
                out = mamba_fwd(xn) + self.mambs_bwd[i](xn.flip(1)).flip(1)
            else:
                out = mamba_fwd(xn)
            y = y + self.drop(out)

        y = y.reshape(B, Hp, Wp, T, C)             # (B, H', W', T, C)
        y = y.permute(0, 3, 4, 1, 2).contiguous()  # (B, T, C, H', W')

        all_h  = [y[:, t, :, :, :] for t in range(T)]
        z_attn = all_h[-1]

        return z_attn, all_h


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

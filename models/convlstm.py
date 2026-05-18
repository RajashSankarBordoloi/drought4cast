"""ConvLSTM baseline for drought4cast — drop-in replacement for DroughtMamba."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict

from config import CRISPConfig


class ConvLSTMCell(nn.Module):
    """Single ConvLSTM cell. Standard i/f/g/o gate formulation, no peepholes."""

    def __init__(self, in_channels: int, hidden_channels: int, kernel_size: int = 3):
        super().__init__()
        self.hidden_channels = hidden_channels
        padding = kernel_size // 2
        # All 4 gates in one convolution — 4× hidden_channels output channels
        self.conv = nn.Conv2d(
            in_channels + hidden_channels,
            4 * hidden_channels,
            kernel_size=kernel_size,
            padding=padding,
        )

    def forward(
        self, x: torch.Tensor, h: torch.Tensor, c: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, C_in, H, W)  h,c: (B, C_h, H, W)
        combined = torch.cat([x, h], dim=1)          # (B, C_in+C_h, H, W)
        gates    = self.conv(combined)                # (B, 4*C_h, H, W)
        i, f, g, o = gates.chunk(4, dim=1)
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        g = torch.tanh(g)
        o = torch.sigmoid(o)
        c_new = f * c + i * g
        h_new = o * torch.tanh(c_new)
        return h_new, c_new


class ConvLSTMBaseline(nn.Module):
    """
    2-layer ConvLSTM baseline.

    Interface is identical to DroughtMamba:
      forward(x: (B, C, T, H, W)) -> {"logits": (B, 3, H, W)}

    Drops straight into Trainer with no code changes.
    hidden=64, kernel=3 gives comparable parameter count to mamba_dual
    (feat_channels=32, fuse_channels=64).
    """

    def __init__(self, cfg: CRISPConfig):
        super().__init__()
        in_ch  = cfg.in_channels   # 31
        hidden = 64
        self.cell1   = ConvLSTMCell(in_ch,  hidden, kernel_size=3)
        self.cell2   = ConvLSTMCell(hidden, hidden, kernel_size=3)
        self.norm    = nn.GroupNorm(8, hidden)
        self.dropout = nn.Dropout2d(p=0.1)
        self.head    = nn.Conv2d(hidden, 3, kernel_size=1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        # x: (B, C, T, H, W)
        B, C, T, H, W = x.shape
        dev = x.device
        dtype = x.dtype
        h1 = torch.zeros(B, 64, H, W, device=dev, dtype=dtype)
        c1 = torch.zeros(B, 64, H, W, device=dev, dtype=dtype)
        h2 = torch.zeros(B, 64, H, W, device=dev, dtype=dtype)
        c2 = torch.zeros(B, 64, H, W, device=dev, dtype=dtype)

        for t in range(T):
            xt      = x[:, :, t, :, :]          # (B, C, H, W)
            h1, c1  = self.cell1(xt, h1, c1)
            h2, c2  = self.cell2(h1, h2, c2)

        out    = F.gelu(self.norm(h2))
        out    = self.dropout(out)
        logits = self.head(out)                  # (B, 3, H, W)
        return {"logits": logits}

# models/temporal_attention.py

"""
Temporal Attention -- learns which timesteps matter most for the final prediction.

Instead of using only the last ConvGRU hidden state (h_T), this module
computes a weighted sum over ALL hidden states [h_1, ..., h_T] using
learned spatial attention.

How it works:
  1. A 1x1 conv scores each timestep's hidden state at each spatial location
  2. Softmax across time produces per-pixel temporal attention weights
  3. Weighted sum gives the aggregated output

Why this helps intensity:
  If month 3 had SMP=0.05 (extreme drought), the attention can directly
  "look at" that state rather than hoping the GRU propagated the magnitude
  correctly through 3 more recurrence steps.

Input:  list of T tensors, each (B, C, H', W')
Output: (B, C, H', W') -- attention-weighted aggregation
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalAttention(nn.Module):

    def __init__(self, hidden_ch: int, reduction: int = 4):
        """
        Args:
            hidden_ch: number of channels in each hidden state (64)
            reduction: bottleneck ratio for the scoring network
        """
        super().__init__()
        mid = max(hidden_ch // reduction, 8)

        # Per-pixel temporal scoring network
        # Takes a hidden state (B, C, H, W) and outputs a score (B, 1, H, W)
        self.score_net = nn.Sequential(
            nn.Conv2d(hidden_ch, mid, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(mid, 1, 1, bias=False),
        )

    def forward(self, hidden_states: list) -> torch.Tensor:
        """
        Args:
            hidden_states: list of T tensors, each (B, C, H', W')
        Returns:
            aggregated: (B, C, H', W') -- attention-weighted combination
        """
        T = len(hidden_states)

        # Score each timestep: (B, 1, H', W') per step
        scores = [self.score_net(h) for h in hidden_states]
        scores = torch.stack(scores, dim=1)            # (B, T, 1, H', W')

        # Softmax across time dimension
        attn = F.softmax(scores, dim=1)                # (B, T, 1, H', W')

        # Stack hidden states: (B, T, C, H', W')
        h_stack = torch.stack(hidden_states, dim=1)    # (B, T, C, H', W')

        # Weighted sum across time
        # attn broadcasts over C dimension
        aggregated = (attn * h_stack).sum(dim=1)       # (B, C, H', W')

        return aggregated
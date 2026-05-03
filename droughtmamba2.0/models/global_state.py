# models/global_state.py

"""
Global Hydrological State Module.
Spatial mean of ConvGRU hidden maps -> GRU(64->32) for basin-scale memory.
Provides global conditioning signal s_T injected into the spatial decoder.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from typing import List


class GlobalHydrologicalState(nn.Module):

    def __init__(self, input_size: int = 64, hidden_size: int = 32):
        super().__init__()
        self.hidden_size = hidden_size
        self.gru = nn.GRU(input_size, hidden_size, num_layers=1, batch_first=True)

    def forward(self, all_h: List[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            all_h: list of T tensors (B, 64, H', W') from ConvGRU
        Returns:
            s_T: (B, 32) -- final global state for spatial conditioning
        """
        T = len(all_h)
        B = all_h[0].shape[0]

        # Spatial mean: (B, 64, H', W') -> (B, T, 64)
        z_bar = torch.stack([h.mean(dim=(2, 3)) for h in all_h], dim=1)

        global_out, _ = self.gru(z_bar)            # (B, T, 32)
        return global_out[:, -1, :]                # (B, 32) final state

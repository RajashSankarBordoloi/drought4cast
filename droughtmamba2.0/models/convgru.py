# models/convgru.py

"""
ConvGRU -- Convolutional Gated Recurrent Unit for spatio-temporal sequences.
Operates entirely on spatial feature maps -- no flattening or pooling.

Multi-layer support:
  Layer 1: processes encoded input sequence, captures basic temporal evolution
  Layer 2: processes layer 1's hidden states, captures second-order dynamics
           (e.g., "rate of drying is accelerating" vs "drying has stabilized")

Dropout applied BETWEEN layers only (not after last layer).

Input:  list of T tensors, each (B, C, H', W')
Output: z_final (B, hidden, H', W'), all_h list of T tensors from LAST layer
"""
from __future__ import annotations

import torch
import torch.nn as nn
from typing import List, Tuple


class ConvGRUCell(nn.Module):
    """Single ConvGRU cell: one timestep update."""

    def __init__(self, input_ch: int, hidden_ch: int,
                 kernel: int = 3, padding: int = 1):
        super().__init__()
        self.hidden_ch = hidden_ch
        combined = input_ch + hidden_ch

        # Gates: reset (r) and update (z)
        self.gate_conv = nn.Conv2d(combined, 2 * hidden_ch, kernel,
                                   padding=padding, bias=True)
        # Candidate hidden state
        self.cand_conv = nn.Conv2d(combined, hidden_ch, kernel,
                                   padding=padding, bias=True)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """x: (B, in, H', W')  h: (B, hid, H', W') -> h_next same shape."""
        combined = torch.cat([x, h], dim=1)
        gates = torch.sigmoid(self.gate_conv(combined))
        r, z = gates.chunk(2, dim=1)

        combined_r = torch.cat([x, r * h], dim=1)
        candidate = torch.tanh(self.cand_conv(combined_r))

        h_next = z * h + (1 - z) * candidate
        return h_next


class ConvGRU(nn.Module):
    """
    Multi-layer ConvGRU with recurrent dropout between layers.

    For num_layers=2:
      Layer 1 sees the encoded input sequence -> produces hidden sequence
      Layer 2 sees layer 1's hidden sequence -> produces refined hidden sequence
      Output comes from layer 2 (deepest temporal reasoning)
    """

    def __init__(self, input_ch: int, hidden_ch: int,
                 kernel: int = 3, padding: int = 1,
                 num_layers: int = 1, dropout: float = 0.1):
        super().__init__()
        self.hidden_ch = hidden_ch
        self.num_layers = num_layers
        self.dropout = dropout

        # Build cells: layer 0 takes input_ch, subsequent layers take hidden_ch
        self.cells = nn.ModuleList()
        for layer in range(num_layers):
            in_ch = input_ch if layer == 0 else hidden_ch
            self.cells.append(ConvGRUCell(in_ch, hidden_ch, kernel, padding))

        # Dropout between layers (not after last)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

    def forward(self, encoded: List[torch.Tensor]
                ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Args:
            encoded: list of T tensors, each (B, input_ch, H', W')
        Returns:
            z_final: (B, hidden_ch, H', W') -- last layer's final hidden state
            all_h:   list of T tensors from LAST layer (for attention + global state)
        """
        B = encoded[0].shape[0]
        H, W = encoded[0].shape[2], encoded[0].shape[3]
        device = encoded[0].device
        T = len(encoded)

        # Current layer's input sequence (starts as encoded, then each layer's output)
        layer_input = encoded

        for layer_idx, cell in enumerate(self.cells):
            # Fresh zero hidden state for this layer
            h = torch.zeros(B, self.hidden_ch, H, W, device=device)

            layer_output: List[torch.Tensor] = []

            for t in range(T):
                h = cell(layer_input[t], h)

                # Recurrent dropout: applied to hidden state during training
                # but NOT on the last layer (to keep final output clean)
                if self.training and self.dropout > 0 and layer_idx < self.num_layers - 1:
                    h_out = self.drop(h)
                else:
                    h_out = h

                layer_output.append(h_out)

            # This layer's output becomes next layer's input
            layer_input = layer_output

        # layer_input is now the last layer's hidden states
        z_final = layer_input[-1]              # (B, hidden_ch, H', W')
        all_h = layer_input                    # list of T, each (B, hidden_ch, H', W')

        return z_final, all_h
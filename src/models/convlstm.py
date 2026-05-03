"""
convlstm.py
ConvLSTM Tier-2 baseline for drought4cast.

Architecture
------------
Maps the flat pixel representation (N_pix=4949) onto the full (129, 135)
India grid, runs a multi-layer ConvLSTM over the spatial-temporal volume,
then gathers only valid land pixels for classification.

At each timestep the input is:
    - 13 spatial channels scattered onto the (H, W) grid (ocean = 0)
    - 8 teleconnection channels broadcast to every grid cell

A shared ConvLSTM stack processes the (B, T, C_in, H, W) volume.
The last hidden state is passed through a 1x1 conv classifier.
Valid land pixels are gathered back to flat format for loss/metrics.

This tests Hypothesis H1: does local spatial context (3x3 kernel = 0.75 deg)
improve over the pixel-independent PixelLSTM baseline?

Model signature: model(x_spat, x_tele) -> logits (B, N_pix, 3)
"""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path


# ── ConvLSTM CELL ────────────────────────────────────────────────────────────

class ConvLSTMCell(nn.Module):
    """
    Single ConvLSTM cell (Shi et al. 2015).
    Convolutional gates replace the fully-connected gates of a standard LSTM.
    """

    def __init__(self, input_dim: int, hidden_dim: int, kernel_size: int = 3):
        super().__init__()
        self.hidden_dim = hidden_dim
        pad = kernel_size // 2
        # Single conv for all 4 gates: input, forget, cell, output
        self.gates = nn.Conv2d(
            input_dim + hidden_dim, 4 * hidden_dim,
            kernel_size=kernel_size, padding=pad, bias=True,
        )

    def forward(self, x_t, h_prev, c_prev):
        """
        x_t    : (B, C_in, H, W)
        h_prev : (B, hidden_dim, H, W)
        c_prev : (B, hidden_dim, H, W)
        Returns: (h_next, c_next)
        """
        combined = torch.cat([x_t, h_prev], dim=1)
        gates = self.gates(combined)
        i, f, g, o = gates.chunk(4, dim=1)
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        g = torch.tanh(g)
        o = torch.sigmoid(o)
        c_next = f * c_prev + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, c_next

    def init_hidden(self, batch_size, height, width, device):
        return (
            torch.zeros(batch_size, self.hidden_dim, height, width, device=device),
            torch.zeros(batch_size, self.hidden_dim, height, width, device=device),
        )


# ── MULTI-LAYER ConvLSTM ─────────────────────────────────────────────────────

class ConvLSTMStack(nn.Module):
    """
    Multi-layer ConvLSTM. Each layer takes the hidden output of the previous layer
    as input at each timestep.
    """

    def __init__(
        self,
        input_dim:  int,
        hidden_dim: int,
        num_layers: int,
        kernel_size: int = 3,
        dropout:    float = 0.3,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim

        self.cells = nn.ModuleList()
        for layer in range(num_layers):
            in_dim = input_dim if layer == 0 else hidden_dim
            self.cells.append(ConvLSTMCell(in_dim, hidden_dim, kernel_size))

        # Dropout between layers (not after the last layer)
        self.dropout = nn.Dropout2d(dropout) if num_layers > 1 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, T, C_in, H, W)
        Returns: last hidden state from the final layer, (B, hidden_dim, H, W)
        """
        B, T, _, H, W = x.shape
        device = x.device

        # Process each layer
        layer_input = x
        for l_idx, cell in enumerate(self.cells):
            h, c = cell.init_hidden(B, H, W, device)
            h_seq = []
            for t in range(T):
                h, c = cell(layer_input[:, t], h, c)
                h_seq.append(h)
            # Stack hidden outputs for next layer: (B, T, hidden_dim, H, W)
            layer_input = torch.stack(h_seq, dim=1)
            # Apply dropout between layers (not after last)
            if l_idx < self.num_layers - 1:
                layer_input = self.dropout(
                    layer_input.reshape(B * T, self.hidden_dim, H, W)
                ).reshape(B, T, self.hidden_dim, H, W)

        # Return last timestep of final layer
        return h  # (B, hidden_dim, H, W)


# ── MAIN MODEL ───────────────────────────────────────────────────────────────

class ConvLSTMModel(nn.Module):
    """
    ConvLSTM drought severity classifier (Tier-2 baseline).

    Handles the flat-pixel <-> 2D-grid conversion internally.
    The mask_refined array must be provided to map between the two.

    Parameters
    ----------
    n_spatial_ch : int   Spatial input channels (default 13).
    n_telecon_ch : int   Teleconnection + month channels (default 8).
    n_classes    : int   Output classes (default 3).
    hidden_dim   : int   ConvLSTM hidden channels (default 64).
    num_layers   : int   Stacked ConvLSTM layers (default 2).
    kernel_size  : int   Conv kernel size (default 3 -> 0.75 deg).
    dropout      : float Dropout rate between layers and before head.
    mask_path    : str   Path to .npz file containing mask_refined.
                         If None, must call set_mask() before forward().
    """

    def __init__(
        self,
        n_spatial_ch: int   = 13,
        n_telecon_ch: int   = 8,
        n_classes:    int   = 3,
        hidden_dim:   int   = 64,
        num_layers:   int   = 2,
        kernel_size:  int   = 3,
        dropout:      float = 0.3,
        mask_path:    str   = None,
    ):
        super().__init__()
        self.n_spatial_ch = n_spatial_ch
        self.n_telecon_ch = n_telecon_ch
        self.n_classes    = n_classes
        self.hidden_dim   = hidden_dim
        input_dim         = n_spatial_ch + n_telecon_ch  # 21

        self.convlstm = ConvLSTMStack(
            input_dim   = input_dim,
            hidden_dim  = hidden_dim,
            num_layers  = num_layers,
            kernel_size = kernel_size,
            dropout     = dropout,
        )
        self.drop = nn.Dropout2d(dropout)
        self.head = nn.Conv2d(hidden_dim, n_classes, kernel_size=1)

        # Mask: registered as buffer (moves with .to(device), saved in state_dict)
        if mask_path is not None:
            self._load_mask(mask_path)
        else:
            # Placeholder — must call set_mask() before forward()
            self.register_buffer("mask", torch.zeros(1, dtype=torch.bool))
            self.register_buffer("flat_idx", torch.zeros(1, dtype=torch.long))
            self._grid_h, self._grid_w, self._n_pix = 0, 0, 0

    def _load_mask(self, npz_path: str):
        """Load mask_refined from the .npz file and register grid mapping buffers."""
        data = np.load(npz_path, allow_pickle=False)
        mask = data["mask_refined"]  # (H, W) bool
        self.set_mask(torch.from_numpy(mask))

    def set_mask(self, mask: torch.Tensor):
        """
        Set the land mask and compute flat<->grid index mapping.
        mask: (H, W) bool tensor — True for valid land pixels.
        """
        H, W = mask.shape
        self._grid_h = H
        self._grid_w = W
        self._n_pix  = int(mask.sum().item())

        # Register as buffers so they move with .to(device) and save/load
        self.register_buffer("mask", mask.bool())
        # Flat index of each valid pixel in the (H*W) flat grid
        self.register_buffer("flat_idx", torch.where(mask.reshape(-1))[0])

    def _scatter_to_grid(self, x_flat: torch.Tensor) -> torch.Tensor:
        """
        Map flat pixel tensor to 2D grid.
        x_flat : (B, ..., N_pix) — last dim is the pixel dimension
        Returns: (B, ..., H, W) with ocean pixels = 0
        """
        shape = x_flat.shape[:-1]  # everything except N_pix
        B_etc = shape.numel() if len(shape) > 0 else 1
        C_flat = x_flat.reshape(-1, self._n_pix)  # (B_etc, N_pix)

        grid = torch.zeros(
            B_etc, self._grid_h * self._grid_w,
            device=x_flat.device, dtype=x_flat.dtype,
        )
        grid[:, self.flat_idx] = C_flat
        grid = grid.reshape(*shape, self._grid_h, self._grid_w)
        return grid

    def _gather_from_grid(self, grid: torch.Tensor) -> torch.Tensor:
        """
        Extract valid land pixels from 2D grid.
        grid : (B, C, H, W)
        Returns: (B, C, N_pix)
        """
        B, C = grid.shape[:2]
        flat = grid.reshape(B, C, -1)           # (B, C, H*W)
        return flat[:, :, self.flat_idx]         # (B, C, N_pix)

    def forward(
        self,
        x_spat: torch.Tensor,
        x_tele: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        x_spat : (B, T, C_s, N_pix)  spatial features (flat pixel format)
        x_tele : (B, T, C_tc)        teleconnection features

        Returns
        -------
        logits : (B, N_pix, n_classes) unnormalised class scores per pixel
        """
        B, T, C_s, N = x_spat.shape

        # 1. Scatter spatial channels onto (H, W) grid
        #    x_spat: (B, T, C_s, N_pix) -> (B*T, C_s, N_pix) -> scatter -> (B*T, C_s, H, W)
        x_s = x_spat.reshape(B * T, C_s, N)
        # scatter each channel independently
        x_grid = torch.zeros(
            B * T, C_s, self._grid_h * self._grid_w,
            device=x_spat.device, dtype=x_spat.dtype,
        )
        x_grid[:, :, self.flat_idx] = x_s
        x_grid = x_grid.reshape(B, T, C_s, self._grid_h, self._grid_w)

        # 2. Broadcast teleconnection to every grid cell
        #    x_tele: (B, T, C_tc) -> (B, T, C_tc, H, W)
        C_tc = x_tele.shape[-1]
        x_t = x_tele.unsqueeze(-1).unsqueeze(-1)  # (B, T, C_tc, 1, 1)
        x_t = x_t.expand(-1, -1, -1, self._grid_h, self._grid_w)

        # 3. Concatenate: (B, T, C_s + C_tc, H, W)
        x = torch.cat([x_grid, x_t], dim=2)

        # 4. ConvLSTM forward -> last hidden state: (B, hidden_dim, H, W)
        h_last = self.convlstm(x)

        # 5. 1x1 conv classifier: (B, n_classes, H, W)
        logits_grid = self.head(self.drop(h_last))

        # 6. Gather valid pixels: (B, n_classes, N_pix) -> (B, N_pix, n_classes)
        logits_flat = self._gather_from_grid(logits_grid)  # (B, n_classes, N_pix)
        return logits_flat.permute(0, 2, 1)                # (B, N_pix, n_classes)


# ── SELF-TEST ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    torch.manual_seed(0)

    # Synthetic mask: 20x25 grid with ~200 valid pixels
    H_test, W_test = 20, 25
    mask = torch.rand(H_test, W_test) > 0.6  # ~40% land
    N_pix = int(mask.sum())

    B, T, C_s, C_tc = 2, 6, 13, 8
    H_dim = 32  # small for testing

    model = ConvLSTMModel(
        n_spatial_ch = C_s,
        n_telecon_ch = C_tc,
        n_classes    = 3,
        hidden_dim   = H_dim,
        num_layers   = 2,
        kernel_size  = 3,
        dropout      = 0.3,
    )
    model.set_mask(mask)

    # ── 1. Parameter count ────────────────────────────────────────────────
    n_params = sum(p.numel() for p in model.parameters())
    print(f"1. Parameter count (H={H_dim}): {n_params:,}")

    # ── 2. Output shape ──────────────────────────────────────────────────
    x_spat = torch.randn(B, T, C_s, N_pix)
    x_tele = torch.randn(B, T, C_tc)

    model.eval()
    with torch.no_grad():
        logits = model(x_spat, x_tele)
    assert logits.shape == (B, N_pix, 3), f"wrong shape: {logits.shape}"
    print(f"2. Output shape (N_pix={N_pix}): {tuple(logits.shape)}  OK")

    # ── 3. Gradient flow ─────────────────────────────────────────────────
    model.train()
    logits = model(x_spat, x_tele)
    targets = torch.randint(0, 3, (B, N_pix))
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, 3), targets.reshape(-1)
    )
    loss.backward()

    no_grad = [n for n, p in model.named_parameters() if p.grad is None]
    assert len(no_grad) == 0, f"no gradient for: {no_grad}"
    print(f"3. Gradient flow: all {sum(1 for _ in model.parameters())} params have grads  OK")

    # ── 4. Scatter/gather round-trip ─────────────────────────────────────
    x_test = torch.randn(B, C_s, N_pix)
    # Scatter to grid then gather back
    grid = torch.zeros(B, C_s, H_test * W_test, device=x_test.device)
    grid[:, :, model.flat_idx] = x_test
    grid = grid.reshape(B, C_s, H_test, W_test)
    recovered = model._gather_from_grid(grid)  # (B, C_s, N_pix)
    assert torch.allclose(recovered, x_test), "scatter/gather round-trip failed"
    print("4. Scatter -> gather round-trip: lossless  OK")

    # ── 5. Ocean pixels stay zero ────────────────────────────────────────
    ocean_mask = ~mask.reshape(-1)
    grid_flat = grid.reshape(B, C_s, -1)
    assert (grid_flat[:, :, ocean_mask] == 0).all(), "ocean pixels should be 0"
    print("5. Ocean pixels remain zero: OK")

    # ── 6. Mask buffer persistence ───────────────────────────────────────
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
        torch.save(model.state_dict(), f.name)
        state = torch.load(f.name, map_location="cpu", weights_only=False)
    assert "mask" in state, "mask not in state_dict"
    assert "flat_idx" in state, "flat_idx not in state_dict"
    assert state["mask"].shape == (H_test, W_test)
    import os; os.unlink(f.name)
    print("6. Mask/flat_idx saved in state_dict: OK")

    # ── 7. Real-size estimate ─────────────────────────────────────────────
    model_real = ConvLSTMModel(
        n_spatial_ch=13, n_telecon_ch=8, n_classes=3,
        hidden_dim=64, num_layers=2, kernel_size=3, dropout=0.3,
    )
    n_real = sum(p.numel() for p in model_real.parameters())
    print(f"7. Real config (H=64, L=2): {n_real:,} params")

    # ── 8. Trainer interface ─────────────────────────────────────────────
    preds = logits.argmax(dim=-1)
    assert preds.shape == (B, N_pix)
    print("8. Trainer interface (argmax -> preds): OK")

    print("\nAll convlstm.py checks passed.")

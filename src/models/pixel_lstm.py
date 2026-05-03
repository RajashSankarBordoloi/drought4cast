"""
pixel_lstm.py
Per-pixel LSTM baseline for drought4cast (Tier 1).

Architecture
------------
Each of the N_pix=4949 valid land pixels is treated as an independent time series.
At each timestep, the input vector is the concatenation of:
    - 13 spatial channels  (z-scored met vars + raw WD sin/cos)
    - 8 teleconnection ch  (6 z-scored indices + sin/cos forecast month)
Total input dim = 21.

A shared 2-layer LSTM processes each pixel's (seq_len, 21) sequence.
The last hidden state passes through dropout + linear head -> 3-class logits.

No spatial interaction between pixels. This is the simplest DL baseline,
representing "existing published SOTA" for India drought forecasting
(India TFT paper, 2025). Tier-2/3 models must beat this to justify
spatial modelling at monthly timescale (Hypothesis H1).

Model signature: model(x_spat, x_tele) -> logits (B, N_pix, 3)
"""

import torch
import torch.nn as nn


class PixelLSTM(nn.Module):
    """
    Per-pixel LSTM for 3-class drought severity classification.

    Parameters
    ----------
    n_spatial_ch : int   Spatial input channels (default 13).
    n_telecon_ch : int   Teleconnection + month channels (default 8).
    n_classes    : int   Output classes (default 3: SEV/MOD/ND).
    hidden_dim   : int   LSTM hidden state size (default 256).
    num_layers   : int   Stacked LSTM layers (default 2).
    dropout      : float Dropout between LSTM layers and before classifier.
    """

    def __init__(
        self,
        n_spatial_ch: int   = 13,
        n_telecon_ch: int   = 8,
        n_classes:    int   = 3,
        hidden_dim:   int   = 256,
        num_layers:   int   = 2,
        dropout:      float = 0.3,
    ):
        super().__init__()
        self.input_dim  = n_spatial_ch + n_telecon_ch
        self.hidden_dim = hidden_dim
        self.n_classes  = n_classes

        self.lstm = nn.LSTM(
            input_size  = self.input_dim,
            hidden_size = hidden_dim,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout if num_layers > 1 else 0.0,
        )
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, n_classes)

    def forward(
        self,
        x_spat: torch.Tensor,
        x_tele: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        x_spat : (B, T, C_s, N)  spatial features per pixel per timestep
        x_tele : (B, T, C_tc)    teleconnection features (shared across pixels)

        Returns
        -------
        logits : (B, N, n_classes) unnormalised class scores per pixel
        """
        B, T, C_s, N = x_spat.shape

        # (B, T, C_s, N) -> (B, N, T, C_s)
        x_s = x_spat.permute(0, 3, 1, 2)

        # Broadcast teleconnection to all pixels: (B, T, C_tc) -> (B, N, T, C_tc)
        x_t = x_tele.unsqueeze(1).expand(-1, N, -1, -1)

        # Concatenate per-pixel inputs: (B, N, T, input_dim)
        x = torch.cat([x_s, x_t], dim=-1)

        # Flatten pixel dim into batch for LSTM: (B*N, T, input_dim)
        x = x.reshape(B * N, T, self.input_dim)

        # LSTM forward
        out, _ = self.lstm(x)              # (B*N, T, hidden_dim)

        # Last timestep hidden state -> classify
        h_last = out[:, -1, :]             # (B*N, hidden_dim)
        logits = self.head(self.drop(h_last))  # (B*N, n_classes)

        return logits.reshape(B, N, self.n_classes)


# ── SELF-TEST ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    torch.manual_seed(0)

    # Default config values
    B, T, C_s, C_tc, N, H, L = 2, 6, 13, 8, 4949, 256, 2

    model = PixelLSTM(
        n_spatial_ch = C_s,
        n_telecon_ch = C_tc,
        n_classes    = 3,
        hidden_dim   = H,
        num_layers   = L,
        dropout      = 0.3,
    )

    # ── 1. Parameter count ────────────────────────────────────────────────────
    n_params = sum(p.numel() for p in model.parameters())
    print(f"1. Parameter count: {n_params:,}")
    # LSTM layer 1: 4*H*(input_dim + H + 2) = 4*256*(21+256+2) = 285,696
    # LSTM layer 2: 4*H*(H + H + 2)         = 4*256*(512+2)    = 526,336
    # Head: H*3 + 3 = 771
    # Total: 812,803
    assert 800_000 < n_params < 850_000, f"unexpected param count: {n_params}"
    print("   ~813K params: OK")

    # ── 2. Output shape ──────────────────────────────────────────────────────
    # Use small N for speed
    N_small = 50
    x_spat = torch.randn(B, T, C_s, N_small)
    x_tele = torch.randn(B, T, C_tc)

    model.eval()
    with torch.no_grad():
        logits = model(x_spat, x_tele)

    assert logits.shape == (B, N_small, 3), f"wrong shape: {logits.shape}"
    print(f"2. Output shape (B={B}, N={N_small}): {tuple(logits.shape)}  OK")

    # ── 3. Gradient flow ─────────────────────────────────────────────────────
    model.train()
    x_spat.requires_grad_(False)
    logits = model(x_spat, x_tele)
    targets = torch.randint(0, 3, (B, N_small))
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, 3), targets.reshape(-1)
    )
    loss.backward()

    # Check all parameters have gradients
    no_grad = [n for n, p in model.named_parameters() if p.grad is None]
    assert len(no_grad) == 0, f"no gradient for: {no_grad}"
    print(f"3. Gradient flow: all {sum(1 for _ in model.parameters())} params have grads  OK")

    # ── 4. Full-size forward pass (CPU, no grad) ────────────────────────────
    print(f"4. Full-size forward (B={B}, N={N}): ", end="", flush=True)
    model.eval()
    x_spat_full = torch.randn(B, T, C_s, N)
    x_tele_full = torch.randn(B, T, C_tc)
    with torch.no_grad():
        logits_full = model(x_spat_full, x_tele_full)
    assert logits_full.shape == (B, N, 3), f"wrong shape: {logits_full.shape}"
    print(f"{tuple(logits_full.shape)}  OK")

    # ── 5. Trainer interface compatibility ───────────────────────────────────
    # Simulate what Trainer._train_epoch does
    print("5. Trainer interface check: ", end="")
    model.train()
    logits = model(x_spat, x_tele)
    preds  = logits.argmax(dim=-1)   # (B, N_small)
    assert preds.shape == (B, N_small)
    print("argmax -> preds shape OK")

    print("\nAll pixel_lstm.py checks passed.")

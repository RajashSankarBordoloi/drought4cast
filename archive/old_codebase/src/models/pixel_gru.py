"""
pixel_gru.py
Per-pixel GRU baseline for drought4cast (Tier 1).

Architecture
------------
Identical to PixelLSTM but uses GRU cells instead of LSTM.
GRU has fewer parameters (no cell state) and often trains faster on short sequences.
Serves as an ablation to test whether LSTM's cell state adds value at seq_len<=12.

Model signature: model(x_spat, x_tele) -> logits (B, N_pix, 3)
"""

import torch
import torch.nn as nn


class PixelGRU(nn.Module):
    """
    Per-pixel GRU for 3-class drought severity classification.

    Parameters
    ----------
    n_spatial_ch : int   Spatial input channels (default 13).
    n_telecon_ch : int   Teleconnection + month channels (default 8).
    n_classes    : int   Output classes (default 3: SEV/MOD/ND).
    hidden_dim   : int   GRU hidden state size (default 256).
    num_layers   : int   Stacked GRU layers (default 2).
    dropout      : float Dropout between GRU layers and before classifier.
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

        self.gru = nn.GRU(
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

        x_s = x_spat.permute(0, 3, 1, 2)                    # (B, N, T, C_s)
        x_t = x_tele.unsqueeze(1).expand(-1, N, -1, -1)     # (B, N, T, C_tc)
        x   = torch.cat([x_s, x_t], dim=-1)                 # (B, N, T, input_dim)
        x   = x.reshape(B * N, T, self.input_dim)           # (B*N, T, input_dim)

        out, _ = self.gru(x)                                 # (B*N, T, hidden_dim)
        h_last = out[:, -1, :]                               # (B*N, hidden_dim)
        logits = self.head(self.drop(h_last))                # (B*N, n_classes)

        return logits.reshape(B, N, self.n_classes)


# ── SELF-TEST ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    torch.manual_seed(0)

    B, T, C_s, C_tc, N = 2, 6, 13, 8, 4949

    model = PixelGRU(n_spatial_ch=C_s, n_telecon_ch=C_tc, hidden_dim=256, num_layers=2)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"1. Parameter count: {n_params:,}")
    # GRU layer 1: 3*H*(input_dim + H) + 3*H*2 = 3*256*(21+256) + 1536 = 213,504 + 1536
    # GRU layer 2: 3*H*(H + H) + 3*H*2 = 3*256*512 + 1536 = 393,216 + 1536
    # Head: 256*3 + 3 = 771
    # Total: ~610K
    assert 550_000 < n_params < 680_000, f"unexpected param count: {n_params}"
    print(f"   {n_params:,} params: OK")

    N_small = 50
    x_spat = torch.randn(B, T, C_s, N_small)
    x_tele = torch.randn(B, T, C_tc)

    model.eval()
    with torch.no_grad():
        logits = model(x_spat, x_tele)
    assert logits.shape == (B, N_small, 3), f"wrong shape: {logits.shape}"
    print(f"2. Output shape: {tuple(logits.shape)}  OK")

    model.train()
    logits = model(x_spat, x_tele)
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, 3), torch.randint(0, 3, (B * N_small,))
    )
    loss.backward()
    no_grad = [n for n, p in model.named_parameters() if p.grad is None]
    assert not no_grad, f"no gradient for: {no_grad}"
    print(f"3. Gradient flow: OK")

    print("\nAll pixel_gru.py checks passed.")

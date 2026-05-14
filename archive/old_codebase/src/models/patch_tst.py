"""
patch_tst.py
Per-pixel PatchTST baseline for drought4cast (Tier 1).

Architecture
------------
Adapted from: Nie et al. (2023), "A Time Series is Worth 64 Words: Long-term
Forecasting with Transformers." ICLR 2023.

Modifications for drought forecasting (classification, short sequences):
- Channel-dependent (CD) patching: full input vector patched along time axis.
  At seq_len=6, overlapping patches (patch_len=2, stride=1) give 5 patch tokens.
- Learned positional encoding (rather than fixed sinusoidal) for short sequences.
- Mean pooling across patch tokens (rather than [CLS] token) for classification.

Model signature: model(x_spat, x_tele) -> logits (B, N_pix, 3)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchTST(nn.Module):
    """
    Per-pixel PatchTST for 3-class drought severity classification.

    Parameters
    ----------
    n_spatial_ch : int   Spatial input channels (default 13).
    n_telecon_ch : int   Teleconnection + month channels (default 8).
    n_classes    : int   Output classes (default 3: SEV/MOD/ND).
    patch_len    : int   Patch length in timesteps (default 2).
    stride       : int   Patch stride (default 1 → overlapping patches).
    d_model      : int   Transformer embedding dimension (default 64).
    n_heads      : int   Multi-head attention heads (default 4; d_model must be divisible).
    n_layers     : int   Transformer encoder layers (default 2).
    d_ff         : int   Feed-forward intermediate size (default 128).
    dropout      : float Dropout on embeddings, attention, and before classifier.
    seq_len      : int   Expected input sequence length (default 6).
    """

    def __init__(
        self,
        n_spatial_ch: int   = 13,
        n_telecon_ch: int   = 8,
        n_classes:    int   = 3,
        patch_len:    int   = 2,
        stride:       int   = 1,
        d_model:      int   = 64,
        n_heads:      int   = 4,
        n_layers:     int   = 2,
        d_ff:         int   = 128,
        dropout:      float = 0.1,
        seq_len:      int   = 6,
    ):
        super().__init__()
        self.input_dim = n_spatial_ch + n_telecon_ch
        self.n_classes = n_classes
        self.patch_len = patch_len
        self.stride    = stride
        self.seq_len   = seq_len

        # Number of patches (with possible padding)
        n_patches = max(1, (seq_len - patch_len) // stride + 1)
        self.n_patches = n_patches

        # Patch embedding: patch_len * input_dim → d_model
        patch_dim = patch_len * self.input_dim
        self.patch_embed = nn.Linear(patch_dim, d_model)

        # Learned positional encoding
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model       = d_model,
            nhead         = n_heads,
            dim_feedforward = d_ff,
            dropout       = dropout,
            activation    = "gelu",
            batch_first   = True,
            norm_first    = True,   # Pre-LN (more stable for small datasets)
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, n_classes)

    def _patch(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract overlapping patches from time series.

        Parameters
        ----------
        x : (batch, T, input_dim)

        Returns
        -------
        patches : (batch, n_patches, patch_len * input_dim)
        """
        B, T, D = x.shape
        patches = []
        for i in range(0, T - self.patch_len + 1, self.stride):
            patch = x[:, i : i + self.patch_len, :]    # (B, patch_len, D)
            patches.append(patch.reshape(B, -1))        # (B, patch_len * D)
        return torch.stack(patches, dim=1)              # (B, n_patches, patch_dim)

    def forward(
        self,
        x_spat: torch.Tensor,
        x_tele: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        x_spat : (B, T, C_s, N)
        x_tele : (B, T, C_tc)

        Returns
        -------
        logits : (B, N, n_classes)
        """
        B, T, C_s, N = x_spat.shape

        x_s = x_spat.permute(0, 3, 1, 2)                    # (B, N, T, C_s)
        x_t = x_tele.unsqueeze(1).expand(-1, N, -1, -1)     # (B, N, T, C_tc)
        x   = torch.cat([x_s, x_t], dim=-1)                 # (B, N, T, input_dim)
        x   = x.reshape(B * N, T, self.input_dim)           # (B*N, T, input_dim)

        # Patchify: (B*N, T, input_dim) → (B*N, n_patches, patch_dim)
        patches = self._patch(x)                             # (B*N, n_patches, patch_dim)

        # Embed + positional encoding
        z = self.patch_embed(patches) + self.pos_embed       # (B*N, n_patches, d_model)

        # Transformer encoder
        z = self.transformer(z)                              # (B*N, n_patches, d_model)
        z = self.norm(z)

        # Mean pooling across patch tokens
        z = z.mean(dim=1)                                    # (B*N, d_model)
        logits = self.head(self.drop(z))                     # (B*N, n_classes)

        return logits.reshape(B, N, self.n_classes)


# ── SELF-TEST ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    torch.manual_seed(0)

    B, T, C_s, C_tc, N = 2, 6, 13, 8, 4949

    model = PatchTST(n_spatial_ch=C_s, n_telecon_ch=C_tc, seq_len=T)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"1. Parameter count: {n_params:,}")
    print(f"   n_patches: {model.n_patches}")
    assert 10_000 < n_params < 300_000, f"unexpected param count: {n_params}"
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
    print("3. Gradient flow: OK")

    print("\nAll patch_tst.py checks passed.")

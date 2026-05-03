"""
pixel_mamba.py
Per-pixel Mamba (S6 SSM) baseline for drought4cast (Tier 1).

Architecture
------------
Uses the official mamba-ssm package (Gu & Dao, 2023) with CUDA triton kernels.
Install: pip install mamba-ssm  (Linux / institute cluster with CUDA >= 11.6)

One MambaBlock (pre-norm residual) per layer:
    x → LayerNorm → Mamba(d_model, d_state, d_conv, expand) → Dropout → + residual

The Mamba layer handles internally:
    in_proj → short depthwise conv → SiLU → selective SSM (S6) → gate → out_proj

Last timestep hidden state → linear classifier → logits.

References
----------
  Gu, A. & Dao, T. (2023). Mamba: Linear-time sequence modeling with selective
  state spaces. arXiv:2312.00752.

Model signature: model(x_spat, x_tele) -> logits (B, N_pix, 3)
"""

import torch
import torch.nn as nn

try:
    from mamba_ssm import Mamba
    _MAMBA_AVAILABLE = True
except ImportError:
    _MAMBA_AVAILABLE = False


def _check_mamba():
    if not _MAMBA_AVAILABLE:
        raise ImportError(
            "mamba-ssm is not installed or not importable in this environment.\n"
            "On the institute cluster: pip install mamba-ssm\n"
            "Requires Linux + CUDA >= 11.6."
        )


class _MambaBlock(nn.Module):
    """
    Pre-norm residual Mamba block.

        out = x + Dropout(Mamba(LayerNorm(x)))

    Parameters
    ----------
    d_model : int   Input/output dimension.
    d_state : int   SSM state size (default 16).
    d_conv  : int   Depthwise conv kernel (default 4).
    expand  : int   Inner expansion factor — d_inner = d_model * expand (default 2).
    dropout : float Post-Mamba dropout.
    """

    def __init__(
        self,
        d_model: int,
        d_state: int  = 16,
        d_conv:  int  = 4,
        expand:  int  = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        _check_mamba()
        self.norm  = nn.LayerNorm(d_model)
        self.mamba = Mamba(
            d_model = d_model,
            d_state = d_state,
            d_conv  = d_conv,
            expand  = expand,
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, d_model)
        return x + self.drop(self.mamba(self.norm(x)))


class PixelMamba(nn.Module):
    """
    Per-pixel Mamba SSM for 3-class drought severity classification.

    Parameters
    ----------
    n_spatial_ch : int   Spatial input channels (default 13).
    n_telecon_ch : int   Teleconnection + month channels (default 8).
    n_classes    : int   Output classes (default 3: SEV/MOD/ND).
    d_model      : int   Model dimension (default 128).
    d_state      : int   SSM state dimension (default 16).
    d_conv       : int   Depthwise conv kernel size (default 4).
    expand       : int   Inner expansion factor (default 2).
    n_layers     : int   Number of Mamba blocks (default 1).
    dropout      : float Dropout within blocks and before classifier.
    """

    def __init__(
        self,
        n_spatial_ch: int   = 13,
        n_telecon_ch: int   = 8,
        n_classes:    int   = 3,
        d_model:      int   = 128,
        d_state:      int   = 16,
        d_conv:       int   = 4,
        expand:       int   = 2,
        n_layers:     int   = 1,
        dropout:      float = 0.1,
    ):
        super().__init__()
        self.input_dim = n_spatial_ch + n_telecon_ch
        self.n_classes = n_classes

        self.input_proj = nn.Linear(self.input_dim, d_model)

        self.blocks = nn.ModuleList([
            _MambaBlock(d_model, d_state, d_conv, expand, dropout)
            for _ in range(n_layers)
        ])

        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, n_classes)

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

        x = self.input_proj(x)                              # (B*N, T, d_model)

        for block in self.blocks:
            x = block(x)                                    # (B*N, T, d_model)

        h_last = self.norm(x[:, -1, :])                     # (B*N, d_model)
        logits = self.head(self.drop(h_last))               # (B*N, n_classes)

        return logits.reshape(B, N, self.n_classes)


# ── SELF-TEST ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    _check_mamba()
    torch.manual_seed(0)

    B, T, C_s, C_tc, N = 2, 6, 13, 8, 4949

    model = PixelMamba(n_spatial_ch=C_s, n_telecon_ch=C_tc, d_model=128, d_state=16, n_layers=1)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"1. Parameter count: {n_params:,}")
    assert 50_000 < n_params < 500_000, f"unexpected param count: {n_params}"
    print(f"   {n_params:,} params: OK")

    N_small = 50
    x_spat = torch.randn(B, T, C_s, N_small).cuda()
    x_tele = torch.randn(B, T, C_tc).cuda()
    model = model.cuda()

    model.eval()
    with torch.no_grad():
        logits = model(x_spat, x_tele)
    assert logits.shape == (B, N_small, 3), f"wrong shape: {logits.shape}"
    print(f"2. Output shape: {tuple(logits.shape)}  OK")

    model.train()
    logits = model(x_spat, x_tele)
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, 3), torch.randint(0, 3, (B * N_small,)).cuda()
    )
    loss.backward()
    no_grad = [n for n, p in model.named_parameters() if p.grad is None]
    assert not no_grad, f"no gradient for: {no_grad}"
    print("3. Gradient flow: OK")

    x_spat12 = torch.randn(B, 12, C_s, N_small).cuda()
    x_tele12 = torch.randn(B, 12, C_tc).cuda()
    with torch.no_grad():
        out12 = model(x_spat12, x_tele12)
    assert out12.shape == (B, N_small, 3)
    print("4. Variable seq_len (12): OK")

    print("\nAll pixel_mamba.py checks passed.")

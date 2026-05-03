# models/mamba_block.py

"""
Pure-PyTorch Mamba (S6 selective SSM) building blocks.

No external dependencies — works without the mamba-ssm CUDA package.
The selective scan is implemented as a sequential loop over T timesteps,
which is efficient for short sequences (T=6 used in this project).

Components
----------
SelectiveSSM  — input-dependent S6 state-space model core
MambaBlock    — pre-norm residual block: depthwise-conv → SiLU → SSM → gate

Reference:
  Gu, A. & Dao, T. (2023). Mamba: Linear-time sequence modeling with selective
  state spaces. arXiv:2312.00752.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SelectiveSSM(nn.Module):
    """
    Input-dependent (selective) state-space model — the S6 core of Mamba.

    Continuous SSM:  h'(t) = A h(t) + B(t) x(t);  y(t) = C(t) h(t) + D x(t)
    Discretised via zero-order hold (ZOH):
        Ā_t = exp(Δ_t ⊗ A)
        B̄_t = Δ_t ⊗ B_t
        h_t  = Ā_t h_{t-1} + B̄_t x_t
        y_t  = C_t^T h_t + D x_t

    A is diagonal (shared across channels), B/C/Δ are input-dependent.

    Parameters
    ----------
    d_inner : int   Channel dimension of input/output (= d_model × expand).
    d_state : int   SSM hidden-state size N (default 16).
    """

    def __init__(self, d_inner: int, d_state: int = 16):
        super().__init__()
        self.d_inner = d_inner
        self.d_state = d_state

        # A — diagonal, log-parameterised for stability.
        # Initialised as A_n = n → A = -(1, 2, ..., N), giving stable decay.
        A_init = torch.log(
            torch.arange(1, d_state + 1, dtype=torch.float32)
        )
        self.A_log = nn.Parameter(A_init)

        # D — per-channel direct skip (initialised to 1)
        self.D = nn.Parameter(torch.ones(d_inner))

        # Input-dependent projections (B, C → d_state; Δ → d_inner)
        self.B_proj = nn.Linear(d_inner, d_state, bias=False)
        self.C_proj = nn.Linear(d_inner, d_state, bias=False)

        # Δ projection; bias initialised so softplus(bias) ≈ 1
        self.delta_proj = nn.Linear(d_inner, d_inner, bias=True)
        nn.init.constant_(
            self.delta_proj.bias,
            math.log(math.exp(1.0) - 1.0),   # softplus^{-1}(1) ≈ 0.541
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, L, d_inner)
        Returns : (B, L, d_inner)
        """
        B, L, D = x.shape
        N = self.d_state

        A = -torch.exp(self.A_log)   # (N,) — negative for stable decay

        # Compute input-dependent B, C, Δ for all timesteps in parallel
        B_ssm = self.B_proj(x)                     # (B, L, N)
        C_ssm = self.C_proj(x)                     # (B, L, N)
        delta  = F.softplus(self.delta_proj(x))    # (B, L, D)

        # Sequential selective scan — memory-efficient (only (B, D, N) live at once)
        h = x.new_zeros(B, D, N)    # (B, D, N) — running hidden state
        ys: list = []

        for t in range(L):
            # dA[b, d, n] = exp(delta[b,t,d] · A[n])
            dA = torch.exp(
                delta[:, t, :].unsqueeze(-1) * A   # (B, D, 1) × (N,) → (B, D, N)
            )
            # dB[b, d, n] = delta[b,t,d] · B[b,t,n]
            dB = (
                delta[:, t, :].unsqueeze(-1)        # (B, D, 1)
                * B_ssm[:, t, :].unsqueeze(-2)      # (B, 1, N)
            )                                        # → (B, D, N)

            # State update
            h = dA * h + dB * x[:, t, :].unsqueeze(-1)    # (B, D, N)

            # Output: y_t = C_t^T h_t + D x_t
            y_t = (h * C_ssm[:, t, :].unsqueeze(-2)).sum(-1)  # (B, D)
            y_t = y_t + self.D * x[:, t, :]                    # skip connection
            ys.append(y_t)

        return torch.stack(ys, dim=1)   # (B, L, D)


class MambaBlock(nn.Module):
    """
    Full Mamba residual block (pre-norm variant):

        x → LayerNorm
          → in_proj → split (x_branch, z_gate)
          → depthwise Conv1d → SiLU            [causal local mixing over time]
          → SelectiveSSM                        [long-range selective memory]
          → x_ssm · SiLU(z_gate)               [gating]
          → out_proj
          → + residual

    Parameters
    ----------
    d_model : int   Input/output feature dimension.
    d_state : int   SSM state size N (default 16).
    d_conv  : int   Depthwise conv kernel over the time axis (default 4).
    expand  : int   Inner expansion; d_inner = d_model × expand (default 2).
    dropout : float Post-block dropout applied to the residual update (default 0.1).
    """

    def __init__(
        self,
        d_model: int,
        d_state: int   = 16,
        d_conv:  int   = 4,
        expand:  int   = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_inner = d_model * expand

        self.norm = nn.LayerNorm(d_model)

        # Project to SSM branch + gate (combined for efficiency)
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)

        # Short causal depthwise conv over the time axis
        # padding = d_conv - 1 on the left only (trimmed after) → causal
        self.conv1d = nn.Conv1d(
            self.d_inner, self.d_inner,
            kernel_size=d_conv,
            padding=d_conv - 1,
            groups=self.d_inner,
            bias=True,
        )

        # Selective SSM core
        self.ssm = SelectiveSSM(d_inner=self.d_inner, d_state=d_state)

        # Output projection back to d_model
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, L, d_model)
        Returns : (B, L, d_model)
        """
        residual = x
        x_n = self.norm(x)

        # Project and split into SSM branch + gate
        xz = self.in_proj(x_n)             # (B, L, 2 × d_inner)
        x_br, z = xz.chunk(2, dim=-1)      # each (B, L, d_inner)

        # Causal depthwise conv over time (channel-first for Conv1d)
        x_br = x_br.transpose(1, 2)                          # (B, d_inner, L)
        x_br = self.conv1d(x_br)[..., :x_br.shape[-1]]      # trim to L (causal)
        x_br = x_br.transpose(1, 2)                          # (B, L, d_inner)
        x_br = F.silu(x_br)

        # Selective SSM
        y = self.ssm(x_br)                  # (B, L, d_inner)

        # Gating + output projection
        y = y * F.silu(z)                   # elementwise gate
        y = self.out_proj(y)                # (B, L, d_model)

        return residual + self.drop(y)

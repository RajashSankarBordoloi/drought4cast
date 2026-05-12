# models/v5_lead_conditioned.py

"""
V5LeadConditioned — lead-folding multi-task drought forecasting model.

Key ideas vs V4:
  - Lead-folding: 3 modified copies of x built inside forward(), stacked into a
    3B batch so the entire shared encoder runs ONCE while being fully lead-aware.
    No weight duplication; ~3× compute.
  - Persistence decay: channels 13-16 (drought-state history + SMP) multiplied
    by hand-set constants [1.0, 0.5, 0.1] per lead to structurally discourage
    the persistence shortcut at longer leads.
  - Forecast-month correction: channels 23-24 (sin/cos of lead=1 forecast month)
    rotated by (lead-1) calendar months via closed-form trig — no extra dataset
    info needed.
  - Per-lead embedding: 32-d vector added to every timestep's features so each
    lead sees its own learned context throughout the encoder.
  - Per-lead Kalman eps: 3 scalars replacing the shared scalar in DroughtNetV2,
    letting each lead learn its own recent-vs-long-term balance.
  - Climate memory stream: a small Mamba over x_tc12 (6 TC channels × 12 months)
    injected via a learned gate — addresses the onset failure mode where ENSO/IOD
    precursors fall outside the 6-month spatial window.
  - 3 lead-conditioned heads + Kendall uncertainty weighting (same as V4).

Training API: MultiTaskTrainer with batch (x, x_tc12, y1, y2, y3).
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict

from config import CRISPConfig
from models.v2_drought_net import DroughtNetV2
from models.temporal_mamba import _MAMBA_AVAILABLE

try:
    from mamba_ssm import Mamba as MambaSSM
except ImportError:
    MambaSSM = None

# Hand-set persistence decay per lead — NOT learned.
# lead=1: full signal; lead=2: half; lead=3: nearly zeroed.
# Calibrated to onset failure: ch 13-16 show "no drought" in all hard onset
# windows, so keeping them at full strength actively misleads at lead=3.
PERSIST_DECAY = [1.0, 0.5, 0.1]


class ClimateMambaBlock(nn.Module):
    """
    Mamba SSM for global scalar sequences — no spatial dims.

    Input:  (B, T, C)
    Output: (B, T, C)  — full sequence with pre-norm residual

    Caller takes the last step [-1] as the climate context vector H_tc.
    """

    def __init__(
        self,
        d_model: int   = 32,
        d_state: int   = 16,
        d_conv:  int   = 4,
        expand:  int   = 1,
        dropout: float = 0.15,
    ):
        super().__init__()
        if not _MAMBA_AVAILABLE or MambaSSM is None:
            raise ImportError(
                "mamba_ssm is required for ClimateMambaBlock.\n"
                "Install: pip install mamba-ssm  (requires CUDA >= 11.6)"
            )
        self.norm  = nn.LayerNorm(d_model)
        self.mamba = MambaSSM(d_model=d_model, d_state=d_state,
                              d_conv=d_conv, expand=expand)
        self.drop  = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, C) -> (B, T, C)"""
        return x + self.drop(self.mamba(self.norm(x)))


class V5LeadConditioned(DroughtNetV2):
    """
    Lead-folding multi-task model extending DroughtNetV2 (v3_temporal backbone).

    forward(x, x_tc12) -> {"logits_1", "logits_2", "logits_3"}

    x      : (B, 31, T=6, H=129, W=135)  — shared input, lead=1 fc-month encoding
    x_tc12 : (B, 6, 12)                  — 6 TC channels × 12 months (t-11 … t)
    """

    def __init__(self, cfg: CRISPConfig, use_climate_stream: bool = True,
                 tc_gate_init: float = 0.0):
        super().__init__(cfg)   # builds feat_proj, temporal_mamba, local_refine,
                                # pixel_proj, persist_proj, fuse_conv, etc.

        D = cfg.enc_block1_out  # 32
        self.use_climate_stream = use_climate_stream

        # Remove parent's single head and scalar Kalman eps
        del self.head
        del self.log_eps        # parent: nn.Parameter(zeros(1)); replaced below

        # Per-lead encoder embedding: 32-d vector added at every timestep
        self.lead_emb = nn.Parameter(torch.empty(3, D).normal_(0, 0.02))

        # Per-lead Kalman eps (replaces shared scalar): init=0 -> eps=1 -> equal streams
        self.log_eps = nn.Parameter(torch.zeros(3))

        # Climate memory stream (optional — ablation toggle)
        if self.use_climate_stream:
            self.tc_proj       = nn.Linear(6, D)
            self.climate_mamba = ClimateMambaBlock(d_model=D, d_state=cfg.mamba_d_state,
                                                   d_conv=cfg.mamba_d_conv, expand=1)
            # Gate initialised to 0 -> sigmoid(0) = 0.5: forces the climate stream to
            # contribute from epoch 1, breaking the chicken-and-egg deadlock where a
            # dormant gate prevents the Mamba from ever learning useful TC patterns.
            self.tc_gate = nn.Parameter(torch.tensor(tc_gate_init))

        # 3 lead-conditioned classification heads
        self.heads = nn.ModuleList([
            nn.Conv2d(D, cfg.n_classes, kernel_size=1)
            for _ in range(3)
        ])

        # Kendall uncertainty weighting: initialize near loss-optimal values.
        # At optimum: log_var_l = log(L_l) / 2. Empirical losses from seed-42
        # run (ep 15 train): L1≈0.474, L2≈0.571, L3≈0.606 → [-0.37, -0.28, -0.25].
        # Starting here avoids 20+ epochs of suboptimal equal-weight gradients.
        self.log_vars = nn.Parameter(torch.tensor([-0.37, -0.28, -0.25]))

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor,
                x_tc12: torch.Tensor | None = None) -> Dict[str, torch.Tensor]:
        """
        x      : (B, 31, T=6, H, W)
        x_tc12 : (B, 6, 12)
        Returns dict {"logits_1", "logits_2", "logits_3"} each (B, 3, H, W).
        """
        B, C, T, H, W = x.shape

        # ── Step 1: build 3 lead-modified inputs ──────────────────────────────
        x_leads = []
        for l_idx, decay in enumerate(PERSIST_DECAY):
            x_l = x.clone()

            # Persistence decay on ch 13-16 (drought-state one-hot + SMP)
            x_l[:, 13:17] = x[:, 13:17] * decay

            # Forecast-month correction: rotate ch 23-24 by (l_idx) calendar months
            # (x was built with lead=1 month; lead=2 needs +1m, lead=3 needs +2m)
            if l_idx > 0:
                delta   = 2.0 * math.pi * l_idx / 12.0
                sin_l1  = x[:, 23]                     # (B, T, H, W)
                cos_l1  = x[:, 24]
                x_l[:, 23] = sin_l1 * math.cos(delta) + cos_l1 * math.sin(delta)
                x_l[:, 24] = cos_l1 * math.cos(delta) - sin_l1 * math.sin(delta)

            x_leads.append(x_l)

        # ── Step 2: fold into 3B batch ─────────────────────────────────────────
        x_all = torch.cat(x_leads, dim=0)               # (3B, 31, T, H, W)

        # ── Step 3: shared feat_proj per timestep ──────────────────────────────
        encoded = [
            self.feat_proj(x_all[:, :, t_idx])          # (3B, 32, H, W)
            for t_idx in range(T)
        ]

        # ── Step 4: add per-lead embedding to every timestep ──────────────────
        # lead_emb: (3, 32) -> repeat B times -> (3B, 32) -> broadcast (3B, 32, 1, 1)
        emb = (self.lead_emb
               .repeat_interleave(B, dim=0)
               .unsqueeze(-1).unsqueeze(-1))             # (3B, 32, 1, 1)
        encoded = [e + emb for e in encoded]

        # ── Step 5: two-stream temporal Mamba with per-lead Kalman eps ─────────
        z_long,   _ = self.temporal_mamba(encoded)          # (3B, 32, H, W)
        z_recent, _ = self.temporal_mamba_recent(encoded[-3:])  # (3B, 32, H, W)

        z_attn = torch.empty_like(z_long)
        for l_idx in range(3):
            eps_l = torch.exp(self.log_eps[l_idx])
            s, e  = l_idx * B, (l_idx + 1) * B
            z_attn[s:e] = (z_recent[s:e] + eps_l * z_long[s:e]) / (1.0 + eps_l)

        # ── Step 6: local refine → pixel_proj → persist → fuse ────────────────
        spatial_local = z_attn + self.local_refine(z_attn)  # (3B, 32, H, W)

        h_pixel = self.pixel_proj(spatial_local)             # (3B, 64, H, W)
        h       = h_pixel                                    # patch_transformer skipped

        # Persistence channels at last timestep (already decayed in x_all)
        persist = x_all[:, 13:17, -1, :, :]                 # (3B, 4, H, W)
        persist = self.persist_proj(persist)                 # (3B, 32, H, W)

        h_fused = self.fuse_conv(torch.cat([h, persist], dim=1))  # (3B, 32, H, W)

        # ── Step 7: climate memory stream (optional) ──────────────────────────
        if self.use_climate_stream:
            # x_tc12: (B, 6, 12) -> permute -> (B, 12, 6) -> tc_proj -> (B, 12, 32)
            tc_seq  = self.tc_proj(x_tc12.permute(0, 2, 1))     # (B, 12, 32)
            H_tc    = self.climate_mamba(tc_seq)[:, -1, :]       # (B, 32) — last step
            H_tc_sp = H_tc.unsqueeze(-1).unsqueeze(-1)           # (B, 32, 1, 1)
            gate    = torch.sigmoid(self.tc_gate)                # scalar = 0.5 at init

            for l_idx in range(3):
                s, e = l_idx * B, (l_idx + 1) * B
                h_fused[s:e] = h_fused[s:e] + gate * H_tc_sp

        # ── Step 8: unfold and route to per-lead heads ────────────────────────
        return {
            "logits_1": self.heads[0](h_fused[0:B]),         # (B, 3, H, W)
            "logits_2": self.heads[1](h_fused[B:2*B]),
            "logits_3": self.heads[2](h_fused[2*B:3*B]),
        }


def build_v5(cfg: CRISPConfig, use_climate_stream: bool = True,
             tc_gate_init: float = 0.0) -> V5LeadConditioned:
    """
    Instantiate V5LeadConditioned with v3_temporal backbone settings.
    Caller must have set:
      cfg.use_two_stream        = True
      cfg.use_patch_transformer = False
      cfg.use_hilbert_spatial   = False
    """
    assert cfg.use_two_stream,             "V5 requires use_two_stream=True"
    assert not cfg.use_patch_transformer,  "V5 requires use_patch_transformer=False"
    assert not cfg.use_hilbert_spatial,    "V5 requires use_hilbert_spatial=False"
    return V5LeadConditioned(cfg, use_climate_stream=use_climate_stream,
                             tc_gate_init=tc_gate_init)


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

def _smoke_test():
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    from config import CRISPConfig

    cfg = CRISPConfig()
    cfg.use_two_stream        = True
    cfg.use_patch_transformer = False
    cfg.use_hilbert_spatial   = False

    # ── Structure check (CPU, no forward pass) ─────────────────────────────
    model = V5LeadConditioned(cfg)
    assert not hasattr(model, "head"),       "single head should have been removed"
    assert len(model.heads) == 3,            "expected 3 lead-conditioned heads"
    assert model.log_vars.shape  == (3,),    "expected 3 Kendall log-vars"
    assert model.log_eps.shape   == (3,),    "expected 3 per-lead Kalman eps"
    assert model.lead_emb.shape  == (3, 32), "expected (3, 32) lead embeddings"
    assert model.tc_gate.shape   == (),      "tc_gate should be a scalar"

    n_params = sum(p.numel() for p in model.parameters())
    print(f"V5LeadConditioned parameters: {n_params:,}")
    print(f"  lead_emb: {tuple(model.lead_emb.shape)}")
    print(f"  log_eps:  {tuple(model.log_eps.shape)}  (init: {model.log_eps.data})")
    print(f"  tc_gate:  {model.tc_gate.item():.2f}  "
          f"-> sigmoid = {torch.sigmoid(model.tc_gate).item():.3f}")
    print(f"  log_vars: {model.log_vars.data.numpy()} "
          f"(weights: {(torch.exp(-2*model.log_vars)/2).data.numpy().round(3)})")
    print("Structure check PASSED")

    # ── Forward + gradient check (requires CUDA) ───────────────────────────
    if not torch.cuda.is_available():
        print("CUDA not available — skipping forward/gradient check (run on compute node)")
        return

    device = torch.device("cuda")
    model  = model.to(device)
    B = 2

    x      = torch.randn(B, cfg.total_in_channels, cfg.seq_len,
                         cfg.spatial_h, cfg.spatial_w, device=device)
    x_tc12 = torch.randn(B, 6, 12, device=device)
    x[:, 13:17] = torch.rand_like(x[:, 13:17])   # one-hot + SMP in [0,1]

    out = model(x, x_tc12)
    assert set(out.keys()) == {"logits_1", "logits_2", "logits_3"}
    for k, v in out.items():
        assert v.shape == (B, cfg.n_classes, cfg.spatial_h, cfg.spatial_w), \
            f"{k} shape error: {v.shape}"
    print(f"Output shapes OK: {tuple(out['logits_1'].shape)}")

    loss = sum(v.mean() for v in out.values())
    loss.backward()

    # Verify gradients reach key components
    # log_vars is Kendall-loss-only (trainer-side) — no grad in bare forward
    checks = {
        "feat_proj": model.feat_proj.pw.weight.grad,
        "heads[0]":  model.heads[0].weight.grad,
        "heads[2]":  model.heads[2].weight.grad,
        "lead_emb":  model.lead_emb.grad,
        "log_eps":   model.log_eps.grad,
        "tc_proj":   model.tc_proj.weight.grad,
        "tc_gate":   model.tc_gate.grad,
    }
    for name, g in checks.items():
        assert g is not None, f"Gradient missing: {name}"
    print("Gradient check PASSED — all key parameters receive gradients")
    print("V5 smoke test COMPLETE")


if __name__ == "__main__":
    _smoke_test()

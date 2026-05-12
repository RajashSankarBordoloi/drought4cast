# models/v4_multitask.py

"""
V4MultiTaskNet — multi-task drought forecasting model.

Shared backbone: v3_temporal (two-stream Kalman temporal Mamba, no spatial Mamba).
3 lead-conditioned heads: one Conv2d(32→3) per lead (leads 1/2/3).
Kendall uncertainty weighting: one learnable log-variance per lead.

The Kendall loss prevents lead=1 from dominating training as it converges faster.
  L_total = Σ_l [ exp(-2·log_var_l)/2 · L_l  +  log_var_l ]
  σ_l = exp(log_var_l); as lead=1 converges (small L_1), σ_1 shrinks, keeping
  its gradient contribution alive while leads 2/3 continue learning.

Multi-task training uses MultiTaskDroughtDataset which returns (x, y1, y2, y3).
x uses lead=1 forecast-month encoding; lead embedding (Step 2) will supply
per-lead month context to each head.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from typing import Dict

from config import CRISPConfig
from models.v2_drought_net import DroughtNetV2


class V4MultiTaskNet(DroughtNetV2):
    """
    Multi-task variant of DroughtNetV2.

    forward(x) → {"logits_1", "logits_2", "logits_3"}
    """

    def __init__(self, cfg: CRISPConfig):
        super().__init__(cfg)
        # Replace the single head with 3 lead-conditioned heads
        del self.head
        self.heads = nn.ModuleList([
            nn.Conv2d(cfg.enc_block1_out, cfg.n_classes, kernel_size=1)
            for _ in range(3)
        ])
        # Kendall log-variance per lead: init=0 → equal weights at start
        # log_vars[0] = lead=1, log_vars[1] = lead=2, log_vars[2] = lead=3
        self.log_vars = nn.Parameter(torch.zeros(3))

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        x : (B, 31, T=6, H=129, W=135)
        Returns dict with raw logits for each lead (no activation).
        """
        h_fused = self._shared_forward(x)               # (B, 32, H, W)
        return {
            "logits_1": self.heads[0](h_fused),         # (B, 3, H, W)
            "logits_2": self.heads[1](h_fused),         # (B, 3, H, W)
            "logits_3": self.heads[2](h_fused),         # (B, 3, H, W)
        }


def build_v4_multitask(cfg: CRISPConfig) -> V4MultiTaskNet:
    """
    Create V4MultiTaskNet with v3_temporal backbone settings.
    Caller should have already set cfg.use_two_stream=True,
    cfg.use_patch_transformer=False, cfg.use_hilbert_spatial=False.
    """
    assert cfg.use_two_stream,         "V4MultiTaskNet requires use_two_stream=True"
    assert not cfg.use_patch_transformer, "V4MultiTaskNet requires use_patch_transformer=False"
    assert not cfg.use_hilbert_spatial,   "V4MultiTaskNet requires use_hilbert_spatial=False"
    return V4MultiTaskNet(cfg)


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

def _smoke_test():
    cfg = CRISPConfig()
    cfg.use_two_stream        = True
    cfg.use_patch_transformer = False
    cfg.use_hilbert_spatial   = False

    # Structure check (CPU-safe — no forward pass needed)
    model = V4MultiTaskNet(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    assert not hasattr(model, "head"),  "single head should have been removed"
    assert len(model.heads) == 3,       "expected 3 lead-conditioned heads"
    assert model.log_vars.shape == (3,), "expected 3 Kendall log-vars"
    print(f"V4MultiTaskNet parameters: {n_params:,}")
    print(f"  log_vars shape: {tuple(model.log_vars.shape)}  (init: {model.log_vars.data})")
    print(f"  n_heads: {len(model.heads)}")
    print("Structure check PASSED")

    # Forward + gradient check (requires CUDA — mamba_ssm has no CPU kernel)
    if not torch.cuda.is_available():
        print("CUDA not available — skipping forward/gradient check (run on compute node)")
        return

    device = torch.device("cuda")
    model  = model.to(device)
    B = 2
    x = torch.randn(B, cfg.total_in_channels, cfg.seq_len,
                    cfg.spatial_h, cfg.spatial_w, device=device)
    x[:, 13:17] = torch.rand_like(x[:, 13:17])

    out = model(x)
    assert set(out.keys()) == {"logits_1", "logits_2", "logits_3"}
    for k, v in out.items():
        assert v.shape == (B, cfg.n_classes, cfg.spatial_h, cfg.spatial_w), \
            f"{k} shape error: {v.shape}"

    loss = sum(v.mean() for v in out.values())
    loss.backward()
    assert model.heads[0].weight.grad is not None
    assert model.heads[2].weight.grad is not None
    assert model.log_vars.grad is not None
    assert model.feat_proj.pw.weight.grad is not None, "backbone grad missing"
    print(f"Forward/gradient check PASSED  logits_1={tuple(out['logits_1'].shape)}")


if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    _smoke_test()

# scripts/diag_fit_temperature.py
"""
Diagnose why _fit_temperature returned T=1.0 in every epoch of the
ckptcrpss_lead{1,2,3} runs (backlog 1.1, jobs 50425-50427).

Loads each best_model.pt, rebuilds the model from its saved cfg
(train.py checkpoints rebuild faithfully), reruns the val forward pass
exactly as Trainer._run_epoch does (same autocast setting), then:
  - reports logits dtype / NaN / Inf counts at valid and invalid pixels
  - prints NLL at a few grid temperatures explicitly
  - reports the fitted T and calibrated vs raw val CRPSS
"""
from __future__ import annotations

import os
import sys

import torch
import torch.nn as nn
from torch.cuda.amp import autocast

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset import load_data
from models.drought_mamba import DroughtMamba
from training.trainer import Trainer
from training.metrics import compute_all_metrics


def collect_val_logits(ckpt_path: str):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = DroughtMamba(cfg).to(device)
    missing, unexpected = model.load_state_dict(ckpt["model_state"], strict=False)
    assert all("cascade_head" in k for k in missing), f"unexpected missing keys: {missing}"
    model.eval()

    loaders = load_data(cfg)
    val_loader = loaders["val_loader"]

    all_logits, all_targets = [], []
    use_amp = bool(getattr(cfg, "use_amp", True)) and device.type == "cuda"
    with torch.no_grad():
        for batch in val_loader:
            if len(batch) == 3:
                x, x_tc12, y = batch
                x_tc12 = x_tc12.to(device, non_blocking=True)
            else:
                x, y = batch
                x_tc12 = None
            x = x.to(device, non_blocking=True)
            with autocast(enabled=use_amp):
                out = model(x, x_tc12) if x_tc12 is not None else model(x)
            all_logits.append(out["logits"].detach().cpu())
            all_targets.append(y.detach().cpu())
    return torch.cat(all_logits, 0), torch.cat(all_targets, 0), ckpt


def diagnose(tag: str):
    ckpt_path = os.path.join("checkpoints", tag, "best_model.pt")
    print(f"\n{'='*70}\n{tag}  ({ckpt_path})\n{'='*70}")
    logits, targets, ckpt = collect_val_logits(ckpt_path)
    print(f"saved val_metrics: { {k: round(v, 4) for k, v in ckpt['val_metrics'].items() if isinstance(v, float)} }")
    print(f"logits dtype={logits.dtype} shape={tuple(logits.shape)}")

    valid = targets != -1
    lv = logits.permute(0, 2, 3, 1)[valid]
    li = logits.permute(0, 2, 3, 1)[~valid]
    print(f"valid pixels:   n={lv.numel()}  nan={torch.isnan(lv).sum().item()}  "
          f"inf={torch.isinf(lv).sum().item()}  min={lv.min().item():.3f}  max={lv.max().item():.3f}")
    print(f"invalid pixels: n={li.numel()}  nan={torch.isnan(li).sum().item()}  "
          f"inf={torch.isinf(li).sum().item()}")

    lf = lv.reshape(-1, 3).float()
    tf = targets.reshape(-1)[valid.reshape(-1)]
    for T in (0.05, 0.5, 1.0, 2.0, 5.0):
        nll = nn.functional.cross_entropy(lf / T, tf).item()
        print(f"  NLL @ T={T:4.2f}: {nll}")

    T_fit = Trainer._fit_temperature(logits, targets)
    raw = compute_all_metrics(logits, targets)["crpss"]
    cal = compute_all_metrics(logits / T_fit, targets)["crpss"]
    print(f"fitted T={T_fit:.4f}  raw val CRPSS={raw:.4f}  calibrated val CRPSS={cal:.4f}")


if __name__ == "__main__":
    for tag in ("ckptcrpss_lead1", "ckptcrpss_lead2", "ckptcrpss_lead3"):
        diagnose(tag)

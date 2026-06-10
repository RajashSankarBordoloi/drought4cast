#!/usr/bin/env python3
# scripts/generate_predictions_ensemble.py
"""
Regenerate predictions_mamba_dual_lead{1,2,3}.npz as the CALIBRATED 5-SEED ENSEMBLE.

Replaces the single-seed-42 raw-softmax files from scripts/generate_predictions.py.
Per the 2026-06-10 final review (experiment_log §Final review), the deployed forecast
is mean over seeds of softmax(logits / T_seed), T fitted per seed on val NLL —
this beats the per-seed bar on every metric at every lead (CRPS gain Jensen-guaranteed).

Output schema is IDENTICAL to generate_predictions.py (drop-in for all downstream
viz/eval consumers), plus provenance keys:
    probs_sev/mod/nd (N, H, W)  — CALIBRATED ENSEMBLE probabilities
    pred_class       (N, H, W)  — argmax of ensemble probs
    true_class, smp_target, mask, valid_t, target_dates, input_ranges — unchanged
    ens_seeds        (5,)       — seeds in the ensemble        [new]
    ens_T            (5,)       — per-seed val-NLL temperatures [new]

Usage:  python scripts/generate_predictions_ensemble.py [--leads 1 2 3]
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import CRISPConfig
from data.dataset import DroughtDataset
from models.drought_mamba import DroughtMamba

SEEDS = [42, 43, 44, 45, 46]
IGNORE = -1
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def ckpt_path(lead: int, seed: int) -> str:
    if lead == 1:
        return f"checkpoints/mamba_dual_seed_{seed}/best_model.pt"
    return f"checkpoints/mamba_dual_lead{lead}_seed_{seed}/best_model.pt"


def build_cfg(lead: int) -> CRISPConfig:
    cfg = CRISPConfig()
    cfg.dual_stream = True
    cfg.patch_spatial = False
    cfg.spatial_mamba = False
    cfg.lead = lead
    return cfg


def yyyymm_to_str(yyyymm: int) -> str:
    yr, mo = yyyymm // 100, yyyymm % 100
    return f"{MONTH_NAMES[mo - 1]} {yr}"


@torch.no_grad()
def collect_logits(model, loader, device) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    L, Y = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        L.append(model(x)["logits"].cpu())
        Y.append(y.cpu())
    return torch.cat(L, 0), torch.cat(Y, 0)


def fit_T(logits: torch.Tensor, targets: torch.Tensor, n: int = 200) -> float:
    """Scalar T minimising val NLL over valid pixels (BAR5 protocol)."""
    B, C, H, W = logits.shape
    lf = logits.permute(0, 2, 3, 1).reshape(-1, C)
    tf = targets.reshape(-1)
    v = tf != IGNORE
    lf, tf = lf[v], tf[v]
    best_T, best = 1.0, float("inf")
    for T in torch.linspace(0.05, 5.0, n).tolist():
        nll = F.cross_entropy(lf / T, tf).item()
        if nll < best:
            best, best_T = nll, T
    return best_T


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--leads", type=int, nargs="+", default=[1, 2, 3])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n", flush=True)

    for lead in args.leads:
        cfg = build_cfg(lead)
        out_path = f"predictions_mamba_dual_lead{lead}.npz"
        print(f"=== Lead {lead} -> {out_path} ===", flush=True)

        kw = dict(batch_size=cfg.batch_size, shuffle=False, num_workers=2,
                  pin_memory=(device.type == "cuda"), drop_last=False)
        val_ds = DroughtDataset(cfg.npz_path, cfg, "val")
        test_ds = DroughtDataset(cfg.npz_path, cfg, "test")
        val_loader = DataLoader(val_ds, **kw)
        test_loader = DataLoader(test_ds, **kw)
        N = len(test_ds)

        probs_sum = None
        Ts = []
        for seed in SEEDS:
            model = DroughtMamba(cfg).to(device)
            ck = torch.load(ckpt_path(lead, seed), map_location=device,
                            weights_only=False)
            # Production ckpts predate cascade_head (unused when cascade_input=None)
            missing, unexpected = model.load_state_dict(ck["model_state"], strict=False)
            bad = [k for k in missing if "cascade_head" not in k] + list(unexpected)
            assert not bad, f"unexpected state_dict mismatch: {bad[:5]}"

            vlog, vtgt = collect_logits(model, val_loader, device)
            T = fit_T(vlog, vtgt)
            Ts.append(T)

            tlog, _ = collect_logits(model, test_loader, device)
            p = F.softmax(tlog / T, dim=1)            # (N, 3, H, W) calibrated
            probs_sum = p if probs_sum is None else probs_sum + p
            print(f"  seed={seed}  T={T:.3f}  val_HSS={ck.get('best_score', float('nan')):.4f}",
                  flush=True)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        probs = (probs_sum / len(SEEDS)).numpy().astype(np.float32)   # (N, 3, H, W)
        pred_class = np.argmax(probs, axis=1).astype(np.int8)

        # ── Metadata (identical to generate_predictions.py) ──────────────────
        raw = np.load(cfg.npz_path, allow_pickle=False)
        times_int = raw["times_int"]
        mask = raw["mask_refined"].astype(bool)
        SMP_all = raw["SMP"].astype(np.float32)
        y_all = raw["y"].astype(np.int8)
        H, W = mask.shape
        vr, vc = np.where(mask)

        true_class = np.full((N, H, W), -1, dtype=np.int8)
        smp_target = np.zeros((N, H, W), dtype=np.float32)
        target_dates, input_ranges = [], []
        for i, t in enumerate(test_ds.valid_t):
            t = int(t)
            tgt = t + lead
            true_class[i, vr, vc] = y_all[tgt]
            smp_target[i, vr, vc] = SMP_all[tgt]
            target_dates.append(yyyymm_to_str(int(times_int[tgt])))
            t0 = t - cfg.seq_len + 1
            input_ranges.append(f"{yyyymm_to_str(int(times_int[t0]))} – "
                                f"{yyyymm_to_str(int(times_int[t]))}")

        np.savez(
            out_path,
            probs_sev=probs[:, 0],
            probs_mod=probs[:, 1],
            probs_nd=probs[:, 2],
            pred_class=pred_class,
            true_class=true_class,
            smp_target=smp_target,
            mask=mask,
            valid_t=test_ds.valid_t.astype(np.int64),
            target_dates=np.array(target_dates, dtype=object),
            input_ranges=np.array(input_ranges, dtype=object),
            ens_seeds=np.array(SEEDS, dtype=np.int64),
            ens_T=np.array(Ts, dtype=np.float32),
        )
        print(f"  Saved {out_path}  (N={N}, P(SEV) mean={probs[:, 0].mean():.4f}, "
              f"T={[round(t, 3) for t in Ts]})\n", flush=True)

    print("All leads done.", flush=True)


if __name__ == "__main__":
    main()

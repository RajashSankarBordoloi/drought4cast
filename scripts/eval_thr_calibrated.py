#!/usr/bin/env python3
# scripts/eval_thr_calibrated.py
"""Threshold metrics (recall/FAR/precision @ 0.15/0.20/0.25) on TEST P(SEV):
raw per-seed (reproduces published eval_elevated_risk numbers) vs per-seed
CALIBRATED (scalar T on val NLL — what the published tables claimed) vs the
calibrated 5-seed prob-mean ensemble.

Why: eval_elevated_risk.py never applied temperature scaling, but the results notes
label its outputs "calibrated". T in 0.32–0.62 sharpens P(SEV), so
recall/FAR at a fixed threshold shift. AUC is rank-invariant — unaffected.

Usage:  python scripts/eval_thr_calibrated.py
Output: experiments/eval_thr_calibrated.json
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CRISPConfig
from data.dataset import DroughtDataset
from models.drought_mamba import DroughtMamba

IGNORE = -1
LEADS = [1, 2, 3]
SEEDS = [42, 43, 44, 45, 46]
THRS = [0.15, 0.20, 0.25]


def ckpt_path(lead, seed):
    if lead == 1:
        return f"checkpoints/mamba_dual_seed_{seed}/best_model.pt"
    return f"checkpoints/mamba_dual_lead{lead}_seed_{seed}/best_model.pt"


def build_cfg(lead):
    cfg = CRISPConfig()
    cfg.dual_stream = True
    cfg.patch_spatial = False
    cfg.spatial_mamba = False
    cfg.lead = lead
    return cfg


@torch.no_grad()
def collect(model, loader, device):
    model.eval()
    L, Y = [], []
    for x, y in loader:
        L.append(model(x.to(device, non_blocking=True))["logits"].cpu())
        Y.append(y.cpu())
    return torch.cat(L, 0), torch.cat(Y, 0)


def flat_valid(logits, targets):
    B, C, H, W = logits.shape
    lf = logits.permute(0, 2, 3, 1).reshape(-1, C)
    tf = targets.reshape(-1)
    v = tf != IGNORE
    return lf[v], tf[v]


def fit_T(lf, tf, n=200):
    best_T, best = 1.0, float("inf")
    for T in torch.linspace(0.05, 5.0, n).tolist():
        nll = F.cross_entropy(lf / T, tf).item()
        if nll < best:
            best, best_T = nll, T
    return best_T


def thr_metrics(p_sev: np.ndarray, y_sev: np.ndarray) -> dict:
    out = {}
    for thr in THRS:
        pred = p_sev > thr
        tp = int((pred & (y_sev == 1)).sum())
        fp = int((pred & (y_sev == 0)).sum())
        fn = int((~pred & (y_sev == 1)).sum())
        tn = int((~pred & (y_sev == 0)).sum())
        out[str(thr)] = {
            "recall": round(tp / max(tp + fn, 1), 4),
            "far": round(fp / max(fp + tn, 1), 4),
            "prec": round(tp / max(tp + fp, 1), 4),
        }
    return out


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n", flush=True)
    out = {}

    for L in LEADS:
        cfg = build_cfg(L)
        kw = dict(batch_size=cfg.batch_size, shuffle=False, num_workers=2,
                  pin_memory=(device.type == "cuda"), drop_last=False)
        val_loader = DataLoader(DroughtDataset(cfg.npz_path, cfg, "val"), **kw)
        test_loader = DataLoader(DroughtDataset(cfg.npz_path, cfg, "test"), **kw)

        raw_seed, cal_seed, cal_probs_seed, Ts = [], [], [], []
        ttf = None
        for S in SEEDS:
            model = DroughtMamba(cfg).to(device)
            ck = torch.load(ckpt_path(L, S), map_location=device, weights_only=False)
            # Production ckpts predate cascade_head (unused when cascade_input=None)
            missing, unexpected = model.load_state_dict(ck["model_state"], strict=False)
            bad = [k for k in missing if "cascade_head" not in k] + list(unexpected)
            assert not bad, f"unexpected state_dict mismatch: {bad[:5]}"
            vlog, vtgt = collect(model, val_loader, device)
            tlog, ttgt = collect(model, test_loader, device)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

            vlf, vtf = flat_valid(vlog, vtgt)
            T = fit_T(vlf, vtf)
            Ts.append(T)
            tlf, ttf = flat_valid(tlog, ttgt)
            y_sev = (ttf == 0).numpy().astype(np.int64)
            p_raw = F.softmax(tlf, dim=1)[:, 0].numpy()
            p_cal = F.softmax(tlf / T, dim=1).numpy()
            raw_seed.append(thr_metrics(p_raw, y_sev))
            cal_seed.append(thr_metrics(p_cal[:, 0], y_sev))
            cal_probs_seed.append(p_cal)
            print(f"L{L} seed{S} T={T:.3f}  raw@0.20={raw_seed[-1]['0.2']}  "
                  f"cal@0.20={cal_seed[-1]['0.2']}", flush=True)

        y_sev = (ttf == 0).numpy().astype(np.int64)
        p_ens = np.stack(cal_probs_seed).mean(0)[:, 0]
        ens = thr_metrics(p_ens, y_sev)

        def agg(rows):
            return {str(t): {k: (round(float(np.mean([r[str(t)][k] for r in rows])), 4),
                                 round(float(np.std([r[str(t)][k] for r in rows])), 4))
                             for k in ("recall", "far", "prec")} for t in THRS}

        out[L] = {"T": [round(t, 3) for t in Ts],
                  "raw_perseed": agg(raw_seed),
                  "cal_perseed": agg(cal_seed),
                  "cal_ensemble": ens}

    print("\n" + "=" * 90)
    print("TEST recall/FAR/precision on P(SEV): raw per-seed vs calibrated vs cal-ensemble")
    print("=" * 90)
    for L in LEADS:
        print(f"\nLead {L}  (T = {out[L]['T']}):")
        for thr in THRS:
            r = out[L]["raw_perseed"][str(thr)]
            c = out[L]["cal_perseed"][str(thr)]
            e = out[L]["cal_ensemble"][str(thr)]
            print(f"  thr={thr:.2f}  raw  rec={r['recall'][0]:.3f}±{r['recall'][1]:.3f} "
                  f"far={r['far'][0]:.3f} prec={r['prec'][0]:.3f}")
            print(f"            cal  rec={c['recall'][0]:.3f}±{c['recall'][1]:.3f} "
                  f"far={c['far'][0]:.3f} prec={c['prec'][0]:.3f}")
            print(f"            ENS  rec={e['recall']:.3f} far={e['far']:.3f} prec={e['prec']:.3f}")
    print("=" * 90)

    os.makedirs("experiments", exist_ok=True)
    with open("experiments/eval_thr_calibrated.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nsaved -> experiments/eval_thr_calibrated.json", flush=True)


if __name__ == "__main__":
    main()

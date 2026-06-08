#!/usr/bin/env python3
# scripts/eval_dw_temporal.py
"""Test-set eval of the dw_temporal stem (seed 42, 3 leads) vs abl_bar(seed42).

Metric path identical to scripts/eval_ablations_test.py: rebuild each model from
its OWN saved cfg (strict shape assert + strict state_dict load), reproduce inputs
via load_data(cfg), fit T on val NLL, report test raw-HSS / cal-CRPSS / cal-AUC(P(SEV))
/ cal-f1_sev.

Promote-to-5-seed rule: CRPSS gain >= +0.01 at >=2 leads, with no lead's CRPSS or
AUC regressing > 0.005.

Usage:  python scripts/eval_dw_temporal.py
Output: experiments/eval_dw_temporal.json
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CRISPConfig  # noqa: F401  (saved cfgs unpickle against this)
from data.dataset import load_data
from models.drought_mamba import DroughtMamba
from training.metrics import compute_all_metrics

IGNORE = -1
LEADS = [1, 2, 3]

# dwtemporal checkpoint dir per lead (backbone=mamba_dual, exp_tag=dwtemporal, seed 42).
# Naming per train_multiseed.run_one_seed: lead 1 omits the lead token
# (f"{backbone}{tag}_seed_{seed}"); leads >1 include it
# (f"{backbone}_lead{lead}{tag}_seed_{seed}").
DW_DIR = {1: "mamba_dual_dwtemporal_seed_42",
          2: "mamba_dual_lead2_dwtemporal_seed_42",
          3: "mamba_dual_lead3_dwtemporal_seed_42"}
# abl_bar jobs were created with the _lead{L} suffix for ALL leads (incl. lead 1), unlike the train_multiseed convention DW_DIR follows — these dirs verified to exist on disk.
BAR_DIR = {L: f"abl_bar_lead{L}" for L in LEADS}


def collect(model, loader, device):
    model.eval()
    L, Y = [], []
    with torch.no_grad():
        for batch in loader:
            x = batch[0].to(device, non_blocking=True)
            L.append(model(x)["logits"].cpu()); Y.append(batch[1].cpu())
    return torch.cat(L, 0), torch.cat(Y, 0)


def flat_valid(logits, targets):
    B, C, H, W = logits.shape
    lf = logits.permute(0, 2, 3, 1).reshape(-1, C)
    tf = targets.reshape(-1)
    v = tf != IGNORE
    return lf[v], tf[v]


def fit_T(lf, tf, T_min=0.05, T_max=5.0, n=200):
    best_T, best = 1.0, float("inf")
    for T in torch.linspace(T_min, T_max, n).tolist():
        nll = F.cross_entropy(lf / T, tf).item()
        if nll < best:
            best, best_T = nll, T
    return best_T


def auc_psev(lf, tf, T):
    p = F.softmax(lf / T, dim=1)[:, 0].numpy()
    y = (tf == 0).numpy().astype(np.int64)
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    _, inv, cnt = np.unique(p, return_inverse=True, return_counts=True)
    csum = np.cumsum(cnt); avg = (csum - (cnt - 1) / 2.0)
    ranks = avg[inv]
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


# dataset cache keyed by the cfg fields that determine the inputs
_DCACHE = {}


def get_loaders(cfg, device):
    key = (cfg.npz_path, cfg.seq_len, cfg.lead, cfg.in_channels,
           getattr(cfg, "tc_channels", True), getattr(cfg, "month_encoding", True))
    if key not in _DCACHE:
        cfg.device = str(device)
        _DCACHE[key] = load_data(cfg)
    return _DCACHE[key]


def eval_ckpt(ckpt_dir, device):
    """Rebuild from saved cfg, reproduce inputs, return test metrics dict."""
    path = os.path.join("checkpoints", ckpt_dir, "best_model.pt")
    if not os.path.exists(path):
        return None
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    cfg.device = str(device)

    model = DroughtMamba(cfg).to(device)
    # strict load: any arch mismatch raises here (no silent strict=False).
    model.load_state_dict(ck["model_state"], strict=True)
    model.eval()

    data = get_loaders(cfg, device)
    val_loader, test_loader = data["val_loader"], data["test_loader"]

    # input-fidelity assert: reconstructed channels must match the trained arch
    xb = next(iter(test_loader))[0]
    assert xb.shape[1] == cfg.in_channels, (
        f"{ckpt_dir}: reconstructed C={xb.shape[1]} != cfg.in_channels={cfg.in_channels}")

    vlog, vtgt = collect(model, val_loader, device)
    vlf, vtf = flat_valid(vlog, vtgt)
    T = fit_T(vlf, vtf)
    tlog, ttgt = collect(model, test_loader, device)
    tlf, ttf = flat_valid(tlog, ttgt)
    m_raw = compute_all_metrics(tlog, ttgt)
    m_cal = compute_all_metrics(tlog / T, ttgt)
    return {
        "T": round(T, 4),
        "hss": round(m_raw["hss"], 4),
        "crpss": round(m_cal["crpss"], 4),
        "auc": round(auc_psev(tlf, ttf, T), 4),
        "f1sev": round(m_cal["f1_sev"], 4),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n", flush=True)
    out = {"bar": {}, "dw": {}, "delta": {}}
    for L in LEADS:
        bar = eval_ckpt(BAR_DIR[L], device)
        dw = eval_ckpt(DW_DIR[L], device)
        out["bar"][L] = bar
        out["dw"][L] = dw
        if bar and dw:
            out["delta"][L] = {k: round(dw[k] - bar[k], 4)
                               for k in ["hss", "crpss", "auc", "f1sev"]}
        print(f"L{L}  bar={bar}\n     dw ={dw}\n     Δ  ={out['delta'].get(L)}", flush=True)

    print("\n" + "=" * 78)
    print(f"{'lead':>4} {'ΔHSS':>9} {'ΔCRPSS':>9} {'ΔAUC':>9} {'Δf1sev':>9}")
    promote_leads = 0
    regress = False
    for L in LEADS:
        d = out["delta"].get(L)
        if not d:
            print(f"{L:>4}  (missing checkpoint)")
            regress = True
            continue
        print(f"{L:>4} {d['hss']:>+9.4f} {d['crpss']:>+9.4f} {d['auc']:>+9.4f} {d['f1sev']:>+9.4f}")
        if d["crpss"] >= 0.01:
            promote_leads += 1
        if d["crpss"] < -0.005 or d["auc"] < -0.005:
            regress = True
    verdict = ("PROMOTE to 5-seed" if (promote_leads >= 2 and not regress)
               else "WITHIN CEILING — document, do not 5-seed")
    print("=" * 78)
    print(f"VERDICT: {verdict}  (CRPSS≥+0.01 at {promote_leads}/3 leads; "
          f"regression={'yes' if regress else 'no'})")

    os.makedirs("experiments", exist_ok=True)
    with open("experiments/eval_dw_temporal.json", "w") as f:
        json.dump(out, f, indent=2)
    print("saved -> experiments/eval_dw_temporal.json", flush=True)


if __name__ == "__main__":
    main()

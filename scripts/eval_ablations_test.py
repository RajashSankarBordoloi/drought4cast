#!/usr/bin/env python3
# scripts/eval_ablations_test.py
"""
Proper TEST-SET evaluation of the June 3-4 ablation + IB checkpoints.

These were trained but only ever scored on val_HSS (best_score) -- the exact
selector the SWA work showed anti-correlates with test CRPSS at L2/L3. This
script computes the metrics that actually matter on the TEST set:
  raw HSS, calibrated CRPSS, calibrated AUC(P(SEV)), calibrated f1_sev.

Each checkpoint is rebuilt from its OWN saved cfg (channels / seq_len /
dual_stream / ordinal_lambda all differ per ablation) and inputs are
reproduced via load_data(cfg) -- exactly what training used. Strict shape
asserts + strict state_dict load guarantee fidelity; a broken reconstruction
errors loudly instead of silently reporting wrong numbers.

Single-seed ablations (seed 42) -> delta vs abl_bar (seed 42, same recipe).
ib13 (IB-1+IB-3) -> 5-seed mean+/-std vs the deployed v1.0 bar.

Usage:  python scripts/eval_ablations_test.py
Output: experiments/eval_ablations_test.json
"""
from __future__ import annotations
import json, os, sys, time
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
SEEDS = [42, 43, 44, 45, 46]

# Single-seed (seed 42) ablations: label -> checkpoint dir prefix (suffix _lead{L})
SINGLE = [
    ("A1 single-stream", "abl_A1_single"),
    ("A2 no_tc",         "abl_A2_no_tc"),
    ("A3 no_month",      "abl_A3_no_month"),
    ("A4 no_ordinal",    "abl_A4_no_ordinal"),
    ("A5 seq3",          "abl_A5_seq3"),
    ("A5 seq9",          "abl_A5_seq9"),
    ("A5 seq12",         "abl_A5_seq12"),
    ("IB-1 smooth",      "abl_ib1_smooth"),
    ("IB-3 vpdsmp",      "abl_ib3_vpdsmp"),
]

# deployed v1.0 bar (5-seed, calibrated, test) from the results notes -- reference for ib13
BAR5 = {
    1: {"hss": (0.4488, 0.003), "crpss": (0.3697, 0.013), "auc": (0.892, 0.026), "f1sev": (0.4875, 0.006)},
    2: {"hss": (0.2721, 0.006), "crpss": (0.181, 0.044), "auc": (0.851, 0.017), "f1sev": (0.3010, 0.008)},
    3: {"hss": (0.1780, 0.008), "crpss": (0.109, 0.037), "auc": (0.805, 0.079), "f1sev": (0.1999, 0.009)},
}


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


def agg(vals):
    v = np.array([x for x in vals if not (isinstance(x, float) and np.isnan(x))], dtype=np.float64)
    return float(v.mean()), float(v.std(ddof=1) if len(v) > 1 else 0.0)


# dataset cache keyed by the cfg fields that determine the inputs
_DCACHE = {}


def get_loaders(cfg, device):
    key = (cfg.npz_path, cfg.seq_len, cfg.lead, cfg.in_channels,
           getattr(cfg, "tc_channels", True), getattr(cfg, "month_encoding", True))
    if key not in _DCACHE:
        cfg.device = str(device)
        _DCACHE[key] = load_data(cfg)
    return _DCACHE[key]


def eval_ckpt(ckpt_dir, device, return_arrays=False):
    """Rebuild from saved cfg, reproduce inputs, return test metrics dict.

    If return_arrays=True, the dict also carries the calibrated test logits and
    targets under "_tlog_cal"/"_ttgt" so callers can recompute metrics (e.g. CRPSS
    against an alternative climatology) without a second forward pass. Existing
    callers ignore the extra keys, so the default behaviour is unchanged.
    """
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
    res = {
        "T": round(T, 4),
        "hss": round(m_raw["hss"], 4),
        "crpss": round(m_cal["crpss"], 4),
        "auc": round(auc_psev(tlf, ttf, T), 4),
        "f1sev": round(m_cal["f1_sev"], 4),
    }
    if return_arrays:
        res["_tlog_cal"] = tlog / T   # calibrated test logits (for alt-climo CRPSS)
        res["_ttgt"] = ttgt           # test targets
    return res


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n", flush=True)
    t0 = time.time()
    out = {"single_seed": {}, "ib13": {}, "abl_bar_seed42": {}, "bar5_ref": BAR5}

    # ---- single-seed bar (seed 42) ----
    print("=== abl_bar (seed 42) ===", flush=True)
    bar42 = {}
    for L in LEADS:
        r = eval_ckpt(f"abl_bar_lead{L}", device)
        bar42[L] = r
        out["abl_bar_seed42"][L] = r
        print(f"  L{L}: {r}", flush=True)

    # ---- single-seed ablations ----
    for label, prefix in SINGLE:
        out["single_seed"][label] = {}
        print(f"\n=== {label} ({prefix}) ===", flush=True)
        for L in LEADS:
            r = eval_ckpt(f"{prefix}_lead{L}", device)
            out["single_seed"][label][L] = r
            if r and bar42[L]:
                d = {k: round(r[k] - bar42[L][k], 4) for k in ["hss", "crpss", "auc", "f1sev"]}
                print(f"  L{L}: HSS={r['hss']:.4f}(Δ{d['hss']:+.4f})  "
                      f"CRPSS={r['crpss']:.4f}(Δ{d['crpss']:+.4f})  "
                      f"AUC={r['auc']:.4f}(Δ{d['auc']:+.4f})  "
                      f"f1sev={r['f1sev']:.4f}(Δ{d['f1sev']:+.4f})", flush=True)

    # ---- ib13 (5-seed) ----
    print(f"\n=== ib13 IB-1+IB-3 (5-seed) ===", flush=True)
    for L in LEADS:
        recs = []
        for s in SEEDS:
            r = eval_ckpt(f"ib13_seed{s}_lead{L}", device)
            if r:
                recs.append(r); print(f"  L{L} seed{s}: {r}", flush=True)
        out["ib13"][L] = {
            "per_seed": recs,
            "mean": {k: agg([x[k] for x in recs]) for k in ["hss", "crpss", "auc", "f1sev"]},
        }

    # ---- summary tables ----
    print("\n\n" + "=" * 96)
    print("SINGLE-SEED ABLATIONS (seed 42, TEST metrics) — Δ vs abl_bar(seed42)")
    print("=" * 96)
    print(f"{'ablation':18s} {'lead':>4s} {'HSS':>9s} {'ΔHSS':>8s} {'CRPSS':>9s} "
          f"{'ΔCRPSS':>8s} {'AUC':>8s} {'ΔAUC':>8s} {'f1sev':>8s}")
    print(f"{'BAR seed42':18s}")
    for L in LEADS:
        b = bar42[L]
        if b:
            print(f"{'':18s} {L:>4d} {b['hss']:>9.4f} {'':>8s} {b['crpss']:>9.4f} "
                  f"{'':>8s} {b['auc']:>8.4f} {'':>8s} {b['f1sev']:>8.4f}")
    for label, _ in SINGLE:
        print(f"{label:18s}")
        for L in LEADS:
            r = out["single_seed"][label][L]; b = bar42[L]
            if not (r and b):
                continue
            print(f"{'':18s} {L:>4d} {r['hss']:>9.4f} {r['hss']-b['hss']:>+8.4f} "
                  f"{r['crpss']:>9.4f} {r['crpss']-b['crpss']:>+8.4f} "
                  f"{r['auc']:>8.4f} {r['auc']-b['auc']:>+8.4f} {r['f1sev']:>8.4f}")

    print("\n" + "=" * 96)
    print("ib13 IB-1+IB-3 (5-seed mean±std, TEST) vs deployed v1.0 bar")
    print("=" * 96)
    for L in LEADS:
        m = out["ib13"][L]["mean"]
        print(f"\n--- Lead {L} ---")
        for k in ["hss", "crpss", "auc", "f1sev"]:
            bm, bs = BAR5[L][k]; sm, ss = m[k]
            d = sm - bm
            flag = "  <--" if abs(d) >= 0.005 else ""
            print(f"  {k:7s} bar {bm:>8.4f}±{bs:<6.3f}  ib13 {sm:>8.4f}±{ss:<6.3f}  Δ{d:>+8.4f}{flag}")

    os.makedirs("experiments", exist_ok=True)
    with open("experiments/eval_ablations_test.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nelapsed={round((time.time()-t0)/60,1)}min  saved -> experiments/eval_ablations_test.json",
          flush=True)


if __name__ == "__main__":
    main()

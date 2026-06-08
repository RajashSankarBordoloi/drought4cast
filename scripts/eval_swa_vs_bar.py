#!/usr/bin/env python3
# scripts/eval_swa_vs_bar.py
"""
5-seed evaluation of the SWA-selected mamba_dual checkpoints vs the v1.0 bar.

Context (SEVERE selection-criterion finding):
  Training selected checkpoints by argmax(val_HSS), which anti-correlates with
  TEST CRPSS/AUC at leads 2/3. The seed-42 selection audit showed SWA (uniform
  average of the trailing low-LR epochs) recovers ~+0.15 CRPSS at L2/L3 while
  preserving HSS. This script scales that probe to all 15 SWA checkpoints
  (seeds 42-46 x leads 1-3) and reports the 5-seed mean +/- std vs the bar.

Method (identical metric pipeline to scripts/selection_audit.py R_SWA):
  - Load each SWA best_model.pt (weights are already the trailing-epoch average).
  - Re-fit scalar T on the val set NLL (same grid as the audit).
  - TEST metrics: raw HSS (T=1), calibrated CRPSS / AUC(P(SEV)) / f1_sev (with T).
  - Aggregate 5 seeds -> mean +/- std per lead. Print delta vs bar.

Usage:
  python scripts/eval_swa_vs_bar.py
Outputs:
  experiments/eval_swa_vs_bar.json
"""
from __future__ import annotations
import json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CRISPConfig
from data.dataset import load_data
from models.drought_mamba import DroughtMamba
from training.metrics import compute_all_metrics

IGNORE = -1
LEADS = [1, 2, 3]
SEEDS = [42, 43, 44, 45, 46]

# v1.0-mamba-dual-final bar (5-seed, calibrated, test set) from the results notes
BAR = {
    1: {"hss": (0.4488, 0.003), "crpss": (0.3697, 0.013), "auc": (0.892, 0.026), "f1sev": (0.4875, 0.006)},
    2: {"hss": (0.2721, 0.006), "crpss": (0.181, 0.044), "auc": (0.851, 0.017), "f1sev": (0.3010, 0.008)},
    3: {"hss": (0.1780, 0.008), "crpss": (0.109, 0.037), "auc": (0.805, 0.079), "f1sev": (0.1999, 0.009)},
}


def swa_ckpt_path(lead: int, seed: int) -> str:
    if lead == 1:
        return f"checkpoints/mamba_dual_swa_seed_{seed}/best_model.pt"
    return f"checkpoints/mamba_dual_lead{lead}_swa_seed_{seed}/best_model.pt"


def build_model(cfg):
    cfg.patch_spatial = False
    cfg.dual_stream = True
    cfg.spatial_mamba = False
    return DroughtMamba(cfg)


def collect(model, loader, device):
    model.eval()
    L, Y = [], []
    with torch.no_grad():
        for batch in loader:
            x, y = batch[0].to(device, non_blocking=True), batch[1]
            out = model(x)
            L.append(out["logits"].cpu()); Y.append(y.cpu())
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
    csum = np.cumsum(cnt)
    avg = (csum - (cnt - 1) / 2.0)
    ranks = avg[inv]
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def agg(vals):
    v = np.array([x for x in vals if not (isinstance(x, float) and np.isnan(x))], dtype=np.float64)
    return float(v.mean()), float(v.std(ddof=1) if len(v) > 1 else 0.0)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n", flush=True)
    t0 = time.time()

    results = {}  # lead -> per-seed records
    for lead in LEADS:
        cfg = CRISPConfig()
        cfg.lead = lead
        data = load_data(cfg)
        val_loader, test_loader = data["val_loader"], data["test_loader"]

        print(f"{'='*64}\nLead {lead}\n{'='*64}", flush=True)
        results[lead] = []
        for seed in SEEDS:
            path = swa_ckpt_path(lead, seed)
            cfg_s = CRISPConfig(); cfg_s.lead = lead
            model = build_model(cfg_s).to(device)
            ck = torch.load(path, map_location=device, weights_only=False)
            model.load_state_dict(ck["model_state"], strict=False)
            model.eval()

            vlog, vtgt = collect(model, val_loader, device)
            vlf, vtf = flat_valid(vlog, vtgt)
            T = fit_T(vlf, vtf)

            tlog, ttgt = collect(model, test_loader, device)
            tlf, ttf = flat_valid(tlog, ttgt)
            m_raw = compute_all_metrics(tlog, ttgt)
            m_cal = compute_all_metrics(tlog / T, ttgt)
            rec = {
                "seed": seed, "T": round(T, 4),
                "test_hss_raw": round(m_raw["hss"], 4),
                "test_crpss_cal": round(m_cal["crpss"], 4),
                "test_auc_cal": round(auc_psev(tlf, ttf, T), 4),
                "test_f1sev_cal": round(m_cal["f1_sev"], 4),
            }
            results[lead].append(rec)
            print(f"  seed={seed}  T={T:.4f}  HSS={rec['test_hss_raw']:.4f}  "
                  f"CRPSS={rec['test_crpss_cal']:.4f}  AUC={rec['test_auc_cal']:.4f}  "
                  f"f1sev={rec['test_f1sev_cal']:.4f}", flush=True)

    # ---- summary vs bar ----
    summary = {}
    print("\n\n" + "=" * 92)
    print("SWA (5-seed) vs v1.0 bar   [delta = SWA - bar; >0 favours SWA except where noted]")
    print("=" * 92)
    hdr = f"{'metric':12s} {'lead':>4s} {'bar':>18s} {'SWA':>18s} {'delta':>9s}"
    for lead in LEADS:
        rows = results[lead]
        s_hss = agg([r["test_hss_raw"] for r in rows])
        s_crp = agg([r["test_crpss_cal"] for r in rows])
        s_auc = agg([r["test_auc_cal"] for r in rows])
        s_f1 = agg([r["test_f1sev_cal"] for r in rows])
        swa_m = {"hss": s_hss, "crpss": s_crp, "auc": s_auc, "f1sev": s_f1}
        summary[str(lead)] = {
            "swa": {k: list(v) for k, v in swa_m.items()},
            "bar": BAR[lead],
            "delta": {k: round(swa_m[k][0] - BAR[lead][k][0], 4) for k in swa_m},
            "per_seed": rows,
        }
        print(f"\n--- Lead {lead} ---")
        print(hdr)
        for name in ["hss", "crpss", "auc", "f1sev"]:
            bm, bs = BAR[lead][name]
            sm, ss = swa_m[name]
            d = sm - bm
            flag = "  <-- " + ("up" if d > 0 else "down") if abs(d) >= 0.005 else ""
            print(f"{name:12s} {lead:>4d} {bm:>9.4f}+/-{bs:<6.3f} "
                  f"{sm:>9.4f}+/-{ss:<6.3f} {d:>+9.4f}{flag}")

    # ---- merge verdict (strict: no lead regresses on primary metrics) ----
    print("\n" + "=" * 92)
    regress = []
    for lead in LEADS:
        d = summary[str(lead)]["delta"]
        for k in ["hss", "crpss", "auc"]:
            if d[k] < -0.005:
                regress.append((lead, k, d[k]))
    if regress:
        print("VERDICT: SWA REGRESSES on:", ", ".join(f"L{l}:{k}({v:+.4f})" for l, k, v in regress))
        print("  Strict merge criterion (no lead regresses) NOT met on those metrics.")
    else:
        print("VERDICT: SWA does not regress any lead on HSS/CRPSS/AUC (>= -0.005).")
        print("  Strict merge criterion met. Review CRPSS gains for merge decision.")
    print("=" * 92)

    os.makedirs("experiments", exist_ok=True)
    outp = "experiments/eval_swa_vs_bar.json"
    with open(outp, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nelapsed={round((time.time()-t0)/60,1)}min   saved -> {outp}", flush=True)


if __name__ == "__main__":
    main()

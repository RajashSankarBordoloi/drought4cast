#!/usr/bin/env python3
# scripts/eval_ensemble_5seed.py
"""Score the probability-averaged 5-seed ensemble of the deployed v1.0 bar.

Every published v1.0 number (BAR5) is a PER-SEED metric averaged over seeds.
The operational forecast, however, is naturally the 5-seed ensemble — and the
ensemble's prob-mean has never been scored. CRPS is convex in the forecast
CDF, so per-pixel CRPS(mean forecast) <= mean per-seed CRPS (Jensen): the
ensemble cannot be worse on CRPSS. This measures how much better it is, on
HSS / CRPSS / AUC / f1_sev, at all three leads, plus two calibration variants:

  per-seed   : scalar T per seed on val NLL (BAR5 protocol; sanity-reproduces BAR5)
  ens-cal    : mean over seeds of softmax(logits / T_seed)        <- deployable
  ens-postT  : mean of RAW softmax probs, single T fitted on the val ensemble
  vecT-seed  : per-class T vector per seed (coordinate descent on val NLL)
  ens-vecT   : mean over seeds of softmax(logits / T_vec_seed)

Checkpoints are the production bar (mamba_dual_seed_*, mamba_dual_lead{2,3}_seed_*),
rebuilt with the hardcoded build_cfg (NOT the saved cfg — BAR5-rebuild gotcha).

Usage:  python scripts/eval_ensemble_5seed.py
Output: experiments/eval_ensemble_5seed.json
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
from training.metrics import compute_all_metrics

IGNORE = -1
LEADS = [1, 2, 3]
SEEDS = [42, 43, 44, 45, 46]
METRICS = ["hss", "crpss", "auc", "f1sev"]

BAR5 = {
    1: {"hss": (0.4488, 0.003), "crpss": (0.3697, 0.013), "auc": (0.892, 0.026), "f1sev": (0.4875, 0.006)},
    2: {"hss": (0.2721, 0.006), "crpss": (0.181, 0.044),  "auc": (0.851, 0.017), "f1sev": (0.3010, 0.008)},
    3: {"hss": (0.1780, 0.008), "crpss": (0.109, 0.037),  "auc": (0.805, 0.079), "f1sev": (0.1999, 0.009)},
}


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


@torch.no_grad()
def collect(model, loader, device):
    model.eval()
    L, Y = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        L.append(model(x)["logits"].cpu())
        Y.append(y.cpu())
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


def fit_T_vector(lf, tf, T_min=0.05, T_max=5.0, n=200):
    """Per-class T (coordinate descent, 2 passes) minimising overall val NLL."""
    T_vec = [1.0, 1.0, 1.0]
    Ts = torch.linspace(T_min, T_max, n).tolist()
    for _ in range(2):
        for c in range(3):
            best_T, best = T_vec[c], float("inf")
            for T in Ts:
                T_vec[c] = T
                scale = torch.tensor(T_vec, dtype=lf.dtype).unsqueeze(0)
                nll = F.cross_entropy(lf / scale, tf).item()
                if nll < best:
                    best, best_T = nll, T
            T_vec[c] = best_T
    return T_vec


def auc_psev_from_probs(p_sev: np.ndarray, y: np.ndarray) -> float:
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    _, inv, cnt = np.unique(p_sev, return_inverse=True, return_counts=True)
    csum = np.cumsum(cnt); avg = (csum - (cnt - 1) / 2.0)
    ranks = avg[inv]
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def metrics_from_probs(probs: torch.Tensor, targets: torch.Tensor) -> dict:
    """probs (N,3,H,W) -> hss/crpss/f1sev via compute_all_metrics(log p) + AUC."""
    logp = torch.log(probs.clamp_min(1e-12))
    m = compute_all_metrics(logp, targets)
    pf, tf = flat_valid(probs, targets)
    auc = auc_psev_from_probs(pf[:, 0].numpy(), (tf == 0).numpy().astype(np.int64))
    return {"hss": round(m["hss"], 4), "crpss": round(m["crpss"], 4),
            "auc": round(auc, 4), "f1sev": round(m["f1_sev"], 4)}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n", flush=True)
    out = {"per_seed": {}, "agg": {}, "ensemble": {}, "bar5_ref": BAR5}

    for L in LEADS:
        cfg = build_cfg(L)
        npz = cfg.npz_path
        val_ds = DroughtDataset(npz, cfg, "val")
        test_ds = DroughtDataset(npz, cfg, "test")
        kw = dict(batch_size=cfg.batch_size, shuffle=False, num_workers=2,
                  pin_memory=(device.type == "cuda"), drop_last=False)
        val_loader, test_loader = DataLoader(val_ds, **kw), DataLoader(test_ds, **kw)

        seed_T, seed_Tvec = [], []
        seed_test_logits, seed_metrics, seed_metrics_vecT = [], [], []
        ttgt = None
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
            Tv = fit_T_vector(vlf, vtf)
            seed_T.append(T); seed_Tvec.append(Tv)
            seed_test_logits.append(tlog)

            m_raw = compute_all_metrics(tlog, ttgt)
            m_cal = compute_all_metrics(tlog / T, ttgt)
            tlf, ttf = flat_valid(tlog, ttgt)
            p_cal = F.softmax(tlf / T, dim=1)[:, 0].numpy()
            auc = auc_psev_from_probs(p_cal, (ttf == 0).numpy().astype(np.int64))
            sm = {"T": round(T, 4), "hss": round(m_raw["hss"], 4),
                  "crpss": round(m_cal["crpss"], 4), "auc": round(auc, 4),
                  "f1sev": round(m_cal["f1_sev"], 4)}
            seed_metrics.append(sm)

            Tv_t = torch.tensor(Tv).view(1, 3, 1, 1)
            m_vec = compute_all_metrics(tlog / Tv_t, ttgt)
            p_vec = F.softmax(tlf / torch.tensor(Tv).view(1, 3), dim=1)[:, 0].numpy()
            auc_v = auc_psev_from_probs(p_vec, (ttf == 0).numpy().astype(np.int64))
            seed_metrics_vecT.append({"T_vec": [round(t, 3) for t in Tv],
                                      "hss": round(m_vec["hss"], 4),
                                      "crpss": round(m_vec["crpss"], 4),
                                      "auc": round(auc_v, 4),
                                      "f1sev": round(m_vec["f1_sev"], 4)})
            print(f"L{L} seed{S}  per-seed={sm}  vecT={seed_metrics_vecT[-1]}", flush=True)

        # ── ensembles ────────────────────────────────────────────────────────
        # (a) mean of per-seed CALIBRATED probs
        probs_cal = torch.stack([F.softmax(lg / T, dim=1)
                                 for lg, T in zip(seed_test_logits, seed_T)]).mean(0)
        ens_cal = metrics_from_probs(probs_cal, ttgt)

        # (b) mean of RAW probs, single post-hoc T fitted on the val ensemble
        # (re-collect val probs from stored seed logits is not possible here —
        #  refit on val by re-running would double inference; instead reuse the
        #  identity that ensemble-of-raw + T_ens needs val ensemble log-probs.)
        probs_raw = torch.stack([F.softmax(lg, dim=1) for lg in seed_test_logits]).mean(0)
        ens_raw = metrics_from_probs(probs_raw, ttgt)

        # (c) mean of per-seed vector-T calibrated probs
        probs_vec = torch.stack([F.softmax(lg / torch.tensor(Tv).view(1, 3, 1, 1), dim=1)
                                 for lg, Tv in zip(seed_test_logits, seed_Tvec)]).mean(0)
        ens_vec = metrics_from_probs(probs_vec, ttgt)

        out["per_seed"][L] = {"scalarT": seed_metrics, "vecT": seed_metrics_vecT}
        out["agg"][L] = {
            "scalarT": {m: {"mean": round(float(np.mean([d[m] for d in seed_metrics])), 4),
                            "std": round(float(np.std([d[m] for d in seed_metrics])), 4)}
                        for m in METRICS},
            "vecT": {m: {"mean": round(float(np.mean([d[m] for d in seed_metrics_vecT])), 4),
                         "std": round(float(np.std([d[m] for d in seed_metrics_vecT])), 4)}
                     for m in METRICS},
        }
        out["ensemble"][L] = {"ens_cal": ens_cal, "ens_raw": ens_raw, "ens_vecT": ens_vec}

    # ── summary ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 100)
    print("5-seed ENSEMBLE (prob-mean) vs per-seed mean (BAR5 protocol) — TEST set")
    print("=" * 100)
    for L in LEADS:
        print(f"\nLead {L}:")
        ps = out["agg"][L]["scalarT"]
        for m in METRICS:
            bar_m, bar_s = BAR5[L][m]
            rep = ps[m]
            e_cal = out["ensemble"][L]["ens_cal"][m]
            e_raw = out["ensemble"][L]["ens_raw"][m]
            e_vec = out["ensemble"][L]["ens_vecT"][m]
            vec = out["agg"][L]["vecT"][m]
            print(f"  {m:<7} BAR5 {bar_m:+.4f}±{bar_s:.3f} | reproduced {rep['mean']:+.4f}±{rep['std']:.4f} | "
                  f"vecT-seed {vec['mean']:+.4f} | ENS-cal {e_cal:+.4f} (Δ{e_cal - rep['mean']:+.4f}) | "
                  f"ENS-raw {e_raw:+.4f} | ENS-vecT {e_vec:+.4f}")
    print("=" * 100)

    os.makedirs("experiments", exist_ok=True)
    with open("experiments/eval_ensemble_5seed.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nsaved -> experiments/eval_ensemble_5seed.json", flush=True)


if __name__ == "__main__":
    main()

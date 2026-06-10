#!/usr/bin/env python3
# scripts/eval_postproc_ensemble.py
"""Output-level (post-processing) levers on the calibrated 5-seed ensemble.

Two untried post-hoc transforms that target spatiotemporal structure:

  SMOOTH : mask-aware Gaussian smoothing of the ensemble class-prob maps
           (neighborhood post-processing — hedges against spatial position
           error / double-penalty; the output-level analogue of IB-1).
           sigma (in 0.25-deg pixels) tuned on val CRPSS.
  PRIOR  : IB-4 option B — calendar-conditioned class-transition prior.
           From TRAIN: P(y_{t+L}=k | y_t=j, target month m) (global 12x3x3
           per lead). Prior map built from the KNOWN current class map y_t
           (last input step — no leakage). Blend P = (1-a)*P_ens + a*P_prior,
           a tuned on val CRPSS.
  BOTH   : smooth at best sigma, then blend at best alpha (re-tuned on val).

All tuning on VAL ensemble probs; TEST reported once per variant.

Usage:  python scripts/eval_postproc_ensemble.py
Output: experiments/eval_postproc_ensemble.json
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CRISPConfig
from data.dataset import DroughtDataset
from models.drought_mamba import DroughtMamba
from training.metrics import compute_all_metrics

IGNORE = -1
LEADS = [1, 2, 3]
SEEDS = [42, 43, 44, 45, 46]
SIGMAS = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]          # pixels (0.25 deg each)
ALPHAS = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]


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


def fit_T(logits, targets, n=200):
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


def auc_psev_from_probs(p_sev, y):
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    _, inv, cnt = np.unique(p_sev, return_inverse=True, return_counts=True)
    csum = np.cumsum(cnt); avg = (csum - (cnt - 1) / 2.0)
    return float((avg[inv][y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def metrics_from_probs(probs_np, targets):
    """probs_np (N,3,H,W) numpy -> dict of hss/crpss/auc/f1sev."""
    probs = torch.from_numpy(probs_np.astype(np.float32))
    logp = torch.log(probs.clamp_min(1e-12))
    m = compute_all_metrics(logp, targets)
    B, C, H, W = probs.shape
    pf = probs.permute(0, 2, 3, 1).reshape(-1, C)
    tf = targets.reshape(-1)
    v = tf != IGNORE
    auc = auc_psev_from_probs(pf[v][:, 0].numpy(), (tf[v] == 0).numpy().astype(np.int64))
    return {"hss": round(m["hss"], 4), "crpss": round(m["crpss"], 4),
            "auc": round(auc, 4), "f1sev": round(m["f1_sev"], 4)}


def smooth_probs(probs, mask, sigma):
    """Mask-aware Gaussian smoothing per class channel, renormalized over classes.
    probs (N,3,H,W) np, mask (H,W) bool."""
    if sigma <= 0:
        return probs
    m = mask.astype(np.float32)
    sm_mask = gaussian_filter(m, sigma=sigma)
    out = np.empty_like(probs)
    for i in range(probs.shape[0]):
        for c in range(3):
            num = gaussian_filter(probs[i, c] * m, sigma=sigma)
            out[i, c] = np.where(m > 0, num / np.maximum(sm_mask, 1e-8), 0.0)
    s = out.sum(axis=1, keepdims=True)
    return np.where(s > 0, out / np.maximum(s, 1e-8), out)


def build_transition_prior(y_all, times_int, train_idx, lead):
    """trans[m-1, j] = P(y_{t+lead}=k | y_t=j, month(t+lead)=m) from TRAIN pairs.
    Returns (12, 3, 3); rows with no data fall back to train climatology."""
    trans = np.zeros((12, 3, 3), dtype=np.float64)
    counts = np.zeros((12, 3), dtype=np.float64)
    train_set = set(int(t) for t in train_idx)
    clim = np.zeros(3)
    for t in train_idx:
        yy = y_all[int(t)]
        for k in range(3):
            clim[k] += (yy == k).sum()
    clim /= max(clim.sum(), 1)
    for t in train_idx:
        t = int(t)
        if (t + lead) not in train_set:
            continue
        m = int(times_int[t + lead] % 100)
        y0, y1 = y_all[t], y_all[t + lead]
        ok = (y0 >= 0) & (y1 >= 0)
        for j in range(3):
            sel = ok & (y0 == j)
            n = sel.sum()
            if n == 0:
                continue
            counts[m - 1, j] += n
            for k in range(3):
                trans[m - 1, j, k] += ((y1[sel] == k).sum())
    for m in range(12):
        for j in range(3):
            if counts[m, j] > 0:
                trans[m, j] /= counts[m, j]
            else:
                trans[m, j] = clim
    return trans.astype(np.float32), clim.astype(np.float32)


def prior_maps(ds, y_all, times_int, trans, clim, mask):
    """(N,3,H,W) prior from current class map y_t via transition table."""
    H, W = mask.shape
    vr, vc = np.where(mask)
    N = len(ds.valid_t)
    out = np.zeros((N, 3, H, W), dtype=np.float32)
    for i, t in enumerate(ds.valid_t):
        t = int(t)
        m = int(times_int[t + ds.lead] % 100)
        y0 = y_all[t]                                     # (N_pix,)
        pri = np.empty((len(y0), 3), dtype=np.float32)
        valid = y0 >= 0
        pri[~valid] = clim
        for j in range(3):
            pri[valid & (y0 == j)] = trans[m - 1, j]
        out[i, :, vr, vc] = pri
    return out


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n", flush=True)
    out = {}

    for L in LEADS:
        cfg = build_cfg(L)
        kw = dict(batch_size=cfg.batch_size, shuffle=False, num_workers=2,
                  pin_memory=(device.type == "cuda"), drop_last=False)
        val_ds = DroughtDataset(cfg.npz_path, cfg, "val")
        test_ds = DroughtDataset(cfg.npz_path, cfg, "test")
        val_loader, test_loader = DataLoader(val_ds, **kw), DataLoader(test_ds, **kw)

        raw = np.load(cfg.npz_path, allow_pickle=False)
        mask = raw["mask_refined"].astype(bool)
        y_all = raw["y"].astype(np.int8)
        times_int = raw["times_int"]
        train_idx = raw["train_idx"]

        # ── ensemble probs (val + test) ──────────────────────────────────────
        vp_sum, tp_sum = None, None
        vtgt = ttgt = None
        for S in SEEDS:
            model = DroughtMamba(cfg).to(device)
            ck = torch.load(ckpt_path(L, S), map_location=device, weights_only=False)
            missing, unexpected = model.load_state_dict(ck["model_state"], strict=False)
            bad = [k for k in missing if "cascade_head" not in k] + list(unexpected)
            assert not bad, f"state_dict mismatch: {bad[:5]}"
            vlog, vtgt = collect(model, val_loader, device)
            tlog, ttgt = collect(model, test_loader, device)
            T = fit_T(vlog, vtgt)
            vp = F.softmax(vlog / T, dim=1)
            tp = F.softmax(tlog / T, dim=1)
            vp_sum = vp if vp_sum is None else vp_sum + vp
            tp_sum = tp if tp_sum is None else tp_sum + tp
            print(f"L{L} seed{S} T={T:.3f}", flush=True)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        vprobs = (vp_sum / len(SEEDS)).numpy()
        tprobs = (tp_sum / len(SEEDS)).numpy()

        base_val = metrics_from_probs(vprobs, vtgt)
        base_test = metrics_from_probs(tprobs, ttgt)
        print(f"L{L} ENS baseline  val={base_val}  test={base_test}", flush=True)

        # ── SMOOTH: tune sigma on val CRPSS ──────────────────────────────────
        sm_val = {}
        for s in SIGMAS:
            sm_val[s] = metrics_from_probs(smooth_probs(vprobs, mask, s), vtgt)
            print(f"L{L} smooth s={s}  val={sm_val[s]}", flush=True)
        best_s = max(sm_val, key=lambda s: sm_val[s]["crpss"])
        sm_test = metrics_from_probs(smooth_probs(tprobs, mask, best_s), ttgt) \
            if sm_val[best_s]["crpss"] > base_val["crpss"] else None

        # ── PRIOR: tune alpha on val CRPSS ───────────────────────────────────
        trans, clim = build_transition_prior(y_all, times_int, train_idx, L)
        v_prior = prior_maps(val_ds, y_all, times_int, trans, clim, mask)
        t_prior = prior_maps(test_ds, y_all, times_int, trans, clim, mask)
        pr_val = {}
        for a in ALPHAS:
            pr_val[a] = metrics_from_probs((1 - a) * vprobs + a * v_prior, vtgt)
            print(f"L{L} prior a={a}  val={pr_val[a]}", flush=True)
        best_a = max(pr_val, key=lambda a: pr_val[a]["crpss"])
        pr_test = metrics_from_probs((1 - best_a) * tprobs + best_a * t_prior, ttgt) \
            if pr_val[best_a]["crpss"] > base_val["crpss"] else None

        # ── BOTH (only if each helped val individually) ──────────────────────
        both_test = None
        if sm_test is not None and pr_test is not None:
            vb = (1 - best_a) * smooth_probs(vprobs, mask, best_s) + best_a * v_prior
            tb = (1 - best_a) * smooth_probs(tprobs, mask, best_s) + best_a * t_prior
            both_test = {"val": metrics_from_probs(vb, vtgt),
                         "test": metrics_from_probs(tb, ttgt)}

        out[L] = {
            "ens_baseline": {"val": base_val, "test": base_test},
            "smooth": {"val_grid": {str(s): m for s, m in sm_val.items()},
                       "best_sigma": best_s, "test": sm_test},
            "prior": {"val_grid": {str(a): m for a, m in pr_val.items()},
                      "best_alpha": best_a, "test": pr_test},
            "both": both_test,
        }

    print("\n" + "=" * 96)
    print("POST-PROCESSING on calibrated 5-seed ensemble — val-tuned, TEST-reported")
    print("=" * 96)
    for L in LEADS:
        r = out[L]
        print(f"\nLead {L}:  ENS baseline test {r['ens_baseline']['test']}")
        s = r["smooth"]
        print(f"  SMOOTH best_sigma={s['best_sigma']}  "
              f"{'test ' + str(s['test']) if s['test'] else 'no val gain -> skipped'}")
        p = r["prior"]
        print(f"  PRIOR  best_alpha={p['best_alpha']}  "
              f"{'test ' + str(p['test']) if p['test'] else 'no val gain -> skipped'}")
        if r["both"]:
            print(f"  BOTH   test {r['both']['test']}")
    print("=" * 96)

    os.makedirs("experiments", exist_ok=True)
    with open("experiments/eval_postproc_ensemble.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nsaved -> experiments/eval_postproc_ensemble.json", flush=True)


if __name__ == "__main__":
    main()

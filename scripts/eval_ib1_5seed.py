#!/usr/bin/env python3
# scripts/eval_ib1_5seed.py
"""Clean 5-seed TEST-set eval of IB-1 (650-km smoothed-SMP channel) vs the
deployed v1.0 bar (mamba_dual_seed_{42..46}).

Why this script exists
----------------------
IB-1 (the data-strategy doc's top-rated [H] inductive bias — hand each pixel its
650-km regional drought regime as an explicit channel, bypassing the model's
~1.25-degree learned receptive field) was only ever scored single-seed, then
folded into the `ib13` combo (IB-1 + the mixed IB-3) for its sole 5-seed test,
where it washed out. This runs IB-1 ALONE at 5 seeds and judges it on the
project's primary probabilistic metric (calibrated CRPSS) plus AUC/HSS/f1_sev.

Metric path is identical to scripts/eval_dw_temporal.py / eval_ablations_test.py:
rebuild each model from its OWN saved cfg (strict shape assert + strict
state_dict load), reproduce inputs via load_data(cfg), fit T on val NLL, report
test raw-HSS / cal-CRPSS / cal-AUC(P(SEV)) / cal-f1_sev.

Comparison target: the deployed v1.0 5-seed bar (NOT abl_bar) — same baseline the
ib13 and SWA 5-seed evals used.

Merge criterion (strict, per the project git workflow): IB-1 must not regress the
bar on ANY primary metric (CRPSS, AUC, HSS, f1_sev) at ANY lead, and should
improve CRPSS at >=2 leads beyond the 5-seed noise band.

Usage:  python scripts/eval_ib1_5seed.py
Output: experiments/eval_ib1_5seed.json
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
SEEDS = [42, 43, 44, 45, 46]
METRICS = ["hss", "crpss", "auc", "f1sev"]

# Deployed v1.0 bar (5-seed, calibrated, TEST) — canonical reference from the results notes.
# NOTE: the production bar checkpoints (mamba_dual_seed_*, made by train_multiseed)
# save a cfg that does NOT faithfully rebuild their architecture, so they cannot be
# re-scored via rebuild-from-cfg. The established convention (used by the ib13 and
# SWA 5-seed evals) is to compare new 5-seed runs against these published BAR5 numbers,
# computed with the same metric machinery (compute_all_metrics + per-seed val-NLL T).
BAR5 = {
    1: {"hss": (0.4488, 0.003), "crpss": (0.3697, 0.013), "auc": (0.892, 0.026), "f1sev": (0.4875, 0.006)},
    2: {"hss": (0.2721, 0.006), "crpss": (0.181, 0.044),  "auc": (0.851, 0.017), "f1sev": (0.3010, 0.008)},
    3: {"hss": (0.1780, 0.008), "crpss": (0.109, 0.037),  "auc": (0.805, 0.079), "f1sev": (0.1999, 0.009)},
}


def ib1_dir(seed: int, lead: int) -> str:
    """IB-1-only checkpoint dir. Seed 42 reuses the existing single-seed run
    (abl_ib1_smooth_lead{L}, launched IB-1-only); seeds 43-46 are this run."""
    if seed == 42:
        return f"abl_ib1_smooth_lead{lead}"
    return f"ib1smooth_seed{seed}_lead{lead}"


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
           getattr(cfg, "tc_channels", True), getattr(cfg, "month_encoding", True),
           getattr(cfg, "smp_smooth_file", None))
    if key not in _DCACHE:
        cfg.device = str(device)
        _DCACHE[key] = load_data(cfg)
    return _DCACHE[key]


def eval_ckpt(ckpt_dir, device):
    """Rebuild from saved cfg, reproduce inputs, return test metrics dict (or None)."""
    path = os.path.join("checkpoints", ckpt_dir, "best_model.pt")
    if not os.path.exists(path):
        return None
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    cfg.device = str(device)

    model = DroughtMamba(cfg).to(device)
    model.load_state_dict(ck["model_state"], strict=True)  # strict: arch mismatch raises
    model.eval()

    data = get_loaders(cfg, device)
    val_loader, test_loader = data["val_loader"], data["test_loader"]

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


def agg(per_seed: list[dict]) -> dict:
    """mean/std over seeds for each metric; ignores missing (None) seeds."""
    vals = {m: np.array([d[m] for d in per_seed if d is not None], dtype=float)
            for m in METRICS}
    return {m: {"mean": round(float(v.mean()), 4),
                "std": round(float(v.std()), 4),
                "n": int(v.size)}
            for m, v in vals.items()}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n", flush=True)

    out = {"per_seed": {"ib1": {}}, "agg": {"ib1": {}},
           "bar5_ref": {L: BAR5[L] for L in LEADS}, "delta": {}, "missing": []}

    for L in LEADS:
        ib1_seeds = []
        for S in SEEDS:
            id_ = ib1_dir(S, L)
            i = eval_ckpt(id_, device)
            if i is None:
                out["missing"].append(id_)
            ib1_seeds.append(i)
            print(f"L{L} seed{S}  ib1({id_})={i}", flush=True)
        out["per_seed"]["ib1"][L] = ib1_seeds
        out["agg"]["ib1"][L] = agg(ib1_seeds)
        out["delta"][L] = {m: round(out["agg"]["ib1"][L][m]["mean"] - BAR5[L][m][0], 4)
                           for m in METRICS}

    # ── summary table ────────────────────────────────────────────────────────
    print("\n" + "=" * 92)
    print("IB-1 (650km smoothed SMP, 5-seed) vs deployed v1.0 bar (BAR5 ref) — TEST set")
    print("=" * 92)
    for L in LEADS:
        print(f"\nLead {L}:")
        for m in METRICS:
            bm, bs = BAR5[L][m]; i = out["agg"]["ib1"][L][m]
            d = out["delta"][L][m]
            flag = ""
            if d < -0.005:
                flag = "  <-- REGRESSION"
            print(f"  {m:<7} bar {bm:+.4f}±{bs:.3f}           "
                  f"ib1 {i['mean']:+.4f}±{i['std']:.4f} (n={i['n']})   "
                  f"Δ {d:+.4f}{flag}")

    # ── strict merge verdict ───────────────────────────────────────────────────
    regress = False
    crpss_gain_leads = 0
    for L in LEADS:
        d = out["delta"][L]
        if any(d[m] < -0.005 for m in METRICS):
            regress = True
        if d["crpss"] >= 0.01:
            crpss_gain_leads += 1
    merge = (not regress) and crpss_gain_leads >= 2
    verdict = ("MERGE CANDIDATE — no lead regresses any primary metric; "
               f"CRPSS gain>=+0.01 at {crpss_gain_leads}/3 leads"
               if merge else
               "WITHIN CEILING — do not merge "
               f"(regression={'yes' if regress else 'no'}; "
               f"CRPSS gain>=+0.01 at {crpss_gain_leads}/3 leads)")
    print("\n" + "=" * 92)
    print(f"VERDICT: {verdict}")
    print("Note: 5-seed bar CRPSS std at L2 is ~0.044 — treat |Δ| < ~0.04 as within noise.")
    print("=" * 92)
    out["verdict"] = verdict

    if out["missing"]:
        print(f"\nWARNING: {len(out['missing'])} missing checkpoints: {sorted(set(out['missing']))}")

    os.makedirs("experiments", exist_ok=True)
    with open("experiments/eval_ib1_5seed.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nsaved -> experiments/eval_ib1_5seed.json", flush=True)


if __name__ == "__main__":
    main()

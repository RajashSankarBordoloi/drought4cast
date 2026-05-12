#!/usr/bin/env python3
"""
Threshold recalibration diagnostic for v3_temporal.

Question: Is P(SEV) on true-SEV pixels at onset windows statistically distinguishable
from P(SEV) on land pixels in matched non-onset (climatologically calm) test windows?

If yes at some threshold thr < 0.33 (the default argmax cutoff): we have an operational
elevated-risk detector even though argmax misses.

Inputs:
  onset_eval_pairs.json     — 6 onset (t, lead, target) pairs
  non_onset_eval_pairs.json — 21 matched controls (target_sev<1%, max_sev_input<5%)

Outputs:
  experiments/threshold_recalibration.json
  experiments/threshold_recalibration.png
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import CRISPConfig
from models.v2_drought_net import DroughtNetV2
from utils.dataset import DroughtDataset


ONSET_JSON     = "onset_eval_pairs.json"
NON_ONSET_JSON = "non_onset_eval_pairs.json"
V3_CKPTS = {
    1: "checkpoints/v3_temporal_seed_42/best_model.pt",
    2: "checkpoints/v3_temporal_lead2_seed_42/best_model.pt",
    3: "checkpoints/v3_temporal_lead3_seed_42/best_model.pt",
}

THRESHOLDS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.33]

OUT_DIR  = Path("experiments")
OUT_JSON = OUT_DIR / "threshold_recalibration.json"
OUT_PNG  = OUT_DIR / "threshold_recalibration.png"


def build_v3_cfg():
    cfg = CRISPConfig()
    cfg.use_two_stream        = True
    cfg.use_patch_transformer = False
    cfg.use_hilbert_spatial   = False
    return cfg


@torch.no_grad()
def predict_psev(model, x, device):
    x      = x.unsqueeze(0).to(device)
    logits = model(x)["logits"]
    probs  = F.softmax(logits, dim=1)[0]
    return probs[0].cpu().numpy()        # SEV class is 0 → (H, W)


def main():
    OUT_DIR.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(ONSET_JSON)     as f: onset_pairs     = json.load(f)
    with open(NON_ONSET_JSON) as f: non_onset_pairs = json.load(f)
    print(f"Onset pairs:     {len(onset_pairs)}")
    print(f"Non-onset pairs: {len(non_onset_pairs)}")

    cfg = build_v3_cfg()
    npz = cfg.npz_path
    raw   = np.load(npz, allow_pickle=False)
    mask  = raw["mask_refined"].astype(bool)
    y_all = raw["y"].astype(np.int8)
    vr, vc = np.where(mask)
    H, W  = mask.shape

    # Build per-lead datasets and models
    v3_datasets = {}
    v3_t2i      = {}
    v3_models   = {}
    for L, path in V3_CKPTS.items():
        cfg_L = build_v3_cfg(); cfg_L.lead = L
        ds = DroughtDataset(npz, cfg_L, "test")
        v3_datasets[L] = ds
        v3_t2i[L] = {int(t): i for i, t in enumerate(ds.valid_t)}
        m = DroughtNetV2(cfg_L).to(device)
        ck = torch.load(path, map_location=device, weights_only=False)
        m.load_state_dict(ck["model_state"])
        m.eval()
        v3_models[L] = m
        print(f"v3_temporal L={L} loaded  val_HSS={ck.get('best_score', float('nan')):.4f}")

    def run_pair(p):
        t_idx = int(p["t_idx"]); L = int(p["lead"]); tgt = int(p["target_idx"])
        if t_idx not in v3_t2i[L]:
            return None, None
        i = v3_t2i[L][t_idx]
        x, _ = v3_datasets[L][i]
        psev = predict_psev(v3_models[L], x, device)
        gt = np.full((H, W), -1, dtype=np.int8)
        gt[vr, vc] = y_all[tgt]
        return psev, gt

    # ── Onset: collect P(SEV) values on true-SEV pixels AND on all land pixels ──
    onset_psev_on_sev   = []   # for recall
    onset_psev_all_land = []   # for precision counterpart
    onset_y_sev_all     = []   # 1 if pixel is true-SEV, else 0  (per all-land pixel)
    per_onset_summary   = []

    for p in onset_pairs:
        psev, gt = run_pair(p)
        if psev is None:
            print(f"WARN onset pair t_idx={p['t_idx']} L={p['lead']} skipped")
            continue
        valid = mask & (gt >= 0)
        y_sev = (gt == 0).astype(np.int8)[valid]
        p_l   = psev[valid]
        onset_psev_all_land.append(p_l)
        onset_y_sev_all.append(y_sev)
        if y_sev.sum() > 0:
            onset_psev_on_sev.append(p_l[y_sev == 1])
        per_onset_summary.append({
            "t_month":       int(p["t_month"]),
            "target_month":  int(p["target_month"]),
            "lead":          int(p["lead"]),
            "n_true_sev":    int(y_sev.sum()),
            "n_land":        int(valid.sum()),
            "mean_psev_on_sev": float(p_l[y_sev == 1].mean()) if y_sev.sum() > 0 else 0.0,
            "mean_psev_land":   float(p_l.mean()),
        })

    onset_psev_on_sev   = np.concatenate(onset_psev_on_sev)    # 1D
    onset_psev_all_land = np.concatenate(onset_psev_all_land)
    onset_y_sev_all     = np.concatenate(onset_y_sev_all)
    print(f"\nOnset pooled: n_true_sev={int(onset_y_sev_all.sum())}  "
          f"n_land={len(onset_y_sev_all)}  "
          f"mean_P(SEV|true SEV)={onset_psev_on_sev.mean():.3f}")

    # ── Non-onset: collect P(SEV) on all land pixels (FPR proxy) ──────────────
    nonset_psev_land = []
    nonset_y_sev     = []
    per_nonset_summary = []
    for p in non_onset_pairs:
        psev, gt = run_pair(p)
        if psev is None:
            print(f"WARN non-onset pair t_idx={p['t_idx']} L={p['lead']} skipped")
            continue
        valid = mask & (gt >= 0)
        y_sev = (gt == 0).astype(np.int8)[valid]
        p_l   = psev[valid]
        nonset_psev_land.append(p_l)
        nonset_y_sev.append(y_sev)
        per_nonset_summary.append({
            "t_month":       int(p["t_month"]),
            "target_month":  int(p["target_month"]),
            "lead":          int(p["lead"]),
            "n_true_sev":    int(y_sev.sum()),
            "target_sev_pct": float(p["target_sev"]),
            "mean_psev_land": float(p_l.mean()),
            "frac_psev_gt_0.20": float((p_l > 0.20).mean()),
        })
    nonset_psev_land = np.concatenate(nonset_psev_land)
    nonset_y_sev     = np.concatenate(nonset_y_sev)
    print(f"Non-onset pooled: n_land={len(nonset_psev_land)}  "
          f"true_SEV_in_controls={int(nonset_y_sev.sum())}  "
          f"mean_P(SEV)={nonset_psev_land.mean():.3f}")

    # ── Threshold sweep ───────────────────────────────────────────────────────
    rows = []
    print("\n" + "=" * 88)
    print(f"{'thr':>6} | {'onset_recall_SEV':>16} | {'onset_FAR':>10} | "
          f"{'nonset_FAR':>10} | {'lift':>8} | {'onset_prec':>10}")
    print("-" * 88)
    for thr in THRESHOLDS:
        # onset recall: P(SEV)>thr on true-SEV pixels
        recall = float((onset_psev_on_sev > thr).mean())
        # onset false alarm rate (on non-SEV land in onset windows)
        onset_far = float((onset_psev_all_land[onset_y_sev_all == 0] > thr).mean())
        # onset precision among predicted positives in onset windows
        pred_pos = onset_psev_all_land > thr
        tp = int(((onset_y_sev_all == 1) & pred_pos).sum())
        fp = int(((onset_y_sev_all == 0) & pred_pos).sum())
        prec = tp / max(tp + fp, 1)
        # non-onset FAR: any pixel in non-onset windows that fires (mostly land is ND)
        nonset_far = float((nonset_psev_land > thr).mean())
        lift = recall / max(nonset_far, 1e-6)
        rows.append({
            "threshold":      thr,
            "onset_recall":   recall,
            "onset_far":      onset_far,
            "onset_precision": prec,
            "nonset_far":     nonset_far,
            "recall_over_nonset_far": lift,
        })
        print(f"{thr:>6.2f} | {recall:>16.3f} | {onset_far:>10.3f} | "
              f"{nonset_far:>10.3f} | {lift:>8.2f} | {prec:>10.3f}")
    print("=" * 88)

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # (a) recall vs FAR curve
    thrs = [r["threshold"] for r in rows]
    rec  = [r["onset_recall"] for r in rows]
    o_far = [r["onset_far"]   for r in rows]
    n_far = [r["nonset_far"]  for r in rows]
    axes[0].plot(thrs, rec,   "o-", color="C3", label="Onset recall_SEV")
    axes[0].plot(thrs, o_far, "s--", color="C1", label="Onset FAR (non-SEV land)")
    axes[0].plot(thrs, n_far, "x--", color="C0", label="Non-onset FAR (control)")
    axes[0].axvline(0.33, color="grey", linestyle=":", alpha=0.5, label="argmax thr=0.33")
    axes[0].set_xlabel("P(SEV) threshold")
    axes[0].set_ylabel("rate")
    axes[0].set_title("Recall vs false-alarm rate")
    axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)

    # (b) P(SEV) distribution: onset-SEV vs non-onset land
    axes[1].hist(onset_psev_on_sev, bins=40, range=(0, 0.6), alpha=0.6,
                 color="C3", label=f"Onset true-SEV pixels (n={len(onset_psev_on_sev)})",
                 density=True)
    axes[1].hist(nonset_psev_land, bins=40, range=(0, 0.6), alpha=0.5,
                 color="C0", label=f"Non-onset land pixels (n={len(nonset_psev_land)})",
                 density=True)
    axes[1].axvline(onset_psev_on_sev.mean(), color="C3", linestyle="--",
                    label=f"mean onset-SEV = {onset_psev_on_sev.mean():.3f}")
    axes[1].axvline(nonset_psev_land.mean(), color="C0", linestyle="--",
                    label=f"mean non-onset = {nonset_psev_land.mean():.3f}")
    axes[1].set_xlabel("P(SEV)"); axes[1].set_ylabel("density")
    axes[1].set_title("P(SEV) distributions")
    axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)

    # (c) ROC: onset-SEV pixels (positives) vs non-onset land (negatives, as control)
    # Build single classification problem: P(SEV) on onset-SEV pixels as positives,
    # P(SEV) on non-onset land (all pixels) as negatives.
    y_score = np.concatenate([onset_psev_on_sev, nonset_psev_land])
    y_true  = np.concatenate([np.ones_like(onset_psev_on_sev),
                              np.zeros_like(nonset_psev_land)])
    # ROC
    order = np.argsort(-y_score)
    y_sorted = y_true[order]
    tpr = np.cumsum(y_sorted) / y_sorted.sum()
    fpr = np.cumsum(1 - y_sorted) / (len(y_sorted) - y_sorted.sum())
    auc = float(np.trapz(tpr, fpr))
    axes[2].plot(fpr, tpr, color="C3", label=f"AUC = {auc:.3f}")
    axes[2].plot([0, 1], [0, 1], "--", color="grey", alpha=0.5)
    axes[2].set_xlabel("FPR (non-onset land)")
    axes[2].set_ylabel("TPR (onset true-SEV)")
    axes[2].set_title("ROC: separability")
    axes[2].legend(); axes[2].grid(alpha=0.3)

    fig.suptitle("v3_temporal threshold recalibration — onset vs matched controls", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=110, bbox_inches="tight")
    print(f"\nSaved figure: {OUT_PNG}")

    summary = {
        "n_onset_pairs":     len(per_onset_summary),
        "n_nonset_pairs":    len(per_nonset_summary),
        "onset_n_true_sev":  int(onset_y_sev_all.sum()),
        "onset_n_land":      int(len(onset_y_sev_all)),
        "nonset_n_land":     int(len(nonset_psev_land)),
        "onset_mean_psev_on_sev": float(onset_psev_on_sev.mean()),
        "nonset_mean_psev_land":  float(nonset_psev_land.mean()),
        "auc_onset_sev_vs_nonset_land": auc,
        "threshold_sweep": rows,
        "per_onset":       per_onset_summary,
        "per_nonset":      per_nonset_summary,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved JSON:   {OUT_JSON}")

    # ── Verdict ───────────────────────────────────────────────────────────────
    print("\n=== Verdict ===")
    print(f"AUC (onset-SEV vs non-onset land) = {auc:.3f}")
    if auc >= 0.80:
        print("  → STRONG separability. Threshold recalibration is viable.")
    elif auc >= 0.65:
        print("  → MODERATE separability. Useful as elevated-risk signal but not crisp detection.")
    else:
        print("  → WEAK separability. Threshold tuning unlikely to rescue.")


if __name__ == "__main__":
    main()

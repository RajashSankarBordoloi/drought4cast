#!/usr/bin/env python3
"""
Elevated-risk evaluation for mamba_dual (5 seeds × 3 leads = 15 checkpoints).

Adds threshold-based metrics alongside the existing HSS/CRPSS:
  - recall_SEV@thr  : fraction of true-SEV pixels with P(SEV) > thr (test set)
  - test_FAR@thr    : fraction of true non-SEV pixels with P(SEV) > thr (test set)
  - onset_recall@thr: recall_SEV@thr on the 6 onset (t, lead) diagnostic pairs
  - nonset_FAR@thr  : FAR on the 21 matched non-onset controls
  - auc             : ROC AUC (onset true-SEV pixels vs non-onset land pixels)

Thresholds evaluated: [0.15, 0.20, 0.25]

Outputs:
  experiments/eval_elevated_risk.json
  experiments/eval_elevated_risk.png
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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import CRISPConfig
from models.drought_mamba import DroughtMamba
from data.dataset import DroughtDataset

LEADS  = [1, 2, 3]
SEEDS  = [42, 43, 44, 45, 46]
THRS   = [0.15, 0.20, 0.25]

ONSET_JSON     = "onset_eval_pairs.json"
NON_ONSET_JSON = "non_onset_eval_pairs.json"

OUT_DIR  = Path("experiments")
OUT_JSON = OUT_DIR / "eval_elevated_risk.json"
OUT_PNG  = OUT_DIR / "eval_elevated_risk.png"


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
def infer_single(model, x, device, T: float = 1.0):
    """Run one sample (C, T, H, W) tensor → calibrated P(SEV) map (H, W) numpy."""
    from data.calibration import apply_temperature
    x_in   = x.unsqueeze(0).to(device)
    logits = model(x_in)["logits"]                     # (1, 3, H, W)
    if T != 1.0:
        logits = apply_temperature(logits, T)
    probs  = F.softmax(logits, dim=1)[0]               # (3, H, W)
    return probs[0].cpu().numpy()                      # (H, W)


def run_dataset(model, dataset, device, T: float = 1.0):
    """Inference over all items in dataset. Returns list of (p_sev_map, y_np)."""
    results = []
    for i in range(len(dataset)):
        x, y = dataset[i]
        p_sev = infer_single(model, x, device, T=T)
        y_np  = y.numpy() if isinstance(y, torch.Tensor) else y
        results.append((p_sev, y_np))
    return results


def threshold_metrics(p_sev, y, mask, thr):
    """Recall/FAR/precision at thr on land pixels."""
    valid  = mask & (y >= 0)
    y_sev  = (y == 0).astype(np.int32)[valid]
    p_vals = p_sev[valid]
    pred   = (p_vals > thr).astype(np.int32)
    tp = int(((pred == 1) & (y_sev == 1)).sum())
    fp = int(((pred == 1) & (y_sev == 0)).sum())
    fn = int(((pred == 0) & (y_sev == 1)).sum())
    tn = int(((pred == 0) & (y_sev == 0)).sum())
    recall    = tp / max(tp + fn, 1)
    far       = fp / max(fp + tn, 1)
    precision = tp / max(tp + fp, 1)
    return recall, far, precision


def compute_auc(pos_scores, neg_scores):
    """AUC between positive and negative score arrays (Wilcoxon-Mann-Whitney)."""
    y_score = np.concatenate([pos_scores, neg_scores])
    y_true  = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
    order   = np.argsort(-y_score)
    y_s     = y_true[order]
    tpr     = np.cumsum(y_s)     / max(y_s.sum(), 1)
    fpr     = np.cumsum(1 - y_s) / max((len(y_s) - y_s.sum()), 1)
    return float(np.trapz(tpr, fpr))


def main():
    OUT_DIR.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    with open(ONSET_JSON)     as f: onset_pairs     = json.load(f)
    with open(NON_ONSET_JSON) as f: non_onset_pairs = json.load(f)
    print(f"Onset pairs: {len(onset_pairs)}   Non-onset controls: {len(non_onset_pairs)}")

    # ── Preload data ──────────────────────────────────────────────────────────
    cfg0 = build_cfg(1)
    npz  = cfg0.npz_path
    raw  = np.load(npz, allow_pickle=False)
    mask = raw["mask_refined"].astype(bool)
    y_all = raw["y"].astype(np.int8)
    vr, vc = np.where(mask)
    H, W   = mask.shape

    # Build per-lead test datasets (shared across seeds)
    test_datasets  = {L: DroughtDataset(npz, build_cfg(L), "test")  for L in LEADS}
    test_t2i       = {L: {int(t): i for i, t in enumerate(test_datasets[L].valid_t)}
                      for L in LEADS}

    # ── Main loop ─────────────────────────────────────────────────────────────
    all_results = {}   # lead → list of per-seed dicts

    for lead in LEADS:
        print(f"\n{'='*60}")
        print(f"Lead = {lead}")
        print(f"{'='*60}")
        all_results[lead] = []

        for seed in SEEDS:
            path = ckpt_path(lead, seed)
            cfg  = build_cfg(lead)
            model = DroughtMamba(cfg).to(device)
            ck    = torch.load(path, map_location=device, weights_only=False)
            model.load_state_dict(ck["model_state"], strict=False)
            model.eval()
            T = float(ck.get("temperature", 1.0))
            print(f"\n  seed={seed}  val_HSS={ck.get('best_score', float('nan')):.4f}  T={T:.4f}")

            # ── Full test-set inference (calibrated) ──────────────────────────
            test_res  = run_dataset(model, test_datasets[lead], device, T=T)
            # Only count land pixels that have a valid class (≥0)
            psev_all  = np.concatenate([r[0][(mask) & (r[1] >= 0)] for r in test_res])
            yall_flat = np.concatenate([r[1][(mask) & (r[1] >= 0)] for r in test_res])
            y_sev_flat = (yall_flat == 0).astype(np.int32)
            # Test-set FAR at each threshold (among non-SEV land pixels)
            test_thr_metrics = {}
            for thr in THRS:
                pred_pos = psev_all > thr
                n_true_sev = y_sev_flat.sum()
                n_non_sev  = (y_sev_flat == 0).sum()
                recall    = int(((pred_pos) & (y_sev_flat == 1)).sum()) / max(n_true_sev, 1)
                far       = int(((pred_pos) & (y_sev_flat == 0)).sum()) / max(n_non_sev, 1)
                precision = int(((pred_pos) & (y_sev_flat == 1)).sum()) / max(int(pred_pos.sum()), 1)
                test_thr_metrics[thr] = {
                    "recall": float(recall),
                    "far":    float(far),
                    "prec":   float(precision),
                }
                print(f"    test  thr={thr:.2f}  recall={recall:.3f}  far={far:.3f}  prec={precision:.3f}")

            # ── Onset pairs ───────────────────────────────────────────────────
            onset_psev_on_sev   = []
            onset_psev_all_land = []
            onset_y_sev_all     = []
            for p in onset_pairs:
                if int(p["lead"]) != lead:
                    continue
                t_idx = int(p["t_idx"])
                tgt   = int(p["target_idx"])
                if t_idx not in test_t2i[lead]:
                    continue
                i = test_t2i[lead][t_idx]
                x, _ = test_datasets[lead][i]
                p_sev = infer_single(model, x, device)
                gt = np.full((H, W), -1, dtype=np.int8)
                gt[vr, vc] = y_all[tgt]
                valid = mask & (gt >= 0)
                y_sev = (gt == 0).astype(np.int32)[valid]
                pvals = p_sev[valid]
                onset_psev_all_land.append(pvals)
                onset_y_sev_all.append(y_sev)
                if y_sev.sum() > 0:
                    onset_psev_on_sev.append(pvals[y_sev == 1])

            onset_psev_on_sev   = np.concatenate(onset_psev_on_sev)   if onset_psev_on_sev   else np.array([])
            onset_psev_all_land = np.concatenate(onset_psev_all_land) if onset_psev_all_land else np.array([])
            onset_y_sev_all     = np.concatenate(onset_y_sev_all)     if onset_y_sev_all     else np.array([], dtype=np.int32)
            n_onset_sev = int(onset_y_sev_all.sum()) if len(onset_y_sev_all) else 0

            onset_thr_metrics = {}
            for thr in THRS:
                if n_onset_sev > 0:
                    recall = float((onset_psev_on_sev > thr).mean())
                else:
                    recall = float("nan")
                pred_pos = onset_psev_all_land > thr
                fp  = int(((onset_y_sev_all == 0) & pred_pos).sum())
                tn  = int(((onset_y_sev_all == 0) & ~pred_pos).sum())
                far = fp / max(fp + tn, 1)
                tp  = int(((onset_y_sev_all == 1) & pred_pos).sum())
                prec = tp / max(tp + fp, 1)
                onset_thr_metrics[thr] = {
                    "recall": recall,
                    "far":    float(far),
                    "prec":   float(prec),
                }
                print(f"    onset thr={thr:.2f}  recall={recall:.3f}  far={far:.3f}  prec={prec:.3f}  n_sev={n_onset_sev}")

            # ── Non-onset controls ────────────────────────────────────────────
            nonset_psev_land = []
            for p in non_onset_pairs:
                if int(p["lead"]) != lead:
                    continue
                t_idx = int(p["t_idx"])
                tgt   = int(p["target_idx"])
                if t_idx not in test_t2i[lead]:
                    continue
                i = test_t2i[lead][t_idx]
                x, _ = test_datasets[lead][i]
                p_sev = infer_single(model, x, device)
                gt = np.full((H, W), -1, dtype=np.int8)
                gt[vr, vc] = y_all[tgt]
                valid = mask & (gt >= 0)
                nonset_psev_land.append(p_sev[valid])

            nonset_psev_land = np.concatenate(nonset_psev_land) if nonset_psev_land else np.array([])

            nonset_thr_metrics = {}
            for thr in THRS:
                far = float((nonset_psev_land > thr).mean()) if len(nonset_psev_land) else float("nan")
                nonset_thr_metrics[thr] = {"far": far}
                print(f"    ctrl  thr={thr:.2f}  far={far:.3f}  n_land={len(nonset_psev_land)}")

            # ── AUC ──────────────────────────────────────────────────────────
            auc = compute_auc(onset_psev_on_sev, nonset_psev_land) \
                  if len(onset_psev_on_sev) > 0 and len(nonset_psev_land) > 0 \
                  else float("nan")
            print(f"    AUC (onset-SEV vs nonset-land) = {auc:.4f}")

            all_results[lead].append({
                "seed":  seed,
                "auc":   auc,
                "test":  {str(t): v for t, v in test_thr_metrics.items()},
                "onset": {str(t): v for t, v in onset_thr_metrics.items()},
                "ctrl":  {str(t): v for t, v in nonset_thr_metrics.items()},
            })

    # ── Aggregate ─────────────────────────────────────────────────────────────
    def agg(vals):
        v = np.array([x for x in vals if not np.isnan(x)])
        return float(v.mean()), float(v.std(ddof=1) if len(v) > 1 else 0.0)

    summary = {}
    print("\n\n" + "=" * 80)
    print("SUMMARY (mean ± std across 5 seeds)")
    print("=" * 80)
    for lead in LEADS:
        rows = all_results[lead]
        aucs = [r["auc"] for r in rows]
        auc_m, auc_s = agg(aucs)
        print(f"\nLead = {lead}   AUC = {auc_m:.3f} ± {auc_s:.3f}")
        print(f"  {'thr':>4}  {'test_recall':>12}  {'test_FAR':>9}  "
              f"{'onset_recall':>13}  {'ctrl_FAR':>9}  {'lift(o/c)':>10}")
        print(f"  {'-'*70}")
        thr_summary = {}
        for thr in THRS:
            t_rec = agg([r["test"][str(thr)]["recall"]  for r in rows])
            t_far = agg([r["test"][str(thr)]["far"]     for r in rows])
            o_rec = agg([r["onset"][str(thr)]["recall"] for r in rows])
            c_far = agg([r["ctrl"][str(thr)]["far"]     for r in rows])
            lift  = o_rec[0] / max(c_far[0], 1e-6)
            print(f"  {thr:.2f}  "
                  f"{t_rec[0]:>7.3f}±{t_rec[1]:.3f}  "
                  f"{t_far[0]:>5.3f}±{t_far[1]:.3f}  "
                  f"{o_rec[0]:>8.3f}±{o_rec[1]:.3f}  "
                  f"{c_far[0]:>5.3f}±{c_far[1]:.3f}  "
                  f"{lift:>9.2f}×")
            thr_summary[str(thr)] = {
                "test_recall": t_rec, "test_far": t_far,
                "onset_recall": o_rec, "ctrl_far": c_far, "lift": lift,
            }
        summary[str(lead)] = {"auc": (auc_m, auc_s), "thresholds": thr_summary,
                               "per_seed": rows}
    print("=" * 80)

    with open(OUT_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved JSON: {OUT_JSON}")

    # ── Plot: onset_recall and ctrl_FAR vs threshold per lead ─────────────────
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=False)
    colors = {"onset_recall": "C3", "test_recall": "C1", "ctrl_far": "C0"}

    for ax, lead in zip(axes, LEADS):
        rows = all_results[lead]
        for thr_key, label, color, ls in [
            ("onset", "onset_recall_SEV", "C3", "-o"),
            ("test",  "test_recall_SEV",  "C1", "-s"),
            ("ctrl",  "ctrl_FAR",         "C0", "--x"),
        ]:
            means, stds = [], []
            for thr in THRS:
                key = "recall" if thr_key != "ctrl" else "far"
                vals = [r[thr_key][str(thr)][key] for r in rows
                        if not np.isnan(r[thr_key][str(thr)][key])]
                m, s = (float(np.mean(vals)), float(np.std(vals, ddof=1) if len(vals)>1 else 0.0))
                means.append(m); stds.append(s)
            ax.errorbar(THRS, means, yerr=stds, fmt=ls, label=label, color=color,
                        capsize=4, markersize=6)

        auc_m, auc_s = agg([r["auc"] for r in rows])
        ax.set_title(f"Lead {lead}  (AUC={auc_m:.3f}±{auc_s:.3f})", fontsize=10)
        ax.set_xlabel("P(SEV) threshold")
        ax.set_ylabel("rate")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        ax.set_xticks(THRS)

    fig.suptitle("mamba_dual elevated-risk metrics (5-seed mean ± std)", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=110, bbox_inches="tight")
    print(f"Saved PNG:  {OUT_PNG}")


if __name__ == "__main__":
    main()

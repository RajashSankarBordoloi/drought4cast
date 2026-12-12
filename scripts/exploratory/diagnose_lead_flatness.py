#!/usr/bin/env python3
# scripts/diagnose_lead_flatness.py
"""
Quantify whether lead=1/2/3 predictions are under-differentiated.

For each common test input window t and each land pixel p, compute:
  model_div(t,p) = std([P_SEV_lead1(t,p), P_SEV_lead2(t,p), P_SEV_lead3(t,p)])
  gt_div(t,p)    = std([1{SEV at t+1,p}, 1{SEV at t+2,p}, 1{SEV at t+3,p}])

The ratio mean_t(model_div) / mean_t(gt_div) per pixel tells us:
  ~1 → model differentiates across leads as much as the ground truth
  <<1 → model under-differentiates (flatness problem)
  >>1 → model over-differentiates (noisy)

Outputs:
  experiments/diagnose_lead_flatness.json  — summary stats
  experiments/diagnose_lead_flatness.png   — 4-panel figure
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import CRISPConfig
from models.drought_mamba import DroughtMamba
from data.dataset import DroughtDataset


CKPTS = {
    1: "checkpoints/mamba_dual_seed_42/best_model.pt",
    2: "checkpoints/mamba_dual_lead2_seed_42/best_model.pt",
    3: "checkpoints/mamba_dual_lead3_seed_42/best_model.pt",
}
NPZ = "data/processed/preprocessed_data_seq_len_6.npz"
OUT_JSON = "experiments/diagnose_lead_flatness.json"
OUT_PNG  = "experiments/diagnose_lead_flatness.png"


def build_cfg(lead: int) -> CRISPConfig:
    cfg = CRISPConfig()
    cfg.lead = lead
    cfg.patch_spatial = False
    cfg.dual_stream = True
    cfg.spatial_mamba = False
    return cfg


@torch.no_grad()
def run_inference(lead: int, device: torch.device):
    cfg = build_cfg(lead)
    model = DroughtMamba(cfg).to(device)
    ck = torch.load(CKPTS[lead], map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state"], strict=False)
    model.eval()
    ds = DroughtDataset(NPZ, cfg, "test")
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False,
                        num_workers=4, pin_memory=True)
    probs, targets = [], []
    for batch in loader:
        x = batch[0].to(device, non_blocking=True)
        y = batch[1].numpy()                              # (B, H, W) class ids
        logits = model(x)["logits"]
        p = F.softmax(logits, dim=1)[:, 0].cpu().numpy()  # P(SEV): (B, H, W)
        probs.append(p)
        targets.append(y)
    P_sev   = np.concatenate(probs,   axis=0)
    Y_class = np.concatenate(targets, axis=0)
    valid_t = np.array([int(t) for t in ds.valid_t])
    print(f"lead={lead}: n={len(ds)}  P(SEV) mean={P_sev.mean():.4f}  best_HSS={ck.get('best_score', float('nan')):.4f}")
    return P_sev, Y_class, valid_t


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    P, Y, T = {}, {}, {}
    for lead in (1, 2, 3):
        P[lead], Y[lead], T[lead] = run_inference(lead, device)

    # Find common input-window start times across all 3 leads
    common = sorted(set(T[1]) & set(T[2]) & set(T[3]))
    print(f"\nCommon input windows across all 3 leads: {len(common)}")
    idx = {lead: np.array([np.where(T[lead] == t)[0][0] for t in common]) for lead in (1, 2, 3)}

    # Load land mask
    raw = np.load(NPZ, allow_pickle=False)
    mask = raw["mask_refined"].astype(bool)              # (H, W)

    # Stack predictions: shape (3 leads, N, H, W)
    P_stack = np.stack([P[lead][idx[lead]] for lead in (1, 2, 3)], axis=0)
    Y_stack = np.stack([Y[lead][idx[lead]] for lead in (1, 2, 3)], axis=0)
    Y_sev   = (Y_stack == 0).astype(np.float32)          # class 0 = SEV
    print(f"P_stack: {P_stack.shape}  Y_sev: {Y_sev.shape}")

    # Per (t, pixel) std across the 3 leads
    model_div = P_stack.std(axis=0)                       # (N, H, W)
    gt_div    = Y_sev.std(axis=0)                         # (N, H, W)

    # Per-pixel mean diversity across time (land only)
    model_div_per_pix = model_div.mean(axis=0)            # (H, W)
    gt_div_per_pix    = gt_div.mean(axis=0)               # (H, W)
    ratio_map = np.full_like(model_div_per_pix, np.nan)
    has_gt    = gt_div_per_pix > 1e-6
    ratio_map[has_gt] = model_div_per_pix[has_gt] / gt_div_per_pix[has_gt]
    ratio_map[~mask] = np.nan

    # Summary stats over land pixels with non-trivial GT diversity
    land_with_signal = mask & has_gt
    ratios_land = ratio_map[land_with_signal]
    print(f"\nLand pixels with GT diversity > 0: {land_with_signal.sum()} / {mask.sum()}")
    print(f"Ratio (model_div / gt_div) — over land pixels with signal:")
    print(f"  median={np.nanmedian(ratios_land):.3f}  mean={np.nanmean(ratios_land):.3f}")
    print(f"  p10={np.nanpercentile(ratios_land, 10):.3f}  p90={np.nanpercentile(ratios_land, 90):.3f}")
    print(f"  fraction < 0.5: {(ratios_land < 0.5).mean():.3f}")
    print(f"  fraction > 0.8: {(ratios_land > 0.8).mean():.3f}")

    # Global mean diversity (sanity: are the absolute numbers tiny or substantial?)
    print(f"\nMean model diversity over land/time: {model_div[:, mask].mean():.4f}")
    print(f"Mean GT diversity    over land/time: {gt_div[:, mask].mean():.4f}")

    # Scatter: model vs gt diversity (subsample to keep PNG small)
    md = model_div[:, mask].flatten()
    gd = gt_div[:, mask].flatten()
    keep = np.random.RandomState(0).choice(len(md), size=min(50000, len(md)), replace=False)
    md_s, gd_s = md[keep], gd[keep]

    # Per-time-sample under-differentiation (when does flatness happen?)
    per_sample_ratio = []
    for i in range(len(common)):
        md_i = model_div[i][mask]
        gd_i = gt_div[i][mask]
        has = gd_i > 1e-6
        if has.sum() > 0:
            per_sample_ratio.append((md_i[has] / gd_i[has]).mean())
        else:
            per_sample_ratio.append(np.nan)
    per_sample_ratio = np.array(per_sample_ratio)
    times_int = raw["times_int"]
    sample_months = np.array([times_int[t + 1] for t in common])  # target month for lead=1

    # Stratify pixels by mean GT-SEV frequency (how drought-prone they are)
    gt_sev_freq = Y_sev.mean(axis=(0, 1))                  # (H, W) frequency over (leads, time)
    drought_prone = (gt_sev_freq > 0.05) & mask            # pixels with >5% SEV in test
    quiet         = (gt_sev_freq < 0.01) & mask
    print(f"\nPixel stratification:")
    print(f"  Drought-prone (>5% SEV in test): {drought_prone.sum()}  "
          f"mean ratio={np.nanmean(ratio_map[drought_prone]):.3f}")
    print(f"  Quiet         (<1% SEV in test): {quiet.sum()}  "
          f"mean ratio={np.nanmean(ratio_map[quiet]):.3f}")

    # ── Figure ──────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(13, 11))

    # (a) Spatial map: ratio (under-differentiation per pixel)
    ax = axes[0, 0]
    im = ax.imshow(ratio_map, cmap="RdBu_r", vmin=0, vmax=1.5, origin="lower")
    ax.set_title("model_div / gt_div per pixel\n(<1 = under-differentiation, ~1 = good)")
    plt.colorbar(im, ax=ax, fraction=0.046)
    ax.set_xticks([]); ax.set_yticks([])

    # (b) Mean absolute model diversity map
    ax = axes[0, 1]
    model_div_map = model_div_per_pix.copy()
    model_div_map[~mask] = np.nan
    im = ax.imshow(model_div_map, cmap="viridis", vmin=0, vmax=0.10, origin="lower")
    ax.set_title(f"Mean model diversity (std of P(SEV) across leads)\n"
                 f"land mean = {model_div[:, mask].mean():.4f}")
    plt.colorbar(im, ax=ax, fraction=0.046)
    ax.set_xticks([]); ax.set_yticks([])

    # (c) Scatter model_div vs gt_div per (t, pixel)
    ax = axes[1, 0]
    ax.scatter(gd_s, md_s, s=1, alpha=0.1, c="steelblue")
    lim = max(gd_s.max(), md_s.max())
    ax.plot([0, lim], [0, lim], "k--", lw=1, label="y=x (ideal)")
    ax.set_xlabel("GT diversity (std of 1{SEV} across leads)")
    ax.set_ylabel("Model diversity (std of P(SEV) across leads)")
    ax.set_title("Per-(time, pixel) diversity comparison")
    ax.legend(); ax.grid(alpha=0.3)

    # (d) Per-sample ratio over time
    ax = axes[1, 1]
    ax.plot(sample_months, per_sample_ratio, "o-", ms=3)
    ax.axhline(1.0, color="k", ls="--", lw=1, label="1.0 (matches GT)")
    ax.set_xlabel("Target month of lead=1 prediction (YYYYMM)")
    ax.set_ylabel("Mean model_div / gt_div (per sample)")
    ax.set_title("Under-differentiation over time")
    ax.legend(); ax.grid(alpha=0.3)
    ax.tick_params(axis="x", rotation=45)

    plt.tight_layout()
    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    plt.savefig(OUT_PNG, dpi=140, bbox_inches="tight")
    print(f"\nSaved figure: {OUT_PNG}")

    # ── JSON summary ────────────────────────────────────────────────────────
    summary = {
        "n_common_windows": len(common),
        "land_pixels_total": int(mask.sum()),
        "land_pixels_with_gt_signal": int(land_with_signal.sum()),
        "mean_model_diversity": float(model_div[:, mask].mean()),
        "mean_gt_diversity":    float(gt_div[:, mask].mean()),
        "ratio_median": float(np.nanmedian(ratios_land)),
        "ratio_mean":   float(np.nanmean(ratios_land)),
        "ratio_p10":    float(np.nanpercentile(ratios_land, 10)),
        "ratio_p90":    float(np.nanpercentile(ratios_land, 90)),
        "frac_pixels_ratio_lt_0.5": float((ratios_land < 0.5).mean()),
        "frac_pixels_ratio_gt_0.8": float((ratios_land > 0.8).mean()),
        "drought_prone_mean_ratio": float(np.nanmean(ratio_map[drought_prone])),
        "quiet_mean_ratio":         float(np.nanmean(ratio_map[quiet])),
        "drought_prone_count": int(drought_prone.sum()),
        "quiet_count":         int(quiet.sum()),
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary: {OUT_JSON}")
    print("\n── Diagnostic complete ──")
    for k, v in summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Onset detection maps: v3_temporal (seed 42) on all 6 onset pairs.

For each pair, 4 panels:
  1. Ground truth class map (SEV / MOD / ND / ocean)
  2. P(SEV) probability map (continuous, Reds colormap)
  3. Detection at thr=0.20 (red = P(SEV)>0.20, grey = land but below thr, white = ocean)
  4. Precision/recall summary bar

Output: experiments/onset_detection_maps.png
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap, BoundaryNorm
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import CRISPConfig
from models.v2_drought_net import DroughtNetV2
from utils.dataset import DroughtDataset

ONSET_JSON = "onset_eval_pairs.json"
V3_CKPTS = {
    1: "checkpoints/v3_temporal_seed_42/best_model.pt",
    2: "checkpoints/v3_temporal_lead2_seed_42/best_model.pt",
    3: "checkpoints/v3_temporal_lead3_seed_42/best_model.pt",
}
THR = 0.20
OUT = Path("experiments/onset_detection_maps.png")


def build_cfg(lead):
    cfg = CRISPConfig()
    cfg.use_two_stream = True; cfg.use_patch_transformer = False; cfg.use_hilbert_spatial = False
    cfg.lead = lead
    return cfg


@torch.no_grad()
def infer(model, x, device):
    logits = model(x.unsqueeze(0).to(device))["logits"]
    return F.softmax(logits, dim=1)[0].cpu().numpy()   # (3, H, W)


def main():
    OUT.parent.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(ONSET_JSON) as f:
        pairs = json.load(f)

    cfg0 = build_cfg(1)
    raw  = np.load(cfg0.npz_path, allow_pickle=False)
    mask = raw["mask_refined"].astype(bool)
    y_all = raw["y"].astype(np.int8)
    lats = raw["lats"]; lons = raw["lons"]
    vr, vc = np.where(mask)
    H, W = mask.shape

    # Build per-lead datasets and models
    datasets = {}; t2i = {}; models = {}
    for L in [1, 2, 3]:
        cfg = build_cfg(L)
        ds = DroughtDataset(cfg.npz_path, cfg, "test")
        datasets[L] = ds
        t2i[L] = {int(t): i for i, t in enumerate(ds.valid_t)}
        m = DroughtNetV2(cfg).to(device)
        ck = torch.load(V3_CKPTS[L], map_location=device, weights_only=False)
        m.load_state_dict(ck["model_state"]); m.eval()
        models[L] = m
        print(f"Loaded L={L}  val_HSS={ck.get('best_score',0):.4f}")

    # Class colormap: ocean(white), SEV(red), MOD(orange), ND(green)
    gt_cmap  = ListedColormap(["#ffffff", "#d73027", "#fdae61", "#1a9850"])
    gt_norm  = BoundaryNorm([-1.5, -0.5, 0.5, 1.5, 2.5], gt_cmap.N)

    n = len(pairs)
    fig, axes = plt.subplots(n, 4, figsize=(18, 3.5 * n), squeeze=False)

    for row, p in enumerate(pairs):
        L = int(p["lead"]); t_idx = int(p["t_idx"]); tgt = int(p["target_idx"])
        t_mo = int(p["t_month"]); tgt_mo = int(p["target_month"])

        if t_idx not in t2i[L]:
            print(f"WARN: t_idx={t_idx} L={L} not in test split — skipping")
            continue

        x, _ = datasets[L][t2i[L][t_idx]]
        probs = infer(models[L], x, device)   # (3, H, W)
        p_sev = probs[0]                       # (H, W)

        # GT grid
        gt = np.full((H, W), -1, dtype=np.int8)
        gt[vr, vc] = y_all[tgt]

        # Metrics at thr=0.20
        valid  = mask & (gt >= 0)
        y_sev  = (gt == 0)[valid]
        p_vals = p_sev[valid]
        pred   = p_vals > THR
        tp = int(((pred) & (y_sev)).sum())
        fp = int(((pred) & (~y_sev)).sum())
        fn = int(((~pred) & (y_sev)).sum())
        recall = tp / max(tp + fn, 1)
        prec   = tp / max(tp + fp, 1)
        n_sev  = int(y_sev.sum())
        sev_pct = 100 * n_sev / valid.sum()

        ax0, ax1, ax2, ax3 = axes[row]

        # Panel 1: GT class
        im0 = ax0.imshow(gt, cmap=gt_cmap, norm=gt_norm, origin="lower")
        ax0.set_title(f"GT target {tgt_mo}\n(L={L} from {t_mo})\nSEV={sev_pct:.1f}% ({n_sev}px)",
                      fontsize=9)
        ax0.axis("off")

        # Panel 2: P(SEV) continuous
        p_disp = np.where(mask, p_sev, np.nan)
        im1 = ax1.imshow(p_disp, cmap="YlOrRd", vmin=0, vmax=0.5, origin="lower")
        fig.colorbar(im1, ax=ax1, fraction=0.04, pad=0.02)
        mean_on_sev = float(p_sev[valid][y_sev].mean()) if n_sev > 0 else 0
        ax1.set_title(f"P(SEV) probability\nmean on true-SEV = {mean_on_sev:.3f}", fontsize=9)
        ax1.axis("off")

        # Panel 3: thr=0.20 detection overlay on GT
        detect = np.full((H, W), np.nan)
        detect[mask & (gt >= 0)] = 0.3          # land but not flagged → light grey
        detect[mask & (p_sev > THR)] = 0.7      # flagged → orange
        detect[mask & (gt == 0)] = 1.0          # true SEV → dark red border (overlay)
        # Build RGB manually for clarity
        rgb = np.ones((H, W, 3))
        # ocean = white
        land_mask = mask & (gt >= 0)
        rgb[land_mask] = [0.85, 0.85, 0.85]    # grey: undetected land
        rgb[mask & (p_sev > THR)] = [1.0, 0.55, 0.0]   # orange: flagged
        # True SEV boundary (hatched): overlay with semi-transparent red
        sev_mask = mask & (gt == 0)
        rgb[sev_mask & (p_sev > THR)] = [0.85, 0.1, 0.1]  # red: correct detection
        rgb[sev_mask & (p_sev <= THR)] = [0.4, 0.0, 0.8]  # purple: missed SEV

        ax2.imshow(rgb, origin="lower")
        ax2.set_title(
            f"Detection @ thr={THR}\n"
            f"recall={recall:.2f}  prec={prec:.2f}\n"
            f"TP={tp}  FP={fp}  FN={fn}",
            fontsize=9,
        )
        patches = [
            mpatches.Patch(color=[0.85, 0.1, 0.1], label="Correct (TP)"),
            mpatches.Patch(color=[0.4, 0.0, 0.8],  label="Missed SEV (FN)"),
            mpatches.Patch(color=[1.0, 0.55, 0.0], label="False alarm (FP)"),
            mpatches.Patch(color=[0.85, 0.85, 0.85], label="Undetected ND/MOD"),
        ]
        ax2.legend(handles=patches, fontsize=6, loc="lower left")
        ax2.axis("off")

        # Panel 4: histogram of P(SEV) — SEV vs non-SEV pixels
        p_on_sev   = p_vals[y_sev]
        p_on_other = p_vals[~y_sev]
        ax3.hist(p_on_other, bins=30, range=(0, 0.6), alpha=0.5, color="steelblue",
                 density=True, label=f"non-SEV (n={len(p_on_other)})")
        ax3.hist(p_on_sev,   bins=30, range=(0, 0.6), alpha=0.7, color="firebrick",
                 density=True, label=f"true SEV (n={n_sev})")
        ax3.axvline(THR, color="black", linestyle="--", linewidth=1.5, label=f"thr={THR}")
        ax3.set_xlabel("P(SEV)"); ax3.set_ylabel("density")
        ax3.set_title("P(SEV) distribution", fontsize=9)
        ax3.legend(fontsize=7); ax3.grid(alpha=0.3)

    fig.suptitle(
        "v3_temporal onset detection (seed 42) — 6 onset pairs\n"
        "Red=correct, Purple=missed, Orange=false alarm",
        fontsize=12, y=1.01,
    )
    fig.tight_layout()
    fig.savefig(OUT, dpi=120, bbox_inches="tight")
    print(f"Saved: {OUT}")


if __name__ == "__main__":
    main()

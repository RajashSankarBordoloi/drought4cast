#!/usr/bin/env python3
"""
Onset-pair diagnostic: V5 (seed 42, job 47449) vs v3_temporal (seed 42).

For each of the 6 (t, lead) pairs in onset_eval_pairs.json:
  - Run V5 forward → extract P(SEV) map at the relevant lead
  - Run v3_temporal forward (per-lead checkpoint) → extract P(SEV) map
  - Compute onset-specific metrics on true-SEV pixels for the target month
  - Plot 6-row × 3-col PNG: GT class | v3_temporal P(SEV) | V5 P(SEV)

Outputs:
  experiments/onset_v5_vs_v3temporal.json
  experiments/onset_v5_vs_v3temporal.png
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
from matplotlib.colors import ListedColormap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import CRISPConfig
from models.drought_mamba import DroughtMamba
try:
    from models.v5_lead_conditioned import build_v5
    _V5_AVAILABLE = True
except ImportError:
    _V5_AVAILABLE = False
from data.dataset import DroughtDataset, MultiTaskDroughtDataset


ONSET_JSON = "onset_eval_pairs.json"
V5_CKPT    = "checkpoints/v5_lead_conditioned_seed_42/best_model.pt"
V3_CKPTS   = {
    1: "checkpoints/v3_temporal_seed_42/best_model.pt",
    2: "checkpoints/v3_temporal_lead2_seed_42/best_model.pt",
    3: "checkpoints/v3_temporal_lead3_seed_42/best_model.pt",
}

OUT_DIR  = Path("experiments")
OUT_JSON = OUT_DIR / "onset_v5_vs_v3temporal.json"
OUT_PNG  = OUT_DIR / "onset_v5_vs_v3temporal.png"


def build_v3_cfg() -> CRISPConfig:
    cfg = CRISPConfig()
    cfg.dual_stream = True
    cfg.patch_spatial = False
    cfg.spatial_mamba = False
    return cfg


def resolve_npz(cfg: CRISPConfig) -> str:
    path = cfg.npz_path
    if not os.path.isabs(path):
        base = os.path.dirname(os.path.abspath(__file__))
        path = os.path.normpath(os.path.join(base, path))
    return path


@torch.no_grad()
def v5_predict_psev(model, x, x_tc12, lead, device):
    x       = x.unsqueeze(0).to(device)
    x_tc12  = x_tc12.unsqueeze(0).to(device)
    out     = model(x, x_tc12)
    logits  = out[f"logits_{lead}"]            # (1, 3, H, W)
    probs   = F.softmax(logits, dim=1)[0]      # (3, H, W)
    return probs.cpu().numpy()                  # (3, H, W)


@torch.no_grad()
def v3_predict_psev(model, x, device):
    x      = x.unsqueeze(0).to(device)
    logits = model(x)["logits"]                # (1, 3, H, W)
    probs  = F.softmax(logits, dim=1)[0]
    return probs.cpu().numpy()


def onset_metrics(p_sev_map, true_class_map, mask):
    """SEV-specific metrics over land pixels only.

    Returns: dict with recall_sev (P(SEV) > 0.33 on true-SEV), mean_psev_on_sev,
             f1_sev, n_true_sev.
    """
    valid = mask & (true_class_map >= 0)
    y_true = (true_class_map == 0).astype(np.int32)[valid]   # SEV class is 0
    p_sev  = p_sev_map[valid]
    pred_sev = (p_sev > 0.33).astype(np.int32)               # 1/3 threshold

    tp = int(((pred_sev == 1) & (y_true == 1)).sum())
    fp = int(((pred_sev == 1) & (y_true == 0)).sum())
    fn = int(((pred_sev == 0) & (y_true == 1)).sum())
    n_true_sev = int(y_true.sum())

    recall_sev = tp / max(tp + fn, 1)
    precision  = tp / max(tp + fp, 1)
    f1_sev     = 2 * precision * recall_sev / max(precision + recall_sev, 1e-9)
    mean_psev_on_sev = float(p_sev[y_true == 1].mean()) if n_true_sev > 0 else 0.0

    return {
        "n_true_sev":         n_true_sev,
        "recall_sev_at_0.33": float(recall_sev),
        "precision_sev":      float(precision),
        "f1_sev":             float(f1_sev),
        "mean_psev_on_sev":   mean_psev_on_sev,
    }


def main():
    OUT_DIR.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(ONSET_JSON) as f:
        pairs = json.load(f)
    print(f"Loaded {len(pairs)} onset pairs")

    # ── Build V3 single-task dataset per lead and a MultiTask dataset for V5 ───
    v3_cfg = build_v3_cfg()
    npz    = resolve_npz(v3_cfg)

    raw    = np.load(npz, allow_pickle=False)
    mask   = raw["mask_refined"].astype(bool)
    y_all  = raw["y"].astype(np.int8)
    times  = raw["times_int"]
    vr, vc = np.where(mask)
    H, W   = mask.shape

    # V5 dataset (single instance, returns x + x_tc12 for any t)
    v5_cfg = build_v3_cfg()
    v5_ds  = MultiTaskDroughtDataset(npz, v5_cfg, "test")
    v5_t_to_idx = {int(t): i for i, t in enumerate(v5_ds.valid_t)}

    # V3 datasets per lead
    v3_datasets = {}
    v3_t_to_idx = {}
    for L in (1, 2, 3):
        cfg_L = build_v3_cfg()
        cfg_L.lead = L
        ds = DroughtDataset(npz, cfg_L, "test")
        v3_datasets[L] = ds
        v3_t_to_idx[L] = {int(t): i for i, t in enumerate(ds.valid_t)}

    # ── Load V5 (composite-best checkpoint) ───────────────────────────────────
    if not _V5_AVAILABLE:
        raise RuntimeError(
            "models/v5_lead_conditioned.py not found — V5 is a failed experiment "
            "archived outside this repo. Cannot run onset diagnostic."
        )
    v5_model = build_v5(v5_cfg, use_climate_stream=True, tc_gate_init=-3.0).to(device)
    ckpt5    = torch.load(V5_CKPT, map_location=device, weights_only=False)
    v5_model.load_state_dict(ckpt5["model_state"])
    v5_model.eval()
    print(f"V5    loaded: epoch={ckpt5.get('epoch','?')}  "
          f"val_HSS={ckpt5.get('best_score', float('nan')):.4f}")

    # ── Load v3_temporal per-lead models ──────────────────────────────────────
    v3_models = {}
    for L, path in V3_CKPTS.items():
        cfg_L = build_v3_cfg()
        cfg_L.lead = L
        m = DroughtMamba(cfg_L).to(device)
        ck = torch.load(path, map_location=device, weights_only=False)
        m.load_state_dict(ck["model_state"])
        m.eval()
        v3_models[L] = m
        print(f"v3 L{L} loaded: epoch={ck.get('epoch','?')}  "
              f"val_HSS={ck.get('best_score', float('nan')):.4f}")

    # ── Iterate onset pairs ───────────────────────────────────────────────────
    results = []
    panels  = []   # list of (title, gt_map, v3_psev, v5_psev)
    for p in pairs:
        t_idx  = int(p["t_idx"])
        lead   = int(p["lead"])
        tgt    = int(p["target_idx"])
        tgt_mo = int(p["target_month"])
        t_mo   = int(p["t_month"])

        # V5 sample
        if t_idx not in v5_t_to_idx:
            print(f"WARN: t_idx={t_idx} not in V5 valid_t — skipping")
            continue
        i5 = v5_t_to_idx[t_idx]
        x, x_tc12, _, _, _ = v5_ds[i5]
        v5_probs = v5_predict_psev(v5_model, x, x_tc12, lead, device)
        v5_psev  = v5_probs[0]                              # (H, W) — SEV class is 0

        # V3 sample at the matching lead
        if t_idx not in v3_t_to_idx[lead]:
            print(f"WARN: t_idx={t_idx} not in V3 lead={lead} valid_t — skipping")
            continue
        i3 = v3_t_to_idx[lead][t_idx]
        x_v3, _ = v3_datasets[lead][i3]
        v3_probs = v3_predict_psev(v3_models[lead], x_v3, device)
        v3_psev  = v3_probs[0]

        # GT class map for the target month
        gt = np.full((H, W), -1, dtype=np.int8)
        gt[vr, vc] = y_all[tgt]

        m_v5 = onset_metrics(v5_psev, gt, mask)
        m_v3 = onset_metrics(v3_psev, gt, mask)

        rec = {
            "t_month":      t_mo,
            "target_month": tgt_mo,
            "lead":         lead,
            "target_sev_pct": float(p["target_sev"]),
            "v3_temporal":  m_v3,
            "v5":           m_v5,
            "delta_recall_sev": m_v5["recall_sev_at_0.33"] - m_v3["recall_sev_at_0.33"],
            "delta_mean_psev":  m_v5["mean_psev_on_sev"]   - m_v3["mean_psev_on_sev"],
        }
        results.append(rec)
        panels.append({
            "title":  f"{t_mo} → {tgt_mo} (lead {lead}, SEV={p['target_sev']:.1f}%)",
            "gt":     gt,
            "v3":     v3_psev,
            "v5":     v5_psev,
            "metrics": rec,
        })
        print(f"  {t_mo}->{tgt_mo} L{lead}  v3 mean_P(SEV)={m_v3['mean_psev_on_sev']:.3f}  "
              f"v5 mean_P(SEV)={m_v5['mean_psev_on_sev']:.3f}  "
              f"Δrecall@0.33={rec['delta_recall_sev']:+.3f}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    n = len(panels)
    fig, axes = plt.subplots(n, 3, figsize=(14, 3.2 * n), squeeze=False)
    sev_cmap = ListedColormap(["#cccccc", "#d73027", "#fdae61", "#1a9850"])  # ocean, SEV, MOD, ND

    for r, P in enumerate(panels):
        gt_disp = (P["gt"] + 1).astype(int)        # ocean=-1 → 0, SEV=0→1, MOD=1→2, ND=2→3
        axes[r, 0].imshow(gt_disp, cmap=sev_cmap, vmin=0, vmax=3, origin="lower")
        axes[r, 0].set_title(f"GT: {P['title']}", fontsize=9)
        axes[r, 0].axis("off")

        for c, key, label in [(1, "v3", "v3_temporal P(SEV)"), (2, "v5", "V5 P(SEV)")]:
            arr = np.where(mask, P[key], np.nan)
            im  = axes[r, c].imshow(arr, cmap="Reds", vmin=0.0, vmax=0.5, origin="lower")
            m   = P["metrics"]["v3_temporal" if key == "v3" else "v5"]
            axes[r, c].set_title(
                f"{label}\nmean_P(SEV|true SEV)={m['mean_psev_on_sev']:.3f}  "
                f"recall@0.33={m['recall_sev_at_0.33']:.3f}",
                fontsize=8,
            )
            axes[r, c].axis("off")
            fig.colorbar(im, ax=axes[r, c], fraction=0.04, pad=0.02)

    fig.suptitle("Onset diagnostic: v3_temporal (seed 42) vs V5 (seed 42, gate=0.05)",
                 fontsize=12, y=1.0)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=110, bbox_inches="tight")
    print(f"\nSaved figure: {OUT_PNG}")

    # ── Summary metrics across the 6 pairs ────────────────────────────────────
    def agg(key, model):
        vals = [r[model][key] for r in results]
        return float(np.mean(vals)), float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)

    summary = {
        "n_pairs":  len(results),
        "v3_temporal": {
            "mean_psev_on_sev":   agg("mean_psev_on_sev",   "v3_temporal"),
            "recall_sev_at_0.33": agg("recall_sev_at_0.33", "v3_temporal"),
            "f1_sev":             agg("f1_sev",             "v3_temporal"),
        },
        "v5": {
            "mean_psev_on_sev":   agg("mean_psev_on_sev",   "v5"),
            "recall_sev_at_0.33": agg("recall_sev_at_0.33", "v5"),
            "f1_sev":             agg("f1_sev",             "v5"),
        },
        "per_pair": results,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved JSON:   {OUT_JSON}")

    print("\n=== Onset summary (mean ± std across 6 pairs) ===")
    print(f"  v3_temporal  mean_P(SEV|true SEV) = {summary['v3_temporal']['mean_psev_on_sev'][0]:.3f} "
          f"± {summary['v3_temporal']['mean_psev_on_sev'][1]:.3f}")
    print(f"  V5           mean_P(SEV|true SEV) = {summary['v5']['mean_psev_on_sev'][0]:.3f} "
          f"± {summary['v5']['mean_psev_on_sev'][1]:.3f}")
    print(f"  v3_temporal  recall_SEV@0.33      = {summary['v3_temporal']['recall_sev_at_0.33'][0]:.3f}")
    print(f"  V5           recall_SEV@0.33      = {summary['v5']['recall_sev_at_0.33'][0]:.3f}")
    print(f"  v3_temporal  f1_sev              = {summary['v3_temporal']['f1_sev'][0]:.3f}")
    print(f"  V5           f1_sev              = {summary['v5']['f1_sev'][0]:.3f}")


if __name__ == "__main__":
    main()

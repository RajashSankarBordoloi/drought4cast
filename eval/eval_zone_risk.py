#!/usr/bin/env python3
"""
Zone-level elevated-risk evaluation for mamba_dual (5 seeds × 3 leads).

Instead of pixel-level P(SEV), aggregates mean P(SEV) per agroclimatic zone.
Question: does zone-level pooling raise AUC above the pixel-level baseline?

5 zones (non-overlapping lat/lon partition of India land pixels):
  NW   : lat > 27°N                              (~26% of land)
  NE   : lat > 22°N, lon > 88°E                 (~5%)
  IGP  : lat 22–27°N, lon 76–88°E               (~20%)
  Central: lat 18–27°N, lon ≤ 76°E              (~14%)
  South: lat ≤ 22°N (excl. NE)                  (~35%)

For each (seed, lead, zone):
  - onset_psev  : mean P(SEV) over zone in onset target months
  - control_psev: mean P(SEV) over zone in non-onset control months
  AUC computed over {onset zone-months} vs {control zone-months}.

Outputs:
  experiments/eval_zone_risk.json
  experiments/eval_zone_risk.png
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
THR    = 0.20

ONSET_JSON     = "onset_eval_pairs.json"
NON_ONSET_JSON = "non_onset_eval_pairs.json"

OUT_DIR  = Path("experiments")
OUT_JSON = OUT_DIR / "eval_zone_risk.json"
OUT_PNG  = OUT_DIR / "eval_zone_risk.png"

ZONE_NAMES = ["NW", "NE", "IGP", "Central", "South"]


def assign_zones(lats_pix: np.ndarray, lons_pix: np.ndarray) -> np.ndarray:
    """Return zone index (0–4) for each of the N_pix land pixels. -1 = unassigned."""
    n = len(lats_pix)
    z = np.full(n, -1, dtype=np.int8)

    # Priority order matters — assign most specific first
    ne      = (lats_pix > 22) & (lons_pix > 88)           # NE India
    nw      = (lats_pix > 27) & ~ne                        # North-West
    igp     = (lats_pix > 22) & (lats_pix <= 27) & (lons_pix > 76) & (lons_pix <= 88) & ~ne
    central = (lats_pix > 18) & (lats_pix <= 27) & (lons_pix <= 76)
    south   = (lats_pix <= 22) & ~ne

    z[nw]      = 0
    z[ne]      = 1
    z[igp]     = 2
    z[central] = 3
    z[south]   = 4
    return z


def ckpt_path(lead: int, seed: int) -> str:
    if lead == 1:
        return f"checkpoints/mamba_dual_seed_{seed}/best_model.pt"
    return f"checkpoints/mamba_dual_lead{lead}_seed_{seed}/best_model.pt"


def build_cfg(lead: int) -> CRISPConfig:
    cfg = CRISPConfig()
    cfg.dual_stream = True; cfg.patch_spatial = False; cfg.spatial_mamba = False
    cfg.lead = lead
    return cfg


@torch.no_grad()
def infer_single(model, x, device, T: float = 1.0):
    from data.calibration import apply_temperature
    logits = model(x.unsqueeze(0).to(device))["logits"]
    if T != 1.0:
        logits = apply_temperature(logits, T)
    return F.softmax(logits, dim=1)[0, 0].cpu().numpy()   # P(SEV), (H, W)


def zone_mean_psev(p_sev_map: np.ndarray, mask: np.ndarray,
                   zone_grid: np.ndarray, zone_id: int) -> float:
    """Mean P(SEV) over pixels in zone_id that are valid land."""
    valid = mask & (zone_grid == zone_id)
    if valid.sum() == 0:
        return float("nan")
    return float(p_sev_map[valid].mean())


def zone_sev_frac(y_map: np.ndarray, mask: np.ndarray,
                  zone_grid: np.ndarray, zone_id: int) -> float:
    """Fraction of zone pixels that are true SEV (class 0)."""
    valid = mask & (zone_grid == zone_id) & (y_map >= 0)
    if valid.sum() == 0:
        return 0.0
    return float((y_map[valid] == 0).mean())


def compute_auc(pos, neg):
    y_score = np.concatenate([pos, neg])
    y_true  = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    order   = np.argsort(-y_score)
    ys      = y_true[order]
    tpr     = np.cumsum(ys)     / max(ys.sum(), 1)
    fpr     = np.cumsum(1 - ys) / max((len(ys) - ys.sum()), 1)
    return float(np.trapz(tpr, fpr))


def main():
    OUT_DIR.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    with open(ONSET_JSON)     as f: onset_pairs     = json.load(f)
    with open(NON_ONSET_JSON) as f: non_onset_pairs = json.load(f)

    cfg0 = build_cfg(1)
    npz  = cfg0.npz_path
    raw  = np.load(npz, allow_pickle=False)
    mask = raw["mask_refined"].astype(bool)
    y_all = raw["y"].astype(np.int8)
    lats  = raw["lats"]; lons = raw["lons"]
    vr, vc = np.where(mask)
    H, W   = mask.shape

    # Build per-pixel zone assignment on the full grid
    pix_lats = lats[vr]; pix_lons = lons[vc]
    zone_pix = assign_zones(pix_lats, pix_lons)           # (N_pix,) 0-4 or -1
    zone_grid = np.full((H, W), -1, dtype=np.int8)
    zone_grid[vr, vc] = zone_pix

    # Zone sizes
    for zi, zn in enumerate(ZONE_NAMES):
        n = int((zone_pix == zi).sum())
        print(f"  Zone {zn}: {n} pixels ({100*n/len(zone_pix):.1f}%)")
    unassigned = int((zone_pix == -1).sum())
    if unassigned:
        print(f"  Unassigned: {unassigned} pixels")

    # Per-lead test datasets
    test_datasets = {L: DroughtDataset(npz, build_cfg(L), "test") for L in LEADS}
    test_t2i      = {L: {int(t): i for i, t in enumerate(test_datasets[L].valid_t)}
                     for L in LEADS}

    # ── Main loop ─────────────────────────────────────────────────────────────
    all_results = {}   # lead → list of per-seed per-zone dicts

    for lead in LEADS:
        print(f"\n{'='*60}\nLead = {lead}\n{'='*60}")
        all_results[lead] = []

        for seed in SEEDS:
            cfg  = build_cfg(lead)
            model = DroughtMamba(cfg).to(device)
            ck    = torch.load(ckpt_path(lead, seed), map_location=device, weights_only=False)
            model.load_state_dict(ck["model_state"], strict=False)
            model.eval()
            T = float(ck.get("temperature", 1.0))

            # ── Onset pairs → zone-level P(SEV) ──────────────────────────────
            # For each zone: collect (mean_psev, sev_frac_in_zone) per onset pair
            onset_zone_psev = {zi: [] for zi in range(5)}   # zone → list of mean P(SEV)
            onset_zone_sev  = {zi: [] for zi in range(5)}   # zone → is_onset for this pair?

            for p in onset_pairs:
                if int(p["lead"]) != lead: continue
                t_idx = int(p["t_idx"]); tgt = int(p["target_idx"])
                if t_idx not in test_t2i[lead]: continue
                x, _ = test_datasets[lead][test_t2i[lead][t_idx]]
                p_sev = infer_single(model, x, device, T=T)
                gt = np.full((H, W), -1, dtype=np.int8)
                gt[vr, vc] = y_all[tgt]
                for zi in range(5):
                    mp = zone_mean_psev(p_sev, mask, zone_grid, zi)
                    sf = zone_sev_frac(gt, mask, zone_grid, zi)
                    if not np.isnan(mp):
                        onset_zone_psev[zi].append(mp)
                        onset_zone_sev[zi].append(sf)

            # ── Non-onset controls → zone-level P(SEV) ───────────────────────
            ctrl_zone_psev = {zi: [] for zi in range(5)}

            for p in non_onset_pairs:
                if int(p["lead"]) != lead: continue
                t_idx = int(p["t_idx"]); tgt = int(p["target_idx"])
                if t_idx not in test_t2i[lead]: continue
                x, _ = test_datasets[lead][test_t2i[lead][t_idx]]
                p_sev = infer_single(model, x, device, T=T)
                gt = np.full((H, W), -1, dtype=np.int8)
                gt[vr, vc] = y_all[tgt]
                for zi in range(5):
                    mp = zone_mean_psev(p_sev, mask, zone_grid, zi)
                    if not np.isnan(mp):
                        ctrl_zone_psev[zi].append(mp)

            # ── AUC per zone ──────────────────────────────────────────────────
            zone_aucs = {}
            zone_lifts = {}
            for zi in range(5):
                pos = np.array(onset_zone_psev[zi])
                neg = np.array(ctrl_zone_psev[zi])
                if len(pos) == 0 or len(neg) == 0:
                    zone_aucs[zi] = float("nan")
                    zone_lifts[zi] = float("nan")
                    continue
                auc = compute_auc(pos, neg)
                zone_aucs[zi]  = auc
                zone_lifts[zi] = pos.mean() / max(neg.mean(), 1e-6)
                print(f"  seed={seed} L={lead} {ZONE_NAMES[zi]:8s}: "
                      f"onset_mean={pos.mean():.3f}  ctrl_mean={neg.mean():.3f}  "
                      f"AUC={auc:.3f}  lift={zone_lifts[zi]:.2f}×")

            # ── Pooled across zones ───────────────────────────────────────────
            all_onset = np.concatenate([onset_zone_psev[zi] for zi in range(5)])
            all_ctrl  = np.concatenate([ctrl_zone_psev[zi]  for zi in range(5)])
            auc_pooled = compute_auc(all_onset, all_ctrl) if len(all_onset) and len(all_ctrl) else float("nan")
            print(f"  seed={seed} L={lead} POOLED: AUC={auc_pooled:.3f}  "
                  f"onset_mean={all_onset.mean():.3f}  ctrl_mean={all_ctrl.mean():.3f}")

            all_results[lead].append({
                "seed": seed,
                "auc_pooled": auc_pooled,
                "zone_aucs":  {ZONE_NAMES[zi]: zone_aucs[zi]  for zi in range(5)},
                "zone_lifts": {ZONE_NAMES[zi]: zone_lifts[zi] for zi in range(5)},
                "onset_means": {ZONE_NAMES[zi]: float(np.mean(onset_zone_psev[zi]))
                                if onset_zone_psev[zi] else float("nan") for zi in range(5)},
                "ctrl_means":  {ZONE_NAMES[zi]: float(np.mean(ctrl_zone_psev[zi]))
                                if ctrl_zone_psev[zi] else float("nan") for zi in range(5)},
            })

    # ── Summary ───────────────────────────────────────────────────────────────
    def agg(vals):
        v = np.array([x for x in vals if not np.isnan(x)])
        return float(v.mean()), float(v.std(ddof=1) if len(v) > 1 else 0.0)

    summary = {}
    print("\n\n" + "=" * 70)
    print("SUMMARY — zone-level AUC (mean ± std, 5 seeds)")
    print("=" * 70)
    for lead in LEADS:
        rows = all_results[lead]
        pooled_m, pooled_s = agg([r["auc_pooled"] for r in rows])
        print(f"\nLead {lead}  Pooled AUC = {pooled_m:.3f} ± {pooled_s:.3f}")
        print(f"  {'Zone':8s}  {'AUC':>12}  {'onset_mean':>11}  {'ctrl_mean':>10}  {'lift':>8}")
        zone_summary = {}
        for zi, zn in enumerate(ZONE_NAMES):
            auc_m, auc_s = agg([r["zone_aucs"][zn]   for r in rows])
            om_m,  _     = agg([r["onset_means"][zn] for r in rows])
            cm_m,  _     = agg([r["ctrl_means"][zn]  for r in rows])
            lift         = om_m / max(cm_m, 1e-6)
            print(f"  {zn:8s}  {auc_m:6.3f}±{auc_s:.3f}  "
                  f"{om_m:>10.3f}  {cm_m:>10.3f}  {lift:>7.2f}×")
            zone_summary[zn] = {"auc": (auc_m, auc_s), "onset_mean": om_m,
                                "ctrl_mean": cm_m, "lift": lift}
        summary[str(lead)] = {"pooled_auc": (pooled_m, pooled_s),
                               "zones": zone_summary, "per_seed": rows}

    # Pixel-level AUC comparison
    try:
        with open(OUT_DIR / "eval_elevated_risk.json") as f:
            pix = json.load(f)
        print("\nPixel-level AUC (from eval_elevated_risk.json) for comparison:")
        for lead in LEADS:
            pa, ps = pix[str(lead)]["auc"]
            print(f"  Lead {lead}: pixel AUC = {pa:.3f} ± {ps:.3f}")
    except Exception:
        pass
    print("=" * 70)

    with open(OUT_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved JSON: {OUT_JSON}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=False)
    zone_colors = ["C0", "C1", "C2", "C3", "C4"]

    for ax, lead in zip(axes, LEADS):
        rows = all_results[lead]
        # Per-zone AUC bars
        zone_auc_means = []
        zone_auc_stds  = []
        for zi, zn in enumerate(ZONE_NAMES):
            m, s = agg([r["zone_aucs"][zn] for r in rows])
            zone_auc_means.append(m); zone_auc_stds.append(s)

        x_pos = np.arange(len(ZONE_NAMES))
        bars = ax.bar(x_pos, zone_auc_means, yerr=zone_auc_stds,
                      color=zone_colors, capsize=5, alpha=0.8, edgecolor="black")

        # Pixel-level AUC reference line
        try:
            pa, ps = pix[str(lead)]["auc"]
            ax.axhline(pa, color="grey", linestyle="--", linewidth=1.5,
                       label=f"pixel AUC={pa:.3f}")
            ax.fill_between([-0.5, 4.5], pa - ps, pa + ps, alpha=0.12, color="grey")
        except Exception:
            pass

        ax.set_xticks(x_pos); ax.set_xticklabels(ZONE_NAMES, fontsize=9)
        ax.set_ylim(0.4, 1.0)
        ax.set_ylabel("AUC"); ax.set_title(f"Lead {lead}", fontsize=11)
        ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Zone-level elevated-risk AUC vs pixel-level (5-seed mean ± std)", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=110, bbox_inches="tight")
    print(f"Saved PNG:  {OUT_PNG}")


if __name__ == "__main__":
    main()

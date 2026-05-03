"""
visualize_droughtmamba.py
Comprehensive visualization and analysis for DroughtMamba results.

Generates 12 publication-quality figures from a trained DroughtMamba run:
  1.  India spatial P(SEV) probability map — 2018 drought case study
  2.  Ground truth vs prediction comparison — 2018 case study
  3.  MC-Dropout predictive uncertainty map (total entropy)
  4.  Epistemic vs aleatoric uncertainty — two-panel decomposition
  5.  Reliability diagram — calibration before/after temperature scaling
  6.  Confusion matrix — normalized with percentage labels
  7.  SEV precision-recall curve
  8.  Lead-time skill degradation — HSS + CRPSS vs lead (requires lead=1,3,6 runs)
  9.  Per-calendar-month HSS heatmap — seasonal skill variation
  10. Class probability distribution — P(SEV), P(MOD), P(ND) violins
  11. Conformal prediction set sizes — coverage guarantee illustration
  12. Tier comparison bar chart — DroughtMamba vs all baselines

Usage
-----
    python scripts/visualize_droughtmamba.py \
        --run_dir experiments/drought_mamba_lead1_TIMESTAMP \
        --split test \
        --mc_samples 50 \
        --out_dir experiments/drought_mamba_lead1_TIMESTAMP/figures

    # With multi-lead comparison (also provide lead=3 and lead=6 run dirs):
    python scripts/visualize_droughtmamba.py \
        --run_dir experiments/drought_mamba_lead1_TIMESTAMP \
        --lead3_dir experiments/drought_mamba_lead3_TIMESTAMP \
        --lead6_dir experiments/drought_mamba_lead6_TIMESTAMP \
        --split test --mc_samples 50
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")   # non-interactive backend for server
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import yaml

_SCRIPT_DIR   = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.models           import build_model
from src.data.dataset     import build_dataloaders

# ── STYLE CONSTANTS ───────────────────────────────────────────────────────────

CLASS_NAMES   = ["SEV", "MOD", "ND"]
CLASS_COLORS  = ["#d62728", "#ff7f0e", "#2ca02c"]   # red, orange, green
SEV_CMAP      = "YlOrRd"        # yellow→orange→red for P(SEV)
UNC_CMAP      = "Blues"         # uncertainty maps
SKILL_COLORS  = {"DroughtMamba": "#1f77b4", "PixelLSTM": "#9467bd",
                 "PixelGRU": "#8c564b",     "ConvLSTM": "#e377c2"}

plt.rcParams.update({
    "font.size":        11,
    "axes.titlesize":   13,
    "axes.labelsize":   11,
    "figure.dpi":       150,
    "savefig.dpi":      200,
    "savefig.bbox":     "tight",
    "axes.spines.top":  False,
    "axes.spines.right": False,
})


# ── DATA LOADING ──────────────────────────────────────────────────────────────

def load_npz(run_dir: Path) -> dict:
    """Load preprocessed npz and config snapshot from run directory."""
    with open(run_dir / "config_snapshot.yaml") as f:
        cfg = yaml.safe_load(f)

    data_dir = Path(os.environ.get("DROUGHT4CAST_DATA", _PROJECT_ROOT / "data"))
    npz_path = data_dir / "processed" / cfg["data"]["npz_file"]
    data     = np.load(npz_path)
    return dict(data), cfg, str(npz_path)


def load_model_and_evaluate(
    run_dir:    Path,
    npz_path:   str,
    cfg:        dict,
    split:      str = "test",
    device:     str = "cuda",
    mc_samples: int = 50,
) -> dict:
    """
    Load model from checkpoint, run inference on split, apply temperature scaling,
    and compute MC-Dropout uncertainty.

    Returns dict with keys: logits, probs, preds, targets, months, mc_results,
                             temperature, metrics_raw
    """
    # Build model
    model = build_model(cfg, npz_path=npz_path)
    ckpt  = torch.load(run_dir / "best_model.pt", map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device).eval()

    # Temperature
    T_scale = 1.0
    temp_path = run_dir / "temperature.json"
    if temp_path.exists():
        with open(temp_path) as f:
            T_scale = json.load(f).get("temperature", 1.0)

    # DataLoader for the requested split
    dcfg = cfg["data"]
    _, val_loader, test_loader, _ = build_dataloaders(
        npz_path,
        seq_len     = dcfg["seq_len"],
        lead        = dcfg["lead"],
        batch_size  = dcfg.get("batch_size", 8),
        num_workers = 0,
        pin_memory  = False,
    )
    loader = test_loader if split == "test" else val_loader

    all_logits  = []
    all_targets = []
    all_months  = []

    with torch.no_grad():
        for x_spat, x_tele, y in loader:
            x_spat = x_spat.to(device)
            x_tele = x_tele.to(device)

            logits = model(x_spat, x_tele)             # (B, N, 3)
            all_logits.append(logits.cpu())
            all_targets.append(y.cpu())

            # Extract forecast month for seasonal analysis
            sin_m = x_tele[:, 0, 6].cpu()
            cos_m = x_tele[:, 0, 7].cpu()
            angle = torch.atan2(sin_m, cos_m) % (2 * math.pi)
            month = ((torch.round(angle * 12.0 / (2 * math.pi)).long() - 1) % 12)
            all_months.append(month)

    all_logits  = torch.cat(all_logits,  dim=0)   # (M, N, 3)
    all_targets = torch.cat(all_targets, dim=0)   # (M, N)
    all_months  = torch.cat(all_months,  dim=0)   # (M,)

    # Apply temperature scaling
    scaled_logits = all_logits / T_scale
    probs = F.softmax(scaled_logits, dim=-1)       # (M, N, 3)
    preds = probs.argmax(dim=-1)                   # (M, N)

    # MC-Dropout uncertainty (run over full test set in chunks to avoid OOM)
    print(f"  Running MC-Dropout ({mc_samples} samples)...")
    mc_results = _mc_dropout_full_dataset(model, loader, device, mc_samples, T_scale)

    return {
        "logits":      all_logits,
        "scaled_logits": scaled_logits,
        "probs":       probs,
        "preds":       preds,
        "targets":     all_targets,
        "months":      all_months,
        "temperature": T_scale,
        "mc":          mc_results,
        "model":       model,
        "n_samples":   all_logits.shape[0],
        "N_pix":       all_logits.shape[1],
    }


def _mc_dropout_full_dataset(model, loader, device, n_samples, T_scale):
    """Run MC-Dropout over the entire dataset loader."""
    model.train()   # keep dropout active

    all_mc_probs   = []
    all_mc_targets = []

    with torch.no_grad():
        for x_spat, x_tele, y in loader:
            x_spat = x_spat.to(device)
            x_tele = x_tele.to(device)
            B      = x_spat.shape[0]

            batch_probs = []
            for _ in range(n_samples):
                logits = model(x_spat, x_tele) / T_scale
                probs  = F.softmax(logits, dim=-1).cpu()
                batch_probs.append(probs)

            batch_probs = torch.stack(batch_probs, dim=0)   # (S, B, N, 3)
            all_mc_probs.append(batch_probs)
            all_mc_targets.append(y)

    model.eval()

    # Concatenate along batch dim
    all_mc_probs   = torch.cat(all_mc_probs,   dim=1)   # (S, M, N, 3)
    all_mc_targets = torch.cat(all_mc_targets, dim=0)   # (M, N)

    mean_probs  = all_mc_probs.mean(dim=0)               # (M, N, 3)
    std_probs   = all_mc_probs.std(dim=0)                # (M, N, 3)

    # Entropy decomposition
    pred_ent  = -(mean_probs * (mean_probs.clamp(1e-8)).log()).sum(dim=-1)
    per_ent   = -(all_mc_probs * (all_mc_probs.clamp(1e-8)).log()).sum(dim=-1)
    aleat_ent = per_ent.mean(dim=0)
    epist_ent = (pred_ent - aleat_ent).clamp(min=0.0)

    return {
        "mean_probs":     mean_probs,
        "std_probs":      std_probs,
        "predictive_ent": pred_ent,
        "aleatoric_ent":  aleat_ent,
        "epistemic_ent":  epist_ent,
        "targets":        all_mc_targets,
    }


# ── GEOMETRY HELPERS ──────────────────────────────────────────────────────────

def get_geometry(npz_data: dict):
    """Extract pixel lat/lon for spatial plotting."""
    mask     = npz_data["mask_refined"].astype(bool)    # (H, W)
    H, W     = mask.shape
    flat_idx = np.where(mask.flatten())[0]
    rows     = flat_idx // W
    cols     = flat_idx % W
    lats     = npz_data["lats"]                          # (H,)
    lons     = npz_data["lons"]                          # (W,)
    pixel_lats = lats[rows]
    pixel_lons = lons[cols]
    return pixel_lats, pixel_lons, rows, cols, H, W, lats, lons


def make_grid(values, rows, cols, H, W, fill=np.nan):
    """Scatter N pixel values back onto (H, W) grid for imshow plotting."""
    grid = np.full((H, W), fill, dtype=np.float32)
    grid[rows, cols] = values
    return grid


def plot_india_map(ax, grid, H, W, lats, lons, cmap, vmin, vmax, title, cbar_label):
    """
    Plot a (H, W) grid over India using imshow with proper lat/lon extent.
    lats[0] = southernmost, so origin='lower' orients correctly.
    """
    im = ax.imshow(
        grid,
        origin="lower",
        extent=[lons[0], lons[-1], lats[0], lats[-1]],
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        aspect="auto",
        interpolation="nearest",
    )
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title(title, fontweight="bold")
    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.04, label=cbar_label)
    return im


def find_month_idx(times_int, target_yyyymm, test_idx):
    """
    Return the position within the test set (0-indexed) for a given YYYYMM.
    Returns None if not found.
    """
    times_test = times_int[test_idx]
    matches    = np.where(times_test == target_yyyymm)[0]
    return int(matches[0]) if len(matches) > 0 else None


# ── FIGURE 1 & 2: SPATIAL PROBABILITY MAP + CASE STUDY ──────────────────────

def plot_probability_maps(res, npz_data, out_dir, case_month_yyyymm=201809):
    """
    Fig 1: India P(SEV) probability map for 2018 drought month.
    Fig 2: 3-panel comparison — Ground truth | Deterministic pred | P(SEV) probability.
    """
    pixel_lats, pixel_lons, rows, cols, H, W, lats, lons = get_geometry(npz_data)
    test_idx  = npz_data["test_idx"]
    times_int = npz_data["times_int"]

    # Find case study month
    m_idx = find_month_idx(times_int, case_month_yyyymm, test_idx)
    if m_idx is None:
        # Fallback: pick a month with most SEV pixels
        sev_counts = (res["targets"] == 0).sum(dim=-1).numpy()
        m_idx      = int(np.argmax(sev_counts))
        case_month_yyyymm = int(times_int[test_idx[m_idx]])

    month_str = f"{case_month_yyyymm // 100}-{case_month_yyyymm % 100:02d}"
    probs_m   = res["probs"][m_idx].numpy()          # (N, 3)
    preds_m   = res["preds"][m_idx].numpy()          # (N,)
    targets_m = res["targets"][m_idx].numpy()        # (N,)

    # ── Figure 1: P(SEV) map ──────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 7))
    grid    = make_grid(probs_m[:, 0], rows, cols, H, W)
    plot_india_map(ax, grid, H, W, lats, lons,
                   cmap=SEV_CMAP, vmin=0, vmax=1,
                   title=f"DroughtMamba — P(SEV) Forecast\n{month_str}",
                   cbar_label="P(Severe Drought)")
    fig.savefig(out_dir / "fig01_psev_map.png")
    plt.close(fig)

    # ── Figure 2: 3-panel comparison ─────────────────────────────────────────
    cmap_class = mcolors.ListedColormap(["#d62728", "#ff7f0e", "#2ca02c"])
    bounds     = [-0.5, 0.5, 1.5, 2.5]
    norm_class = mcolors.BoundaryNorm(bounds, cmap_class.N)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    for ax_i, (data_arr, title, is_class) in enumerate([
        (targets_m,    f"Ground Truth\n{month_str}",              True),
        (preds_m,      f"Deterministic Prediction\n{month_str}",  True),
        (probs_m[:, 0], f"P(SEV) Probability\n{month_str}",       False),
    ]):
        ax = axes[ax_i]
        grid = make_grid(data_arr, rows, cols, H, W)
        if is_class:
            im = ax.imshow(grid, origin="lower",
                           extent=[lons[0], lons[-1], lats[0], lats[-1]],
                           cmap=cmap_class, norm=norm_class,
                           aspect="auto", interpolation="nearest")
            cbar = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.04, ticks=[0, 1, 2])
            cbar.ax.set_yticklabels(["SEV", "MOD", "ND"])
        else:
            im = ax.imshow(grid, origin="lower",
                           extent=[lons[0], lons[-1], lats[0], lats[-1]],
                           cmap=SEV_CMAP, vmin=0, vmax=1,
                           aspect="auto", interpolation="nearest")
            plt.colorbar(im, ax=ax, fraction=0.03, pad=0.04, label="P(SEV)")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Lon (°E)")
        ax.set_ylabel("Lat (°N)")

    fig.suptitle("DroughtMamba Case Study — 2018 Drought Event", fontsize=14,
                 fontweight="bold", y=1.01)
    fig.savefig(out_dir / "fig02_case_study.png")
    plt.close(fig)
    print("  Saved: fig01_psev_map.png, fig02_case_study.png")


# ── FIGURE 3 & 4: UNCERTAINTY MAPS ──────────────────────────────────────────

def plot_uncertainty_maps(res, npz_data, out_dir, case_month_yyyymm=201809):
    """
    Fig 3: MC-Dropout total predictive entropy map.
    Fig 4: Two-panel epistemic vs aleatoric uncertainty for case study month.
    """
    pixel_lats, pixel_lons, rows, cols, H, W, lats, lons = get_geometry(npz_data)
    test_idx  = npz_data["test_idx"]
    times_int = npz_data["times_int"]

    m_idx    = find_month_idx(times_int, case_month_yyyymm, test_idx)
    if m_idx is None:
        sev_counts = (res["targets"] == 0).sum(dim=-1).numpy()
        m_idx      = int(np.argmax(sev_counts))
        case_month_yyyymm = int(times_int[test_idx[m_idx]])
    month_str = f"{case_month_yyyymm // 100}-{case_month_yyyymm % 100:02d}"

    mc      = res["mc"]
    pred_ent_m  = mc["predictive_ent"][m_idx].numpy()
    aleat_ent_m = mc["aleatoric_ent"][m_idx].numpy()
    epist_ent_m = mc["epistemic_ent"][m_idx].numpy()

    vmax_ent = np.nanpercentile(pred_ent_m[pred_ent_m > 0], 99) + 1e-6

    # ── Figure 3: Total predictive entropy ───────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 7))
    grid    = make_grid(pred_ent_m, rows, cols, H, W)
    plot_india_map(ax, grid, H, W, lats, lons,
                   cmap=UNC_CMAP, vmin=0, vmax=vmax_ent,
                   title=f"Predictive Uncertainty (Total Entropy)\n{month_str}",
                   cbar_label="H[ȳ] (nats)")
    fig.savefig(out_dir / "fig03_uncertainty_total.png")
    plt.close(fig)

    # ── Figure 4: Epistemic vs aleatoric ─────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax_i, (arr, title) in enumerate([
        (epist_ent_m, f"Epistemic Uncertainty (BALD)\n{month_str}"),
        (aleat_ent_m, f"Aleatoric Uncertainty\n{month_str}"),
    ]):
        ax   = axes[ax_i]
        grid = make_grid(arr, rows, cols, H, W)
        plot_india_map(ax, grid, H, W, lats, lons,
                       cmap=UNC_CMAP, vmin=0, vmax=vmax_ent,
                       title=title, cbar_label="Entropy (nats)")
    fig.suptitle("MC-Dropout Uncertainty Decomposition", fontsize=13,
                 fontweight="bold")
    fig.savefig(out_dir / "fig04_uncertainty_decomp.png")
    plt.close(fig)
    print("  Saved: fig03_uncertainty_total.png, fig04_uncertainty_decomp.png")


# ── FIGURE 5: RELIABILITY DIAGRAM ─────────────────────────────────────────────

def plot_reliability(res, out_dir, n_bins=10):
    """
    Fig 5: Reliability diagram for SEV class — predicted P(SEV) vs observed frequency.
    Shows both raw logits (before T-scaling) and calibrated (after T-scaling).
    """
    targets_flat = res["targets"].reshape(-1).numpy()   # (M*N,)
    valid        = targets_flat >= 0

    # Before calibration: raw logits
    raw_probs    = F.softmax(res["logits"], dim=-1)
    raw_psev     = raw_probs[..., 0].reshape(-1).numpy()[valid]

    # After calibration: temperature-scaled
    cal_psev     = res["probs"][..., 0].reshape(-1).numpy()[valid]
    y_true_sev   = (targets_flat[valid] == 0).astype(float)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, psev, label, color in [
        (axes[0], raw_psev, "Before calibration", "#d62728"),
        (axes[1], cal_psev, f"After T-scaling (T={res['temperature']:.3f})", "#2ca02c"),
    ]:
        bins      = np.linspace(0, 1, n_bins + 1)
        bin_means = []
        bin_fracs = []
        bin_sizes = []
        for i in range(n_bins):
            mask = (psev >= bins[i]) & (psev < bins[i + 1])
            if mask.sum() > 0:
                bin_means.append(psev[mask].mean())
                bin_fracs.append(y_true_sev[mask].mean())
                bin_sizes.append(mask.sum())

        bin_means = np.array(bin_means)
        bin_fracs = np.array(bin_fracs)

        ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Perfect calibration", alpha=0.6)
        ax.scatter(bin_means, bin_fracs, s=np.array(bin_sizes) / bin_sizes[0] * 80 + 20,
                   c=color, alpha=0.85, edgecolors="k", linewidths=0.5, zorder=5)
        ax.plot(bin_means, bin_fracs, "-", color=color, alpha=0.7, lw=2, label=label)

        # ECE
        weights = np.array(bin_sizes) / sum(bin_sizes)
        ece     = float(np.sum(weights * np.abs(bin_means - bin_fracs)))
        ax.text(0.05, 0.90, f"ECE = {ece:.4f}", transform=ax.transAxes,
                fontsize=10, color=color, fontweight="bold")

        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel("Predicted P(SEV)")
        ax.set_ylabel("Observed SEV Frequency")
        ax.set_title(label, fontweight="bold")
        ax.legend(loc="upper left", fontsize=9)

    fig.suptitle("Reliability Diagram — SEV Class", fontsize=13, fontweight="bold")
    fig.savefig(out_dir / "fig05_reliability.png")
    plt.close(fig)
    print("  Saved: fig05_reliability.png")


# ── FIGURE 6: CONFUSION MATRIX ────────────────────────────────────────────────

def plot_confusion(res, out_dir):
    """Fig 6: Normalized confusion matrix with percentage labels."""
    preds_flat   = res["preds"].reshape(-1).numpy()
    targets_flat = res["targets"].reshape(-1).numpy()
    valid        = targets_flat >= 0

    cm = np.zeros((3, 3), dtype=np.int64)
    for t, p in zip(targets_flat[valid], preds_flat[valid]):
        cm[int(t), int(p)] += 1

    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(6, 5))
    im      = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    for i in range(3):
        for j in range(3):
            pct = cm_norm[i, j] * 100
            cnt = cm[i, j]
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(j, i, f"{pct:.1f}%\n({cnt:,})",
                    ha="center", va="center", fontsize=9, color=color)

    ax.set_xticks([0, 1, 2]); ax.set_yticks([0, 1, 2])
    ax.set_xticklabels(CLASS_NAMES); ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted Class"); ax.set_ylabel("True Class")
    ax.set_title("Confusion Matrix (row-normalised)", fontweight="bold")
    fig.savefig(out_dir / "fig06_confusion.png")
    plt.close(fig)
    print("  Saved: fig06_confusion.png")


# ── FIGURE 7: SEV PRECISION-RECALL CURVE ─────────────────────────────────────

def plot_pr_curve(res, out_dir):
    """Fig 7: SEV precision-recall curve across P(SEV) thresholds."""
    probs_sev    = res["probs"][..., 0].reshape(-1).numpy()
    targets_flat = res["targets"].reshape(-1).numpy()
    valid        = targets_flat >= 0
    y_true_sev   = (targets_flat[valid] == 0).astype(float)
    p_sev        = probs_sev[valid]

    thresholds = np.linspace(0.01, 0.99, 200)
    precisions, recalls, f1s = [], [], []
    for thr in thresholds:
        y_pred = (p_sev >= thr).astype(float)
        tp = np.sum((y_pred == 1) & (y_true_sev == 1))
        fp = np.sum((y_pred == 1) & (y_true_sev == 0))
        fn = np.sum((y_pred == 0) & (y_true_sev == 1))
        prec = tp / (tp + fp + 1e-8)
        rec  = tp / (tp + fn + 1e-8)
        f1   = 2 * prec * rec / (prec + rec + 1e-8)
        precisions.append(prec); recalls.append(rec); f1s.append(f1)

    best_f1_idx = int(np.argmax(f1s))
    best_thr    = thresholds[best_f1_idx]

    fig, ax = plt.subplots(figsize=(6, 5))
    sc = ax.scatter(recalls, precisions, c=thresholds, cmap="plasma",
                    s=6, alpha=0.7, zorder=5)
    plt.colorbar(sc, ax=ax, label="Probability threshold")
    ax.scatter(recalls[best_f1_idx], precisions[best_f1_idx],
               s=150, c="red", marker="*", zorder=10,
               label=f"Best F1={f1s[best_f1_idx]:.3f} @ thr={best_thr:.2f}")
    ax.set_xlabel("Recall (SEV)"); ax.set_ylabel("Precision (SEV)")
    ax.set_title("SEV Precision–Recall Curve", fontweight="bold")
    ax.legend(fontsize=9)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fig.savefig(out_dir / "fig07_pr_curve.png")
    plt.close(fig)
    print("  Saved: fig07_pr_curve.png")


# ── FIGURE 8: LEAD-TIME SKILL DEGRADATION ────────────────────────────────────

def plot_lead_degradation(lead_results: dict, out_dir):
    """
    Fig 8: HSS and CRPSS vs lead time.
    lead_results: dict mapping lead (int) → dict with 'hss', 'crpss', 'f1_sev'
    Also overlays Tier-1 and Tier-0 reference values.
    """
    leads      = sorted(lead_results.keys())
    hss_vals   = [lead_results[l]["hss"]   for l in leads]
    crpss_vals = [lead_results[l]["crpss"] for l in leads]
    f1_vals    = [lead_results[l]["f1_sev"] for l in leads]

    # Reference lines (from our existing results)
    tier0_hss   = {1: 0.4442, 3: 0.1985, 6: 0.0909}   # Persistence
    tier1_hss   = {1: 0.4197, 3: 0.1236, 6: 0.0187}   # PixelGRU
    tier0_crpss = {1: 0.1522, 3: -0.142, 6: -0.595}   # Persistence
    tier1_crpss = {1: 0.4285, 3: 0.1072, 6: 0.1363}   # PixelLSTM

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, vals, ref_dm, ref_t1, ref_t0, ylabel, title in [
        (axes[0], hss_vals, hss_vals, tier1_hss, tier0_hss,
         "Heidke Skill Score (HSS)", "Deterministic Skill vs Lead Time"),
        (axes[1], crpss_vals, crpss_vals, tier1_crpss, tier0_crpss,
         "CRPSS", "Probabilistic Skill vs Lead Time"),
    ]:
        ax.plot(leads, vals, "o-", lw=2.5, ms=9, color="#1f77b4",
                label="DroughtMamba", zorder=5)
        ax.plot(leads, [ref_t1.get(l, np.nan) for l in leads],
                "s--", lw=1.5, ms=7, color="#9467bd", alpha=0.8, label="PixelLSTM/GRU")
        ax.plot(leads, [ref_t0.get(l, np.nan) for l in leads],
                "^:", lw=1.5, ms=7, color="#8c564b", alpha=0.8, label="Persistence")
        ax.axhline(0, color="gray", lw=1, ls="--", alpha=0.5)
        ax.set_xticks(leads)
        ax.set_xticklabels([f"Lead={l}" for l in leads])
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        ax.legend(fontsize=9)

    fig.suptitle("DroughtMamba Skill vs Lead Time", fontsize=13, fontweight="bold")
    fig.savefig(out_dir / "fig08_lead_degradation.png")
    plt.close(fig)
    print("  Saved: fig08_lead_degradation.png")


# ── FIGURE 9: PER-CALENDAR-MONTH HSS ─────────────────────────────────────────

def plot_monthly_skill(res, out_dir):
    """Fig 9: HSS by calendar month — reveals seasonal predictability structure."""
    from sklearn.metrics import f1_score

    probs_all   = res["probs"]     # (M, N, 3)
    preds_all   = res["preds"]     # (M, N)
    targets_all = res["targets"]   # (M, N)
    months_all  = res["months"]    # (M,)

    month_names  = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    month_hss    = {}
    month_f1sev  = {}

    for m in range(12):
        idx  = (months_all == m).nonzero(as_tuple=True)[0]
        if len(idx) == 0:
            continue
        p_m = preds_all[idx].reshape(-1).numpy()
        t_m = targets_all[idx].reshape(-1).numpy()
        valid = t_m >= 0
        p_m, t_m = p_m[valid], t_m[valid]

        # HSS
        from sklearn.metrics import cohen_kappa_score
        if len(np.unique(t_m)) > 1:
            hss = cohen_kappa_score(t_m, p_m)
        else:
            hss = 0.0
        month_hss[m] = hss

        # f1_sev
        f1 = f1_score(t_m, p_m, labels=[0], average="macro", zero_division=0)
        month_f1sev[m] = f1

    months_present = sorted(month_hss.keys())
    x_labels       = [month_names[m] for m in months_present]
    hss_vals_m     = [month_hss[m] for m in months_present]
    f1_vals_m      = [month_f1sev[m] for m in months_present]

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    x = np.arange(len(months_present))

    for ax, vals, ylabel, color in [
        (axes[0], hss_vals_m, "HSS", "#1f77b4"),
        (axes[1], f1_vals_m,  "F1 (SEV)", "#d62728"),
    ]:
        bars = ax.bar(x, vals, color=color, alpha=0.75, edgecolor="k", linewidth=0.5)
        ax.axhline(0, color="gray", lw=1, ls="--")
        ax.set_ylabel(ylabel, fontsize=11)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{val:.2f}", ha="center", va="bottom", fontsize=8)

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(x_labels, fontsize=10)
    axes[0].set_title("Seasonal Skill Variation — DroughtMamba Lead=1",
                       fontweight="bold", fontsize=13)

    fig.savefig(out_dir / "fig09_monthly_skill.png")
    plt.close(fig)
    print("  Saved: fig09_monthly_skill.png")


# ── FIGURE 10: CLASS PROBABILITY DISTRIBUTION ─────────────────────────────────

def plot_prob_distribution(res, out_dir):
    """Fig 10: Distribution of P(SEV), P(MOD), P(ND) for each true class."""
    probs_flat   = res["probs"].reshape(-1, 3).numpy()
    targets_flat = res["targets"].reshape(-1).numpy()
    valid        = targets_flat >= 0

    probs_v   = probs_flat[valid]
    targets_v = targets_flat[valid]

    fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharey=True)
    class_labels = ["SEV", "MOD", "ND"]
    bins         = np.linspace(0, 1, 40)

    for ax, c_idx, c_name, c_color in zip(axes, [0, 1, 2], class_labels, CLASS_COLORS):
        for true_c, true_name, true_col, alpha in zip(
            [0, 1, 2], class_labels, CLASS_COLORS, [0.85, 0.65, 0.45]
        ):
            mask = targets_v == true_c
            if mask.sum() > 0:
                ax.hist(probs_v[mask, c_idx], bins=bins, density=True, alpha=alpha,
                        color=true_col, label=f"True={true_name}", edgecolor="none")
        ax.set_xlabel(f"P({c_name})")
        ax.set_title(f"Predicted P({c_name})\nby true class", fontweight="bold")
        ax.legend(fontsize=8)

    axes[0].set_ylabel("Density")
    fig.suptitle("Class Probability Distributions", fontsize=13, fontweight="bold")
    fig.savefig(out_dir / "fig10_prob_distribution.png")
    plt.close(fig)
    print("  Saved: fig10_prob_distribution.png")


# ── FIGURE 11: CONFORMAL PREDICTION ───────────────────────────────────────────

def plot_conformal(res, npz_data, out_dir, coverage_target=0.90):
    """
    Fig 11: Conformal prediction (RAPS-style) calibrated on val set.
    Since we have test set here, we simulate with a 50/50 split of test.
    Shows: prediction set size distribution, empirical vs target coverage.
    """
    probs_flat   = res["probs"].reshape(-1, 3).numpy()    # (M*N, 3)
    targets_flat = res["targets"].reshape(-1).numpy()

    valid     = targets_flat >= 0
    probs_v   = probs_flat[valid]
    targets_v = targets_flat[valid].astype(int)

    # Calibrate on first half, evaluate on second half (demo only)
    n_cal  = len(targets_v) // 2
    p_cal  = probs_v[:n_cal]
    t_cal  = targets_v[:n_cal]
    p_test = probs_v[n_cal:]
    t_test = targets_v[n_cal:]

    # Non-conformity score: 1 - p(true_class)
    scores_cal = 1.0 - p_cal[np.arange(n_cal), t_cal]
    q_hat      = np.quantile(scores_cal,
                             np.ceil((n_cal + 1) * coverage_target) / n_cal)
    q_hat      = min(q_hat, 1.0)

    # Build prediction sets
    set_sizes    = []
    covered      = []
    for i in range(len(t_test)):
        pred_set = np.where(1 - p_test[i] <= q_hat)[0]
        set_sizes.append(len(pred_set))
        covered.append(int(t_test[i]) in pred_set)

    set_sizes    = np.array(set_sizes)
    emp_coverage = np.mean(covered)
    size_counts  = [np.sum(set_sizes == s) for s in [1, 2, 3]]

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    # Set size distribution
    axes[0].bar([1, 2, 3],
                [100 * c / len(set_sizes) for c in size_counts],
                color=["#2ca02c", "#ff7f0e", "#d62728"],
                edgecolor="k", linewidth=0.7, alpha=0.8)
    axes[0].set_xlabel("Prediction Set Size |S|")
    axes[0].set_ylabel("% of test pixels")
    axes[0].set_xticks([1, 2, 3])
    axes[0].set_xticklabels(["|S|=1\n(certain)", "|S|=2\n(uncertain)", "|S|=3\n(very unc.)"])
    axes[0].set_title(f"Prediction Set Sizes\n(target coverage={coverage_target:.0%})",
                      fontweight="bold")

    # Coverage
    axes[1].barh(["Target", "Empirical"],
                 [coverage_target, emp_coverage],
                 color=["#aec7e8", "#1f77b4"],
                 edgecolor="k", linewidth=0.7, height=0.5)
    axes[1].set_xlim(0.5, 1.0)
    axes[1].axvline(coverage_target, color="gray", ls="--", lw=1.5)
    for v, label in [(coverage_target, "Target"), (emp_coverage, "Empirical")]:
        axes[1].text(v + 0.002, [0, 1][label == "Empirical"],
                     f"{v:.3f}", va="center", fontsize=10)
    axes[1].set_xlabel("Coverage")
    axes[1].set_title("Marginal Coverage\n(conformal guarantee)", fontweight="bold")

    fig.suptitle(f"Conformal Prediction (RAPS, q̂={q_hat:.3f})",
                 fontsize=13, fontweight="bold")
    fig.savefig(out_dir / "fig11_conformal.png")
    plt.close(fig)
    print("  Saved: fig11_conformal.png")


# ── FIGURE 12: TIER COMPARISON BAR CHART ─────────────────────────────────────

def plot_tier_comparison(dm_hss, dm_crpss, dm_f1sev, out_dir):
    """Fig 12: DroughtMamba vs all tiers — HSS and CRPSS comparison bar chart."""
    models = {
        # Tier 0
        "Persistence": {"hss": 0.4442, "crpss": 0.1522, "f1_sev": 0.4846, "tier": 0},
        "XGBoost":     {"hss": 0.4360, "crpss": 0.3216, "f1_sev": 0.4806, "tier": 0},
        # Tier 1
        "PixelGRU":    {"hss": 0.4197, "crpss": 0.4162, "f1_sev": 0.4205, "tier": 1},
        "PixelLSTM":   {"hss": 0.4122, "crpss": 0.4285, "f1_sev": 0.4309, "tier": 1},
        "PixelTCN":    {"hss": 0.4068, "crpss": 0.4099, "f1_sev": 0.3906, "tier": 1},
        "PixelMamba":  {"hss": 0.3910, "crpss": 0.4010, "f1_sev": 0.3925, "tier": 1},
        "PatchTST":    {"hss": 0.3895, "crpss": 0.3909, "f1_sev": 0.3589, "tier": 1},
        # Tier 2
        "ConvLSTM":    {"hss": 0.3862, "crpss": 0.4074, "f1_sev": 0.3269, "tier": 2},
        # Tier 3 (placeholder if dm_hss is None)
        "DroughtMamba": {"hss": dm_hss, "crpss": dm_crpss, "f1_sev": dm_f1sev, "tier": 3},
    }

    tier_colors = {0: "#bcbd22", 1: "#9467bd", 2: "#e377c2", 3: "#1f77b4"}
    names  = list(models.keys())
    hss_v  = [models[m]["hss"]    or 0 for m in names]
    crpss_v= [models[m]["crpss"]  or 0 for m in names]
    f1_v   = [models[m]["f1_sev"] or 0 for m in names]
    colors = [tier_colors[models[m]["tier"]] for m in names]

    x = np.arange(len(names))
    w = 0.28

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, vals, ylabel, title in [
        (axes[0], hss_v,  "HSS",    "Heidke Skill Score"),
        (axes[1], crpss_v,"CRPSS",  "CRPSS (probabilistic)"),
        (axes[2], f1_v,   "F1(SEV)","F1 Score — Severe Drought"),
    ]:
        bars = ax.bar(x, vals, color=colors, edgecolor="k", linewidth=0.5, alpha=0.85)
        # Highlight DroughtMamba
        dm_idx = names.index("DroughtMamba")
        bars[dm_idx].set_edgecolor("#1f77b4")
        bars[dm_idx].set_linewidth(2.5)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=40, ha="right", fontsize=9)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        ax.axhline(0, color="gray", lw=0.8, ls="--")

    # Legend
    patches = [mpatches.Patch(color=c, label=f"Tier {t}")
               for t, c in tier_colors.items()]
    axes[0].legend(handles=patches, fontsize=9, loc="upper right")

    fig.suptitle("Model Comparison — All Tiers (test set, lead=1, calibrated)",
                 fontsize=13, fontweight="bold")
    fig.savefig(out_dir / "fig12_tier_comparison.png")
    plt.close(fig)
    print("  Saved: fig12_tier_comparison.png")


# ── HELPERS ───────────────────────────────────────────────────────────────────

def compute_quick_metrics(res):
    """Compute HSS, CRPSS, f1_sev from model outputs for the tier comparison."""
    from sklearn.metrics import cohen_kappa_score, f1_score

    preds_flat   = res["preds"].reshape(-1).numpy()
    targets_flat = res["targets"].reshape(-1).numpy()
    probs_flat   = res["probs"].reshape(-1, 3).numpy()
    valid        = targets_flat >= 0
    p, t         = preds_flat[valid], targets_flat[valid]

    hss   = cohen_kappa_score(t, p)
    f1sev = f1_score(t, p, labels=[0], average="macro", zero_division=0)

    # CRPSS: load clim probs from npz if available
    # Simplified CRPSS: compare model CRPS to climatology CRPS
    # (for quick reporting; full CRPSS is in evaluate.py)
    crpss = float("nan")

    return {"hss": hss, "f1_sev": f1sev, "crpss": crpss}


def load_lead_metrics(run_dir: Path) -> dict:
    """
    Try to load pre-computed test metrics from run_dir/test_metrics.json
    (written by evaluate.py). Falls back to computing from model outputs.
    """
    metrics_path = run_dir / "test_metrics.json"
    if metrics_path.exists():
        with open(metrics_path) as f:
            m = json.load(f)
        return {
            "hss":    m.get("deterministic", {}).get("hss", None),
            "crpss":  m.get("probabilistic", {}).get("crpss", None),
            "f1_sev": m.get("deterministic", {}).get("f1_sev", None),
        }
    return {"hss": None, "crpss": None, "f1_sev": None}


# ── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Visualize DroughtMamba results")
    parser.add_argument("--run_dir", type=str, required=True,
                        help="Path to trained run directory")
    parser.add_argument("--lead3_dir", type=str, default=None,
                        help="Path to lead=3 run dir (for lead degradation plot)")
    parser.add_argument("--lead6_dir", type=str, default=None,
                        help="Path to lead=6 run dir (for lead degradation plot)")
    parser.add_argument("--split",      type=str, default="test")
    parser.add_argument("--mc_samples", type=int, default=50)
    parser.add_argument("--device",     type=str, default=None)
    parser.add_argument("--out_dir",    type=str, default=None)
    parser.add_argument("--case_month", type=int, default=201809,
                        help="YYYYMM for case study (default: 201809 = Sep 2018)")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    assert run_dir.exists(), f"run_dir not found: {run_dir}"

    out_dir = Path(args.out_dir) if args.out_dir else run_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*60}")
    print(f"  DroughtMamba Visualization")
    print(f"  run_dir  : {run_dir}")
    print(f"  out_dir  : {out_dir}")
    print(f"  device   : {device}")
    print(f"  mc_samples: {args.mc_samples}")
    print(f"{'='*60}\n")

    # ── Load data and model ───────────────────────────────────────────────────
    npz_data, cfg, npz_path = load_npz(run_dir)
    print("  Loading model and running inference...")
    res = load_model_and_evaluate(
        run_dir, npz_path, cfg,
        split      = args.split,
        device     = device,
        mc_samples = args.mc_samples,
    )
    print(f"  Inference done: {res['n_samples']} months × {res['N_pix']} pixels")
    print(f"  Temperature: {res['temperature']:.4f}")

    # ── Compute quick metrics for tier comparison ─────────────────────────────
    qm = compute_quick_metrics(res)
    print(f"  Quick metrics: HSS={qm['hss']:.4f}  f1_sev={qm['f1_sev']:.4f}")

    # ── Generate all figures ──────────────────────────────────────────────────
    print("\n  Generating figures...")

    plot_probability_maps(res, npz_data, out_dir, args.case_month)
    plot_uncertainty_maps(res, npz_data, out_dir, args.case_month)
    plot_reliability(res, out_dir)
    plot_confusion(res, out_dir)
    plot_pr_curve(res, out_dir)
    plot_monthly_skill(res, out_dir)
    plot_prob_distribution(res, out_dir)
    plot_conformal(res, npz_data, out_dir)

    # ── Lead-time degradation (if extra run_dirs provided) ───────────────────
    lead_cfg  = cfg["data"]["lead"]
    lead_res  = {lead_cfg: {
        "hss":    qm["hss"],
        "crpss":  qm.get("crpss", float("nan")),
        "f1_sev": qm["f1_sev"],
    }}
    for lead, d in [(3, args.lead3_dir), (6, args.lead6_dir)]:
        if d:
            m = load_lead_metrics(Path(d))
            if any(v is not None for v in m.values()):
                lead_res[lead] = m

    if len(lead_res) > 1:
        plot_lead_degradation(lead_res, out_dir)
    else:
        print("  Skipping lead degradation (need --lead3_dir / --lead6_dir)")

    # ── Tier comparison ───────────────────────────────────────────────────────
    plot_tier_comparison(qm["hss"], qm.get("crpss"), qm["f1_sev"], out_dir)

    print(f"\n  All figures saved to: {out_dir}")
    print(f"  {'='*50}")
    print(f"  Summary:")
    print(f"    HSS   = {qm['hss']:.4f}")
    print(f"    F1sev = {qm['f1_sev']:.4f}")
    print(f"    T     = {res['temperature']:.4f}")
    print(f"  {'='*50}\n")


if __name__ == "__main__":
    main()

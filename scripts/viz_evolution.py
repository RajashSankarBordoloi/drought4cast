#!/usr/bin/env python3
"""
viz_evolution.py — Fixed-window evolution tracking visualization.

Given a fixed input window ending at --input_end (default: Oct 2018 = 201810),
loads each lead's checkpoint and plots predictions at t+1, t+2, t+3 alongside
ground truth.

Layout: 3 rows × 3 cols
  Row 0 : Ground Truth           — col 0=L1, 1=L2, 2=L3
  Row 1 : Predicted Class        — col 0=L1, 1=L2, 2=L3  (with per-lead metrics)
  Row 2 : P(SEV) heatmap         — col 0=L1, 1=L2, 2=L3

Success criterion: all three rows should show visually different spatial patterns
(the drought is spreading — L1/L2/L3 should look progressively different from the
current drought state, not identical echoes).

Usage:
    python scripts/viz_evolution.py \\
        --ckpt_lead1 checkpoints/mamba_dual_seed_42/best_model.pt \\
        --ckpt_lead2 checkpoints/mamba_dual_lead2_pd03_seed_42/best_model.pt \\
        --ckpt_lead3 checkpoints/mamba_dual_lead3_pd03_seed_42/best_model.pt \\
        --persist_decay 0.3 --no_persist \\
        --out experiments/viz_evolution_pd03.png
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CRISPConfig
from models.drought_mamba import DroughtMamba
from data.dataset import (build_coord_channels, _compute_regional_context,
                           _compute_motion_features, _compute_per_timestep_context)


# ── Colormaps ─────────────────────────────────────────────────────────────────
CLASS_COLORS = ["#C0392B", "#F39C12", "#ECF0F1"]   # SEV, MOD, ND
LEAD_COLORS  = ["#2196F3", "#FF9800", "#9C27B0"]   # blue, orange, purple

PSEV_COLORS = ["#FFFFFF", "#FEF0D9", "#FDCC8A", "#FC8D59", "#E34A33", "#B30000"]
PSEV_CMAP   = mcolors.LinearSegmentedColormap.from_list("psev", PSEV_COLORS, N=256)


def _class_cmap_norm():
    cmap = mcolors.ListedColormap(CLASS_COLORS)
    norm = mcolors.BoundaryNorm([0, 1, 2, 3], cmap.N)
    return cmap, norm


def _style_ax(ax, title="", fontsize=9, lead_color=None, border_side="top"):
    ax.set_xticks([])
    ax.set_yticks([])
    for side, spine in ax.spines.items():
        if lead_color and side == border_side:
            spine.set_linewidth(3)
            spine.set_color(lead_color)
        else:
            spine.set_linewidth(0.4)
            spine.set_color("#888888")
    if title:
        ax.set_title(title, fontsize=fontsize, pad=4)


# ---------------------------------------------------------------------------
# Input tensor builder (mirrors DroughtDataset.__getitem__ exactly)
# ---------------------------------------------------------------------------

def build_input(data: dict, t: int, lead: int, persist_decay: float,
                cfg: CRISPConfig,
                regional_context: bool = False,
                cascade_input: np.ndarray | None = None,
                motion_features: bool = False,
                per_timestep_context: bool = False) -> np.ndarray:
    """
    Build (C, seq_len, H, W) input tensor for timestep t and lead.

    cascade_input : (3, H, W) float32 lead=1 P(SEV/MOD/ND) map, or None.
    Returns numpy array of shape (C, sl, H, W) where C depends on flags.
    """
    sl   = cfg.seq_len
    H, W = cfg.spatial_h, cfg.spatial_w

    X_spatial  = data["X_spatial"].astype(np.float32)
    X_spatial[:, :9, :] = np.clip(X_spatial[:, :9, :], -6.0, 6.0)
    X_telecon  = data["X_telecon"].astype(np.float32)
    y_class    = data["y"].astype(np.int8)
    SMP        = data["SMP"].astype(np.float32)
    times_int  = data["times_int"]
    mask       = data["mask_refined"].astype(bool)
    vr, vc     = np.where(mask)
    N_pix      = int(mask.sum())

    x_spat   = X_spatial[t - sl + 1: t + 1].copy()   # (sl, 13, N_pix)
    y_hist   = y_class[t - sl + 1: t + 1]             # (sl, N_pix)
    y_1hot   = np.zeros((sl, 3, N_pix), dtype=np.float32)
    for c in range(3):
        y_1hot[:, c, :] = (y_hist == c).astype(np.float32)
    smp_hist = SMP[t - sl + 1: t + 1].copy()[:, np.newaxis, :]  # (sl, 1, N_pix)
    x_spat17 = np.concatenate([x_spat, y_1hot, smp_hist], axis=1)  # (sl, 17, N_pix)

    x_tc    = X_telecon[t - sl + 1: t + 1].copy()    # (sl, 6)
    fc_m    = float(times_int[t + lead] % 100)
    fc_enc  = np.tile([[math.sin(2*math.pi*fc_m/12), math.cos(2*math.pi*fc_m/12)]], (sl, 1))
    in_enc  = np.zeros((sl, 2), dtype=np.float32)
    for k in range(sl):
        m = float(times_int[t - sl + 1 + k] % 100)
        in_enc[k] = [math.sin(2*math.pi*m/12), math.cos(2*math.pi*m/12)]
    x_tele10 = np.concatenate([x_tc, fc_enc, in_enc], axis=1).astype(np.float32)

    x_dyn = np.zeros((sl, 27, H, W), dtype=np.float32)
    x_dyn[:, :17, vr, vc] = x_spat17
    x_dyn[:, 17:, :, :]   = x_tele10[:, :, np.newaxis, np.newaxis]

    coords   = build_coord_channels(cfg)
    coords_t = np.broadcast_to(coords[np.newaxis], (sl, 4, H, W)).copy()

    x_out = np.concatenate([x_dyn, coords_t], axis=1).transpose(1, 0, 2, 3)  # (31, sl, H, W)

    if persist_decay < 1.0:
        x_out[13:17] *= persist_decay

    if regional_context:
        rc = _compute_regional_context(x_out)           # (12, sl, H, W)
        x_out = np.concatenate([x_out, rc], axis=0)

    if cascade_input is not None:
        casc_t = np.broadcast_to(
            cascade_input[:, np.newaxis], (3, sl, H, W)
        ).copy()                                         # (3, sl, H, W)
        x_out = np.concatenate([x_out, casc_t], axis=0)

    if motion_features:
        mf = _compute_motion_features(x_out)            # (3, sl, H, W)
        x_out = np.concatenate([x_out, mf], axis=0)

    if per_timestep_context:
        ptc = _compute_per_timestep_context(x_out)      # (10, sl, H, W)
        x_out = np.concatenate([x_out, ptc], axis=0)

    return x_out


# ---------------------------------------------------------------------------
# Model loader
# ---------------------------------------------------------------------------

def _is_aspp(sd: dict) -> bool:
    return any("local_refine.branches" in k or "local_refine.global_branch" in k
               for k in sd)


def load_model(ckpt_path: str, lead: int, no_persist: bool,
               device: torch.device,
               regional_context: bool = False,
               cascade_input_file: str | None = None,
               cascade_drop_prob: float = 0.3,
               motion_features: bool = False,
               per_timestep_context: bool = False) -> tuple[DroughtMamba, CRISPConfig]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg  = CRISPConfig()
    cfg.lead = lead
    sd   = ckpt["model_state"]

    # Auto-detect in_channels from first conv weight
    if "feat_proj.dw.weight" in sd:
        cfg.in_channels = sd["feat_proj.dw.weight"].shape[0]

    cfg.dual_stream   = any("temporal_mamba_recent" in k for k in sd)
    cfg.patch_spatial = any("patch_transformer" in k for k in sd)
    cfg.spatial_mamba = any("spatial_mamba.mamba_fwd" in k for k in sd)
    # Auto-detect STX fixes from checkpoint keys
    cfg.pre_temporal_spatial  = any("_pre_spatial.dw" in k for k in sd)
    cfg.pre_spatial_mamba     = any("_pre_spatial_mamba.norm" in k for k in sd)
    cfg.sts_mamba             = any("_sts_pre.norm" in k for k in sd)
    cfg.learned_persist_scale = any("persist_scale" in k for k in sd)
    if no_persist:
        cfg.persist_branch = False
    if regional_context:
        cfg.regional_context = True
    if cascade_input_file is not None:
        cfg.cascade_input_file = cascade_input_file
        cfg.cascade_drop_prob  = cascade_drop_prob
    if motion_features:
        cfg.motion_features = True
    if per_timestep_context:
        cfg.per_timestep_context = True

    if _is_aspp(sd):
        from models.drought_mamba_aspp import DroughtMambaASPP
        model = DroughtMambaASPP(cfg)
    else:
        model = DroughtMamba(cfg)

    model.load_state_dict(sd, strict=False)
    model.eval().to(device)
    return model, cfg


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------

def pixel_metrics(y_grid: np.ndarray, pred_cls: np.ndarray,
                  mask: np.ndarray) -> tuple[float, float, int]:
    y_v = y_grid[mask].astype(int)
    p_v = pred_cls[mask].astype(int)
    valid = y_v >= 0
    y_v, p_v = y_v[valid], p_v[valid]
    acc     = float((y_v == p_v).mean()) if len(y_v) else 0.0
    sev     = y_v == 0
    sev_rec = float((p_v[sev] == 0).mean()) if sev.sum() > 0 else float("nan")
    return acc, sev_rec, int(sev.sum())


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_lead1", required=True)
    parser.add_argument("--ckpt_lead2", required=True)
    parser.add_argument("--ckpt_lead3", required=True)
    parser.add_argument("--input_end",  type=int, default=201810)
    parser.add_argument("--persist_decay", type=float, default=1.0)
    parser.add_argument("--no_persist", action="store_true")
    parser.add_argument("--regional_context", action="store_true",
                        help="Fix B: use regional context channels in build_input()")
    parser.add_argument("--cascade_input_file", type=str, default=None,
                        help="Fix D: cascade NPZ applied to both L2 and L3 inputs")
    parser.add_argument("--cascade_input_file_l2", type=str, default=None,
                        help="Cascade chain: separate cascade NPZ for L2 (L1 preds)")
    parser.add_argument("--cascade_input_file_l3", type=str, default=None,
                        help="Cascade chain: separate cascade NPZ for L3 (L2 preds)")
    parser.add_argument("--persist_decay_l2", type=float, default=None,
                        help="Per-lead persist_decay override for L2 (e.g. 0.5)")
    parser.add_argument("--persist_decay_l3", type=float, default=None,
                        help="Per-lead persist_decay override for L3 (e.g. 0.3)")
    parser.add_argument("--cascade_drop_prob", type=float, default=0.3)
    parser.add_argument("--motion_features", action="store_true",
                        help="STX Fix 3: append SMP velocity + gradients to input")
    parser.add_argument("--per_timestep_context", action="store_true",
                        help="Tier 1: append 10-ch per-timestep spatial context (9 pools + velocity)")
    parser.add_argument("--npz_path", type=str,
                        default="data/processed/preprocessed_data_seq_len_6.npz")
    parser.add_argument("--out", type=str,
                        default="experiments/viz_evolution.png")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    npz = args.npz_path
    if not os.path.isabs(npz):
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        npz  = os.path.normpath(os.path.join(base, npz))
    data = np.load(npz, allow_pickle=False)
    times_int = data["times_int"]
    mask      = data["mask_refined"].astype(bool)
    y_class   = data["y"].astype(np.int8)
    vr, vc    = np.where(mask)

    matches = np.where(times_int == args.input_end)[0]
    if len(matches) == 0:
        raise ValueError(f"input_end={args.input_end} not found in times_int")
    t = int(matches[0])
    print(f"Input window: ...–{args.input_end}  (t={t})")
    for L in [1, 2, 3]:
        print(f"  Lead={L} target: {times_int[t + L]}")

    ckpts      = {1: args.ckpt_lead1, 2: args.ckpt_lead2, 3: args.ckpt_lead3}
    no_persist = args.no_persist

    # Per-lead persist_decay overrides (cascade chain: L2/L3 can use different values)
    persist_decay_by_lead = {
        1: args.persist_decay,
        2: args.persist_decay_l2 if args.persist_decay_l2 is not None else args.persist_decay,
        3: args.persist_decay_l3 if args.persist_decay_l3 is not None else args.persist_decay,
    }

    # Per-lead cascade input files (cascade chain: L2 uses L1 preds, L3 uses L2 preds)
    casc_file_by_lead = {
        1: None,
        2: args.cascade_input_file_l2 or args.cascade_input_file,
        3: args.cascade_input_file_l3 or args.cascade_input_file,
    }

    def _load_cascade_map(ci_file: str | None) -> np.ndarray | None:
        """Load the (3, H, W) cascade map for timestep t from an NPZ file."""
        if ci_file is None:
            return None
        ci_data = np.load(ci_file, allow_pickle=False)
        test_idx = data["test_idx"]
        t_in_test = np.where(test_idx == t)[0]
        if len(t_in_test) > 0:
            ci_probs = ci_data["test_probs"].astype(np.float32)
            return ci_probs[min(int(t_in_test[0]), len(ci_probs) - 1)]
        val_idx = data["val_idx"]
        t_in_val = np.where(val_idx == t)[0]
        if len(t_in_val) > 0:
            return ci_data["val_probs"].astype(np.float32)[int(t_in_val[0])]
        ci_map = np.zeros((3, mask.shape[0], mask.shape[1]), dtype=np.float32)
        print(f"  WARNING: t={t} not in test or val split for {ci_file}; cascade zeroed")
        return ci_map

    casc_input_by_lead = {
        lead: _load_cascade_map(casc_file_by_lead[lead]) for lead in [1, 2, 3]
    }

    cmap_cls, norm_cls = _class_cmap_norm()
    imshow_kw = dict(interpolation="nearest", aspect="equal", origin="lower")

    legend_patches = [
        Patch(color=CLASS_COLORS[0], label="SEV"),
        Patch(color=CLASS_COLORS[1], label="MOD"),
        Patch(color=CLASS_COLORS[2], label="ND", edgecolor="#aaa", linewidth=0.5),
        Patch(color="#cccccc",        label="Ocean/Invalid"),
    ]

    # 3 rows (GT / Pred / P(SEV))  ×  3 cols (L1 / L2 / L3)
    fig, axes = plt.subplots(3, 3, figsize=(14, 11))
    fig.patch.set_facecolor("#F5F5F5")

    title_str = (
        f"Spatiotemporal Evolution  |  Input ending {args.input_end}\n"
        f"persist_decay={args.persist_decay}   no_persist={no_persist}"
    )
    fig.suptitle(title_str, fontsize=11, fontweight="bold", y=0.995)

    row_labels = ["Ground Truth", "Pred Class", "P(SEV)"]
    for row_i, lbl in enumerate(row_labels):
        fig.text(0.01, 0.83 - row_i * 0.31, lbl,
                 fontsize=9, fontweight="bold", rotation=90,
                 va="center", ha="center", color="#333333")

    for col, lead in enumerate([1, 2, 3]):
        lc = LEAD_COLORS[col]

        cfg = CRISPConfig()
        cfg.lead = lead
        if no_persist:
            cfg.persist_branch = False

        target_t = t + lead
        y_land   = y_class[target_t]
        y_grid   = np.full((cfg.spatial_h, cfg.spatial_w), -1, dtype=np.int64)
        y_grid[vr, vc] = y_land.astype(np.int64)
        y_disp   = np.ma.masked_where(
            ~mask | (y_grid < 0),
            np.where(y_grid >= 0, y_grid, 0).astype(float),
        )

        # ── Row 0: Ground Truth ──────────────────────────────────────────────
        ax_gt = axes[0, col]
        ax_gt.imshow(y_disp, cmap=cmap_cls, norm=norm_cls, **imshow_kw)
        _style_ax(ax_gt,
                  title=f"Lead={lead}  GT → {times_int[target_t]}",
                  lead_color=lc, border_side="top")
        if col == 0:
            ax_gt.legend(handles=legend_patches, loc="lower left",
                         fontsize=7, framealpha=0.85, edgecolor="#ccc")

        # ── Model inference ──────────────────────────────────────────────────
        x_arr  = build_input(
            data, t, lead,
            persist_decay=persist_decay_by_lead[lead],
            cfg=cfg,
            regional_context=args.regional_context,
            cascade_input=casc_input_by_lead[lead],
            motion_features=args.motion_features,
            per_timestep_context=args.per_timestep_context,
        )
        x_tens = torch.from_numpy(x_arr[np.newaxis]).to(device)

        model, _ = load_model(
            ckpts[lead], lead, no_persist, device,
            regional_context=args.regional_context,
            cascade_input_file=casc_file_by_lead[lead],
            cascade_drop_prob=args.cascade_drop_prob,
            motion_features=args.motion_features,
            per_timestep_context=args.per_timestep_context,
        )
        with torch.no_grad():
            out   = model(x_tens)
            probs = F.softmax(out["logits"], dim=1).squeeze(0).cpu().numpy()
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        p_sev    = probs[0]
        pred_cls = np.argmax(probs, axis=0)

        # ── Row 1: Predicted Class ───────────────────────────────────────────
        pred_disp = np.ma.masked_where(
            ~mask | (y_grid < 0),
            np.where(mask, pred_cls, 0).astype(float),
        )
        acc, sev_rec, n_sev = pixel_metrics(y_grid, pred_cls,
                                            mask & (y_grid >= 0))
        sev_str = f"{sev_rec:.0%}" if not math.isnan(sev_rec) else "—"

        ax_pred = axes[1, col]
        ax_pred.imshow(pred_disp, cmap=cmap_cls, norm=norm_cls, **imshow_kw)
        _style_ax(ax_pred,
                  title=f"Acc={acc:.0%}  SEV-rec={sev_str}  (n_sev={n_sev})",
                  lead_color=lc, border_side="top")

        # ── Row 2: P(SEV) heatmap ────────────────────────────────────────────
        p_sev_vis = np.ma.masked_where(~mask, p_sev)
        ax_psev   = axes[2, col]
        im2 = ax_psev.imshow(p_sev_vis, cmap=PSEV_CMAP, vmin=0, vmax=0.4, **imshow_kw)
        _style_ax(ax_psev,
                  title=f"mean P(SEV)={p_sev[mask].mean():.3f}",
                  lead_color=lc, border_side="top")
        cb = plt.colorbar(im2, ax=ax_psev, fraction=0.04, pad=0.03)
        cb.ax.tick_params(labelsize=7)
        cb.set_label("P(SEV)", fontsize=7)

    plt.tight_layout(rect=[0.04, 0, 1, 0.97])
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    plt.savefig(args.out, dpi=140, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"Saved → {args.out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# train_multiseed.py

"""
5-seed training and evaluation for drought4cast.

Runs the full train → test-evaluate cycle N times with different seeds,
then reports mean ± std for all metrics.

Usage:
    python train_multiseed.py [--lead {1,2,3}] [--seeds 42 43 44 45 46]
                              [--device cuda|cpu] [--no_amp]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import CRISPConfig
from training.utils import seed_everything
from data.dataset import load_data
from models.drought_mamba import DroughtMamba
from models.drought_mamba_aspp import DroughtMambaASPP
from training.trainer import Trainer
from training.metrics import compute_all_metrics
from data.calibration import fit_temperature, apply_temperature
from data.threshold import fit_sev_threshold


def _build_model(backbone: str, cfg: CRISPConfig):
    if backbone == "mamba_patch":
        return DroughtMamba(cfg)
    if backbone == "mamba_single":
        cfg.patch_spatial = False
        return DroughtMamba(cfg)
    if backbone == "mamba_dual":
        cfg.patch_spatial = False
        cfg.dual_stream = True
        cfg.spatial_mamba = False
        return DroughtMamba(cfg)
    if backbone == "mamba_aspp":
        cfg.patch_spatial = False
        cfg.dual_stream = True
        cfg.spatial_mamba = False
        return DroughtMambaASPP(cfg)
    if backbone == "mamba_spatial":
        cfg.patch_spatial = False
        cfg.dual_stream = False
        cfg.spatial_mamba = True
        return DroughtMamba(cfg)
    if backbone == "mamba_full":
        cfg.patch_spatial = False
        cfg.dual_stream = True
        cfg.spatial_mamba = True
        return DroughtMamba(cfg)
    raise ValueError(f"Unknown backbone: {backbone}")


def run_one_seed(seed: int, cfg: CRISPConfig, backbone: str = "convgru",
                 warmstart_ckpt: str | None = None,
                 exp_tag: str = "") -> dict:
    """
    Train and evaluate one seed.
    Returns dict with raw metrics, calibrated metrics, and fitted temperature T.
    """
    seed_everything(seed)

    lead = cfg.lead
    tag  = f"_{exp_tag}" if exp_tag else ""
    if lead > 1:
        cfg.checkpoint_dir = os.path.join("checkpoints", f"{backbone}_lead{lead}{tag}_seed_{seed}")
        cfg.log_dir        = os.path.join("logs",        f"{backbone}_lead{lead}{tag}_seed_{seed}")
    else:
        cfg.checkpoint_dir = os.path.join("checkpoints", f"{backbone}{tag}_seed_{seed}")
        cfg.log_dir        = os.path.join("logs",        f"{backbone}{tag}_seed_{seed}")

    device = torch.device(cfg.device)
    data   = load_data(cfg)
    model  = _build_model(backbone, cfg)

    if warmstart_ckpt:
        ckpt_ws = torch.load(warmstart_ckpt, map_location=device, weights_only=False)
        missing, unexpected = model.load_state_dict(ckpt_ws["model_state"], strict=False)
        print(f"  Warm-start from {warmstart_ckpt}  "
              f"(missing={len(missing)}, unexpected={len(unexpected)})")

    trainer = Trainer(model, cfg, data["train_loader"], data["val_loader"])
    trainer.train()
    trainer.load_best()

    # -- Raw test metrics (no temperature scaling) --------------------------
    raw_metrics = trainer.evaluate(data["test_loader"])
    raw_core = {k: v for k, v in raw_metrics.items() if not k.startswith("loss_")}

    # -- Temperature scaling: fit scalar T on val NLL, apply to test ----------
    T = fit_temperature(trainer.model, data["val_loader"], device)
    print(f"  Temperature  T={T:.4f}")

    # Persist T in checkpoint so generate_predictions.py can recover it
    ckpt_path = os.path.join(cfg.checkpoint_dir, "best_model.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt["temperature"] = round(float(T), 6)
    torch.save(ckpt, ckpt_path)

    # -- Collect calibrated val logits for threshold fitting ------------------
    trainer.model.eval()
    val_logits_list, val_targets_list = [], []
    with torch.no_grad():
        for batch in data["val_loader"]:
            x, y = batch[0], batch[1]
            x = x.to(device, non_blocking=True)
            out = trainer.model(x)
            scaled = apply_temperature(out["logits"], T)
            val_logits_list.append(scaled.cpu())
            val_targets_list.append(y.cpu())
    val_logits_cal  = torch.cat(val_logits_list,  dim=0)
    val_targets_cat = torch.cat(val_targets_list, dim=0)

    # -- SEV threshold: fit on calibrated val, maximises val F1_SEV ----------
    thr = fit_sev_threshold(val_logits_cal, val_targets_cat)
    print(f"  SEV threshold = {thr:.4f}")

    # -- Collect calibrated test logits ---------------------------------------
    test_logits_list, test_targets_list = [], []
    with torch.no_grad():
        for batch in data["test_loader"]:
            x, y = batch[0], batch[1]
            x = x.to(device, non_blocking=True)
            out = trainer.model(x)
            scaled = apply_temperature(out["logits"], T)
            test_logits_list.append(scaled.cpu())
            test_targets_list.append(y.cpu())

    logits_cat  = torch.cat(test_logits_list,  dim=0)
    targets_cat = torch.cat(test_targets_list, dim=0)

    # Calibrated metrics without threshold (CRPSS baseline, T-scaled only)
    cal_metrics_no_thr = compute_all_metrics(logits_cat, targets_cat)
    # Calibrated metrics with threshold (deterministic metrics improved)
    cal_metrics        = compute_all_metrics(logits_cat, targets_cat, sev_threshold=thr)
    # CRPSS is identical in both; use the thresholded version as the main result
    # but keep no-threshold CRPSS to confirm it's unchanged
    cal_metrics["crpss_no_thr"] = cal_metrics_no_thr["crpss"]

    return {
        "raw":           raw_core,
        "calibrated":    cal_metrics,
        "temperature":   round(T, 4),
        "sev_threshold": round(thr, 4),
    }


def _agg_section(metric_dicts: list[dict]) -> dict:
    """Aggregate a list of {metric: value} dicts into mean/std/min/max."""
    keys = list(metric_dicts[0].keys())
    out  = {}
    for k in keys:
        vals = [r[k] for r in metric_dicts if r.get(k) is not None and r[k] == r[k]]
        if vals:
            out[k] = {
                "mean":   round(float(np.mean(vals)), 4),
                "std":    round(float(np.std(vals)),  4),
                "min":    round(float(np.min(vals)),  4),
                "max":    round(float(np.max(vals)),  4),
                "values": [round(v, 4) for v in vals],
            }
    return out


def aggregate(per_seed: list[dict], seeds: list[int]) -> dict:
    T_vals   = [r["temperature"] for r in per_seed]
    thr_vals = [round(r["sev_threshold"], 4) for r in per_seed]

    return {
        "n_seeds":    len(seeds),
        "seeds":      seeds,
        "raw":        _agg_section([r["raw"]        for r in per_seed]),
        "calibrated": _agg_section([r["calibrated"] for r in per_seed]),
        "temperature": {
            "values": T_vals,
            "mean":   round(float(np.mean(T_vals)), 4),
            "std":    round(float(np.std(T_vals)),  4),
        },
        "sev_threshold": {
            "values": thr_vals,
            "mean":   round(float(np.mean(thr_vals)), 4),
            "std":    round(float(np.std(thr_vals)),  4),
        },
    }


def print_summary(agg: dict, elapsed_min: float):
    order = ["hss", "macro_f1", "f1_sev", "recall_sev", "crpss"]
    print("\n" + "=" * 65)
    print(f"  MULTI-SEED SUMMARY  "
          f"({agg['n_seeds']} seeds: {agg['seeds']})  {elapsed_min:.1f} min")
    Tc  = agg["temperature"]
    thr = agg["sev_threshold"]
    print(f"  Temperature T: {Tc['mean']:.3f} ± {Tc['std']:.3f}  (values: {Tc['values']})")
    print(f"  SEV threshold: {thr['mean']:.4f} ± {thr['std']:.4f}  (values: {thr['values']})")
    print("=" * 65)

    for section in ("raw", "calibrated"):
        label = "Raw (no calibration)" if section == "raw" else "Calibrated (scalar T + SEV threshold)"
        print(f"\n  {label}:")
        for k in order:
            if k in agg[section]:
                v = agg[section][k]
                print(f"    {k:<14} {v['mean']:.4f} ± {v['std']:.4f}"
                      f"  [{v['min']:.4f}, {v['max']:.4f}]")
    print("=" * 65)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", type=str, default="mamba_dual",
                        choices=["mamba_dual", "mamba_single", "mamba_patch",
                                 "mamba_spatial", "mamba_full", "mamba_aspp"],
                        help="Temporal backbone (default: mamba_dual)")
    parser.add_argument("--lead",    type=int, default=1, choices=[1, 2, 3])
    parser.add_argument("--seeds",   type=int, nargs="+",
                        default=[42, 43, 44, 45, 46])
    parser.add_argument("--device",  type=str, default=None)
    parser.add_argument("--no_amp",  action="store_true")
    parser.add_argument("--no_oversample", action="store_true")
    parser.add_argument("--npz_path", type=str, default=None)
    parser.add_argument("--use_climatology", action="store_true",
                        help="Append per-pixel train-period SEV freq as 32nd input channel")
    parser.add_argument("--warmstart_ckpt", type=str, default=None,
                        help="Load weights from this checkpoint before training "
                             "(strict=False; used to warm-start leads 2/3 from lead=1)")
    parser.add_argument("--seq_len", type=int, default=None,
                        help="Override cfg.seq_len (default 6). E.g. 9 for lead=2, 12 for lead=3")
    parser.add_argument("--patience", type=int, default=None,
                        help="Override early-stopping patience (default 20)")
    parser.add_argument("--no_persist", action="store_true",
                        help="Disable persist_branch (force Mamba to learn dynamics)")
    parser.add_argument("--onset_boost", type=float, default=0.0,
                        help="Extra loss weight for onset pixels (current=notSEV, target=SEV). "
                             "0=disabled. Try 5.0 for leads 2/3.")
    parser.add_argument("--exp_tag", type=str, default="",
                        help="Short tag appended to checkpoint/log dir to avoid collisions "
                             "when running parallel experiments (e.g. 'onset1' 'seq9' 'nopersist')")
    parser.add_argument("--composite_ckpt", action="store_true",
                        help="Checkpoint metric: 0.5*HSS + 0.5*f1_sev instead of HSS only")
    parser.add_argument("--swa", action="store_true",
                        help="Stochastic Weight Averaging: train a fixed budget (--swa_epochs, "
                             "no early stopping) and save the average of the last --swa_k epoch "
                             "weights as best_model.pt. Fixes the val_HSS selection bug "
                             "(anti-correlated with test CRPSS). Valid: GroupNorm, no BatchNorm.")
    parser.add_argument("--swa_epochs", type=int, default=45,
                        help="Fixed epoch budget when --swa (default 45, aligned to cosine restart).")
    parser.add_argument("--swa_k", type=int, default=10,
                        help="Number of trailing low-LR epochs to average for SWA (default 10).")
    parser.add_argument("--focal_weight_sev", type=float, default=None,
                        help="Override focal loss SEV class weight (default 2.0)")
    parser.add_argument("--ordinal_lambda", type=float, default=None,
                        help="Override ordinal loss weight (default 1.5)")
    parser.add_argument("--mamba_d_state", type=int, default=None,
                        help="Override Mamba SSM hidden state dim (default 16)")
    parser.add_argument("--drought_oversample_factor", type=float, default=None,
                        help="Override drought oversampling factor (default 3.0)")
    parser.add_argument("--persist_decay", type=float, default=None,
                        help="Scale channels 13-16 (drought state+SMP) by this factor "
                             "[0,1] at train+test. 0.0=fully removed, 1.0=unchanged. "
                             "Fixes spatial flatness at leads 2/3.")
    parser.add_argument("--regional_context", action="store_true",
                        help="Fix B: append 12 regional-context channels (3-scale pooled "
                             "drought state + gradients + ΔSMP). Sets in_channels += 12.")
    parser.add_argument("--tversky_lambda", type=float, default=None,
                        help="Fix C: Tversky spatial loss weight. "
                             "total_loss += tversky_lambda*(1-Tversky(α=0.7,β=0.3)). "
                             "0.0=disabled (default).")
    parser.add_argument("--cascade_input_file", type=str, default=None,
                        help="Fix D: path to NPZ with train/val/test_probs (N,3,H,W). "
                             "Lead=1 P(SEV/MOD/ND) maps used as 3 extra input channels. "
                             "Sets in_channels += 3.")
    parser.add_argument("--cascade_drop_prob", type=float, default=None,
                        help="Training dropout probability for cascade input channels "
                             "(default 0.3). Set to 0 to disable dropout.")
    # STX fixes (spatiotemporal evolution)
    parser.add_argument("--pre_temporal_spatial", action="store_true",
                        help="STX Fix 1: add 3×3 DWSep conv at each timestep BEFORE "
                             "temporal Mamba so the Mamba sees cross-pixel neighbourhood "
                             "context during temporal processing (~1,888 extra params).")
    parser.add_argument("--learned_persist_scale", action="store_true",
                        help="STX Fix 2: learnable scalar gate on persist_proj output. "
                             "Each per-lead model learns its own persist weighting. "
                             "L2/L3 models converge to lower values, breaking echo.")
    parser.add_argument("--motion_features", action="store_true",
                        help="STX Fix 3: append 3 motion channels (SMP velocity Δ3-step, "
                             "N-S gradient, E-W gradient of SMP). Encodes WHERE drought "
                             "is expanding — direct signal for new-onset prediction. "
                             "Sets in_channels += 3.")
    parser.add_argument("--per_timestep_context", action="store_true",
                        help="Tier 1: append 10 channels that VARY across all T=6 timesteps "
                             "(9 multi-scale drought neighborhood pools + SMP velocity at each t). "
                             "Gives Mamba per-timestep spatial context to learn drought spread "
                             "over time — core fix for spatiotemporal evolution. Sets in_channels += 10.")
    parser.add_argument("--pre_spatial_mamba", action="store_true",
                        help="Apply full bidirectional Hilbert spatial Mamba scan at each timestep "
                             "BEFORE temporal Mamba. Gives temporal Mamba globally spatially-aware "
                             "features so it can learn cross-pixel evolution (drought spreading from "
                             "A to B). ~10K extra params. Core fix for wrong-location predictions.")
    parser.add_argument("--sts_mamba", action="store_true",
                        help="Full Spatial-Temporal-Spatial pipeline: 4-direction axial spatial "
                             "Mamba (row fwd/bwd + col fwd/bwd) applied BOTH before temporal Mamba "
                             "(each timestep) AND after. Each pixel sees its full row AND column. "
                             "Best spatial coverage for geographic drought propagation. ~40K extra params.")
    parser.add_argument("--mamba_layers", type=int, default=None,
                        help="Number of stacked temporal Mamba blocks (default 1). "
                             "Uses BiTemporalMambaBlock when >1.")
    parser.add_argument("--bidirectional_temporal", action="store_true",
                        help="Bidirectional temporal Mamba: scan the T=6 window in both "
                             "forward and reverse directions, summing outputs. No causal "
                             "constraint — full window always available. Uses BiTemporalMambaBlock.")
    parser.add_argument("--physics_prior_file", type=str, default=None,
                        help="Path to NPZ with prior_lead{1,2,3} keys (492, 129, 135). "
                             "Adds 1 physics prior channel (ENSO/IOD/PDO → P(SEV)). "
                             "Generated by: python scripts/compute_physics_prior.py. "
                             "Sets in_channels += 1 automatically.")
    args = parser.parse_args()

    timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_dir = os.path.join(
        "logs", f"train_multiseed_{args.backbone}_lead{args.lead}_{timestamp}"
    )
    os.makedirs(summary_dir, exist_ok=True)

    print("=" * 65)
    print(f"  drought4cast multi-seed  |  backbone={args.backbone}  "
          f"lead={args.lead}  seeds={args.seeds}")
    print("=" * 65)

    per_seed_results = []
    failed_seeds     = []
    t0               = time.time()

    for seed in args.seeds:
        print(f"\n{'─'*65}")
        print(f"  SEED {seed}  ({args.seeds.index(seed)+1}/{len(args.seeds)})")
        print(f"{'─'*65}")

        cfg = CRISPConfig()
        cfg.lead = args.lead
        if args.device:        cfg.device           = args.device
        if args.no_amp:        cfg.use_amp          = False
        if args.no_oversample: cfg.oversample_drought = False
        if args.npz_path:      cfg.npz_path         = args.npz_path
        if args.use_climatology:
            cfg.use_climatology = True
            cfg.in_channels     = 32
        if args.seq_len:       cfg.seq_len          = args.seq_len
        if args.patience:      cfg.patience         = args.patience
        if args.no_persist:    cfg.persist_branch   = False
        if args.onset_boost > 0.0:
            cfg.onset_boost_weight = args.onset_boost
        if args.composite_ckpt:                      cfg.composite_ckpt           = True
        if args.swa:
            cfg.swa        = True
            cfg.swa_k      = args.swa_k
            cfg.max_epochs = args.swa_epochs   # fixed budget; trainer skips early stopping
        if args.focal_weight_sev is not None:        cfg.focal_weight_sev         = args.focal_weight_sev
        if args.ordinal_lambda is not None:          cfg.ordinal_lambda           = args.ordinal_lambda
        if args.mamba_d_state is not None:           cfg.mamba_d_state            = args.mamba_d_state
        if args.drought_oversample_factor is not None: cfg.drought_oversample_factor = args.drought_oversample_factor
        if args.persist_decay is not None:             cfg.persist_decay             = args.persist_decay
        if args.regional_context:
            cfg.regional_context = True
            cfg.in_channels += 12
        if args.tversky_lambda is not None:            cfg.tversky_lambda            = args.tversky_lambda
        if args.cascade_input_file is not None:
            cfg.cascade_input_file = args.cascade_input_file
            cfg.in_channels += 3
        if args.cascade_drop_prob is not None:         cfg.cascade_drop_prob         = args.cascade_drop_prob
        if args.pre_temporal_spatial:
            cfg.pre_temporal_spatial = True
        if args.learned_persist_scale:
            cfg.learned_persist_scale = True
        if args.motion_features:
            cfg.motion_features = True
            cfg.in_channels += 3
        if args.per_timestep_context:
            cfg.per_timestep_context = True
            cfg.in_channels += 10
        if args.pre_spatial_mamba:
            cfg.pre_spatial_mamba = True
        if args.sts_mamba:
            cfg.sts_mamba = True
        if args.mamba_layers is not None:
            cfg.mamba_layers = args.mamba_layers
        if args.bidirectional_temporal:
            cfg.bidirectional_temporal = True
        if args.physics_prior_file is not None:
            cfg.physics_prior_file = args.physics_prior_file
            cfg.in_channels += 1

        try:
            result = run_one_seed(seed, cfg, backbone=args.backbone,
                                  warmstart_ckpt=args.warmstart_ckpt,
                                  exp_tag=args.exp_tag)
            result["seed"] = seed          # tag it here so aggregation can read it
            per_seed_results.append(result)
            raw = result["raw"]
            cal = result["calibrated"]
            print(f"  Seed {seed}"
                  f"  T={result['temperature']:.3f}"
                  f"  thr={result['sev_threshold']:.3f}"
                  f"  raw_hss={raw.get('hss', float('nan')):.4f}"
                  f"  cal_crpss={cal.get('crpss', float('nan')):.4f}"
                  f"  cal_f1_sev={cal.get('f1_sev', float('nan')):.4f}")
        except Exception as e:
            print(f"  SEED {seed} FAILED: {e}")
            failed_seeds.append(seed)

    elapsed_min = (time.time() - t0) / 60.0

    if not per_seed_results:
        print("\nAll seeds failed — nothing to aggregate.")
        sys.exit(1)

    good_seeds = [r["seed"] for r in per_seed_results]
    agg = aggregate(per_seed_results, good_seeds)

    # Save full summary
    summary = {
        "lead":            args.lead,
        "seeds_requested": args.seeds,
        "seeds_completed": good_seeds,
        "failed_seeds":    failed_seeds,
        "total_time_min":  round(elapsed_min, 1),
        "per_seed":        per_seed_results,
        "aggregated":      agg,
    }
    summary_path = os.path.join(summary_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    if failed_seeds:
        print(f"\n  WARNING: failed seeds = {failed_seeds}")
    print(f"  Summary → {summary_path}")

    print_summary(agg, elapsed_min)


if __name__ == "__main__":
    main()

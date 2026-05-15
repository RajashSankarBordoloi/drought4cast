#!/usr/bin/env python3
# multiseed_train.py

"""
5-seed training and evaluation for droughtmamba2.0.

Runs the full train → test-evaluate cycle N times with different seeds,
then reports mean ± std for all metrics.

Usage:
    python multiseed_train.py [--lead {1,2,3}] [--seeds 42 43 44 45 46]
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
from utils.reproducibility import seed_everything
from utils.dataset import load_data
from models.crisp_st_model import CRISPSTDroughtNet
from models.mamba_drought_net import MambaDroughtNet
from models.v2_drought_net import DroughtNetV2
from training.trainer import Trainer
from training.metrics import compute_all_metrics
from utils.temperature_scaling import fit_temperature, apply_temperature
from utils.threshold_opt import fit_sev_threshold


def _build_model(backbone: str, cfg: CRISPConfig):
    if backbone == "mamba":
        return MambaDroughtNet(cfg)
    if backbone == "v2":
        return DroughtNetV2(cfg)
    if backbone == "v2_no_patch":
        cfg.use_patch_transformer = False
        return DroughtNetV2(cfg)
    if backbone == "v3_temporal":
        cfg.use_patch_transformer = False
        cfg.use_two_stream = True
        cfg.use_hilbert_spatial = False
        return DroughtNetV2(cfg)
    if backbone == "v3_spatial":
        cfg.use_patch_transformer = False
        cfg.use_two_stream = False
        cfg.use_hilbert_spatial = True
        return DroughtNetV2(cfg)
    if backbone == "v3_full":
        cfg.use_patch_transformer = False
        cfg.use_two_stream = True
        cfg.use_hilbert_spatial = True
        return DroughtNetV2(cfg)
    return CRISPSTDroughtNet(cfg)


def run_one_seed(seed: int, cfg: CRISPConfig, backbone: str = "convgru") -> dict:
    """
    Train and evaluate one seed.
    Returns dict with raw metrics, calibrated metrics, and fitted temperature T.
    """
    seed_everything(seed)

    lead = cfg.lead
    if lead > 1:
        cfg.checkpoint_dir = os.path.join("checkpoints", f"{backbone}_lead{lead}_seed_{seed}")
        cfg.log_dir        = os.path.join("logs",        f"{backbone}_lead{lead}_seed_{seed}")
    else:
        cfg.checkpoint_dir = os.path.join("checkpoints", f"{backbone}_seed_{seed}")
        cfg.log_dir        = os.path.join("logs",        f"{backbone}_seed_{seed}")

    device = torch.device(cfg.device)
    data   = load_data(cfg)
    model  = _build_model(backbone, cfg)

    trainer = Trainer(model, cfg, data["train_loader"], data["val_loader"])
    trainer.train()
    trainer.load_best()

    # -- Raw test metrics (no temperature scaling) --------------------------
    raw_metrics = trainer.evaluate(data["test_loader"])
    raw_core = {k: v for k, v in raw_metrics.items() if not k.startswith("loss_")}

    # -- Temperature scaling: fit scalar T on val NLL, apply to test ----------
    T = fit_temperature(trainer.model, data["val_loader"], device)
    print(f"  Temperature  T={T:.4f}")

    # -- Collect calibrated val logits for threshold fitting ------------------
    trainer.model.eval()
    val_logits_list, val_targets_list = [], []
    with torch.no_grad():
        for x, y in data["val_loader"]:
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
        for x, y in data["test_loader"]:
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
    parser.add_argument("--backbone", type=str, default="convgru",
                        choices=["convgru", "mamba", "v2", "v2_no_patch",
                                 "v3_temporal", "v3_spatial", "v3_full"],
                        help="Temporal backbone (default: convgru)")
    parser.add_argument("--lead",    type=int, default=1, choices=[1, 2, 3])
    parser.add_argument("--seeds",   type=int, nargs="+",
                        default=[42, 43, 44, 45, 46])
    parser.add_argument("--device",  type=str, default=None)
    parser.add_argument("--no_amp",  action="store_true")
    parser.add_argument("--no_oversample", action="store_true")
    parser.add_argument("--npz_path", type=str, default=None)
    args = parser.parse_args()

    timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_dir = os.path.join(
        "logs", f"multiseed_{args.backbone}_lead{args.lead}_{timestamp}"
    )
    os.makedirs(summary_dir, exist_ok=True)

    print("=" * 65)
    print(f"  droughtmamba2.0 multi-seed  |  backbone={args.backbone}  "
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
        if args.device:      cfg.device      = args.device
        if args.no_amp:      cfg.use_amp     = False
        if args.no_oversample: cfg.oversample_drought = False
        if args.npz_path:    cfg.npz_path    = args.npz_path

        try:
            result = run_one_seed(seed, cfg, backbone=args.backbone)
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

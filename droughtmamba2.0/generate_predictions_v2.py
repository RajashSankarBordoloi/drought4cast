#!/usr/bin/env python3
# generate_predictions_v2.py
"""
Generate ensemble predictions from the 5 trained DroughtNetV2 checkpoints.

Runs inference on the test split, applies per-seed temperature scaling
(fitted during multiseed_train.py), averages calibrated softmax probabilities
across 5 seeds, and saves predictions_v2.npz.

Per-seed temperatures from job 47010 (multiseed_v2_lead1_20260423_100207):
  seed 42: T=0.5475  seed 43: T=0.4977  seed 44: T=0.4977
  seed 45: T=0.4977  seed 46: T=0.5226

Usage:
    ./gpu_run.sh python generate_predictions_v2.py [--lead 1]
    # Output: predictions_v2.npz

predictions_v2.npz arrays:
    probs_sev    (N, H, W)  float32  ensemble P(SEV) after per-seed T scaling
    probs_mod    (N, H, W)  float32  ensemble P(MOD)
    probs_nd     (N, H, W)  float32  ensemble P(ND)
    pred_class   (N, H, W)  int8     argmax of ensemble probs (0=SEV,1=MOD,2=ND)
    true_class   (N, H, W)  int8     ground truth class (-1=ocean)
    smp_target   (N, H, W)  float32  continuous SMP percentile of target month
    mask         (H, W)     bool     land pixel mask
    target_dates (N,)       object   strings like "Jul 2018"
    input_ranges (N,)       object   strings like "Jan 2018 – Jun 2018"
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import CRISPConfig
from models.v2_drought_net import DroughtNetV2
from utils.dataset import DroughtDataset
from utils.temperature_scaling import apply_temperature


MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# Per-seed temperatures from multiseed_v2_lead1_20260423_100207/summary.json
SEED_TEMPERATURES = {
    42: 0.5475,
    43: 0.4977,
    44: 0.4977,
    45: 0.4977,
    46: 0.5226,
}


def yyyymm_to_str(yyyymm: int) -> str:
    """201607 → 'Jul 2016'"""
    yr = yyyymm // 100
    mo = yyyymm % 100
    return f"{MONTH_NAMES[mo - 1]} {yr}"


def load_v2_model(ckpt_path: str, cfg: CRISPConfig,
                  device: torch.device) -> DroughtNetV2:
    model = DroughtNetV2(cfg).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    epoch = ckpt.get("epoch", "?")
    score = ckpt.get("best_score", float("nan"))
    print(f"    Loaded epoch {epoch}  val_HSS={score:.4f}")
    return model


@torch.no_grad()
def run_inference(model: DroughtNetV2, loader,
                  device: torch.device, T: float) -> np.ndarray:
    """
    Run model on loader, return calibrated softmax probs (N, 3, H, W) float32.
    Applies scalar temperature T before softmax.
    """
    all_probs = []
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        out = model(x)
        logits = out["logits"]                          # (B, 3, H, W)
        calibrated = apply_temperature(logits, T)       # (B, 3, H, W)
        probs = F.softmax(calibrated, dim=1)            # (B, 3, H, W)
        all_probs.append(probs.cpu().float().numpy())
    return np.concatenate(all_probs, axis=0)            # (N, 3, H, W)


def resolve_npz_path(cfg: CRISPConfig) -> str:
    path = cfg.npz_path
    if not os.path.isabs(path):
        base = os.path.dirname(os.path.abspath(__file__))
        path = os.path.normpath(os.path.join(base, path))
    if not os.path.exists(path):
        raise FileNotFoundError(f"NPZ not found: {path}")
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lead",   type=int, default=1)
    parser.add_argument("--output", default="predictions_v2.npz")
    parser.add_argument("--seeds",  nargs="+", type=int,
                        default=[42, 43, 44, 45, 46])
    args = parser.parse_args()

    cfg = CRISPConfig()
    cfg.lead = args.lead
    device = torch.device(cfg.device)

    print(f"Device : {device}")
    print(f"Lead   : {cfg.lead}")
    print(f"Seeds  : {args.seeds}")

    npz_path = resolve_npz_path(cfg)

    # ── Build test DataLoader (no shuffling, no augmentation) ────────────────
    test_ds = DroughtDataset(npz_path, cfg, "test")
    test_loader = torch.utils.data.DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(cfg.pin_memory and device.type == "cuda"),
        drop_last=False,
    )
    N = len(test_ds)
    print(f"Test samples: {N}")

    # ── Ensemble inference: accumulate calibrated probs ──────────────────────
    ensemble_probs = None   # (N, 3, H, W) float64 accumulator
    n_loaded = 0

    for seed in args.seeds:
        ckpt_path = os.path.join("checkpoints", f"v2_seed_{seed}", "best_model.pt")
        if not os.path.exists(ckpt_path):
            print(f"  WARNING: checkpoint not found: {ckpt_path} — skipping seed {seed}")
            continue

        T = SEED_TEMPERATURES.get(seed, 0.513)
        print(f"  Seed {seed}  T={T:.4f}  ckpt={ckpt_path}")

        model = load_v2_model(ckpt_path, cfg, device)
        probs = run_inference(model, test_loader, device, T)   # (N, 3, H, W)

        if ensemble_probs is None:
            ensemble_probs = probs.astype(np.float64)
        else:
            ensemble_probs += probs.astype(np.float64)
        n_loaded += 1

        # Free GPU memory between seeds
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        print(f"    P(SEV) mean={probs[:, 0].mean():.4f}  "
              f"P(MOD) mean={probs[:, 1].mean():.4f}  "
              f"P(ND)  mean={probs[:, 2].mean():.4f}")

    if n_loaded == 0:
        raise RuntimeError("No checkpoints found — cannot generate predictions.")

    ensemble_probs = (ensemble_probs / n_loaded).astype(np.float32)   # (N, 3, H, W)
    print(f"\nEnsemble averaged over {n_loaded} seeds")
    print(f"  P(SEV) mean={ensemble_probs[:, 0].mean():.4f}  "
          f"P(ND)  mean={ensemble_probs[:, 2].mean():.4f}")

    # ── Collect ground truth and metadata from NPZ directly ──────────────────
    raw = np.load(npz_path, allow_pickle=False)
    times_int = raw["times_int"]                        # (T,)  YYYYMM
    mask      = raw["mask_refined"].astype(bool)        # (H, W)
    SMP_all   = raw["SMP"].astype(np.float32)          # (T, N_pix)
    y_all     = raw["y"].astype(np.int8)               # (T, N_pix)

    H, W = mask.shape
    vr, vc = np.where(mask)
    lead   = cfg.lead

    true_class  = np.full((N, H, W), -1, dtype=np.int8)
    smp_target  = np.zeros((N, H, W), dtype=np.float32)
    target_dates = []
    input_ranges = []

    for i, t in enumerate(test_ds.valid_t):
        t   = int(t)
        tgt = t + lead

        # Ground truth class → grid
        true_class[i, vr, vc] = y_all[tgt].astype(np.int8)

        # Continuous SMP → grid (land pixels only; ocean stays 0)
        smp_target[i, vr, vc] = SMP_all[tgt]

        # Date strings
        target_dates.append(yyyymm_to_str(int(times_int[tgt])))

        t0 = t - cfg.seq_len + 1
        input_ranges.append(
            f"{yyyymm_to_str(int(times_int[t0]))} – "
            f"{yyyymm_to_str(int(times_int[t]))}"
        )

    pred_class = np.argmax(ensemble_probs, axis=1).astype(np.int8)   # (N, H, W)

    # ── Save ─────────────────────────────────────────────────────────────────
    np.savez(
        args.output,
        probs_sev    = ensemble_probs[:, 0],                  # (N, H, W)
        probs_mod    = ensemble_probs[:, 1],
        probs_nd     = ensemble_probs[:, 2],
        pred_class   = pred_class,                             # (N, H, W)
        true_class   = true_class,                             # (N, H, W)
        smp_target   = smp_target,                             # (N, H, W)
        mask         = mask,                                   # (H, W)
        target_dates = np.array(target_dates, dtype=object),
        input_ranges = np.array(input_ranges, dtype=object),
    )

    print(f"\nSaved: {args.output}")
    print(f"  N={N}  H={H}  W={W}")
    print(f"  Date range: {target_dates[0]} … {target_dates[-1]}")
    print(f"  True SEV pixels (land): "
          f"{(true_class[mask.reshape(1, H, W).repeat(N, axis=0)] == 0).mean():.3f}")


if __name__ == "__main__":
    main()

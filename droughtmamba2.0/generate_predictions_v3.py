#!/usr/bin/env python3
# generate_predictions_v3.py
"""
Generate single-seed predictions for any v3 backbone + lead combo.

Checkpoint mapping:
  v3_temporal lead=1  →  checkpoints/v3_temporal_seed_42/best_model.pt
  v3_temporal lead=2  →  checkpoints/v3_temporal_lead2/best_model.pt
  v3_temporal lead=3  →  checkpoints/v3_temporal_lead3/best_model.pt
  v3_full     lead=1  →  checkpoints/v3_full_lead1/best_model.pt
  v3_full     lead=2  →  checkpoints/v3_full_lead2/best_model.pt
  v3_full     lead=3  →  checkpoints/v3_full_lead3/best_model.pt

Usage:
    ./gpu_run.sh python generate_predictions_v3.py --backbone v3_temporal --lead 1
    # Output: predictions_v3_temporal_lead1.npz

Output arrays (same format as predictions_v2.npz, plus valid_t for alignment):
    probs_sev    (N, H, W)  float32  P(SEV) raw softmax
    probs_mod    (N, H, W)  float32  P(MOD)
    probs_nd     (N, H, W)  float32  P(ND)
    pred_class   (N, H, W)  int8     argmax (0=SEV, 1=MOD, 2=ND)
    true_class   (N, H, W)  int8     ground truth (-1=ocean)
    smp_target   (N, H, W)  float32  continuous SMP percentile
    mask         (H, W)     bool     land pixel mask
    valid_t      (N,)       int64    last input timestep index (for cross-lead alignment)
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


MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

CKPT_MAP = {
    ("v3_temporal", 1): "checkpoints/v3_temporal_seed_42/best_model.pt",
    ("v3_temporal", 2): "checkpoints/v3_temporal_lead2/best_model.pt",
    ("v3_temporal", 3): "checkpoints/v3_temporal_lead3/best_model.pt",
    ("v3_full",     1): "checkpoints/v3_full_lead1/best_model.pt",
    ("v3_full",     2): "checkpoints/v3_full_lead2/best_model.pt",
    ("v3_full",     3): "checkpoints/v3_full_lead3/best_model.pt",
}


def yyyymm_to_str(yyyymm: int) -> str:
    yr, mo = yyyymm // 100, yyyymm % 100
    return f"{MONTH_NAMES[mo - 1]} {yr}"


def build_cfg(backbone: str, lead: int) -> CRISPConfig:
    cfg = CRISPConfig()
    cfg.lead = lead
    cfg.use_patch_transformer = False
    if backbone == "v3_temporal":
        cfg.use_two_stream = True
        cfg.use_hilbert_spatial = False
    elif backbone == "v3_full":
        cfg.use_two_stream = True
        cfg.use_hilbert_spatial = True
    else:
        raise ValueError(f"Unknown backbone: {backbone}")
    return cfg


def resolve_npz(cfg: CRISPConfig) -> str:
    path = cfg.npz_path
    if not os.path.isabs(path):
        base = os.path.dirname(os.path.abspath(__file__))
        path = os.path.normpath(os.path.join(base, path))
    if not os.path.exists(path):
        raise FileNotFoundError(f"NPZ not found: {path}")
    return path


@torch.no_grad()
def run_inference(model: DroughtNetV2, loader, device: torch.device) -> np.ndarray:
    """Raw softmax probs (N, 3, H, W) float32 — no temperature scaling."""
    all_probs = []
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)["logits"]              # (B, 3, H, W)
        probs  = F.softmax(logits, dim=1)        # (B, 3, H, W)
        all_probs.append(probs.cpu().float().numpy())
    return np.concatenate(all_probs, axis=0)     # (N, 3, H, W)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", required=True,
                        choices=["v3_temporal", "v3_full"])
    parser.add_argument("--lead", type=int, required=True, choices=[1, 2, 3])
    parser.add_argument("--output", default=None,
                        help="Output npz path (default: predictions_v3_<backbone>_lead<N>.npz)")
    args = parser.parse_args()

    if args.output is None:
        tag = args.backbone.replace("v3_", "")
        args.output = f"predictions_v3_{tag}_lead{args.lead}.npz"

    ckpt_key = (args.backbone, args.lead)
    ckpt_path = CKPT_MAP[ckpt_key]
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    cfg    = build_cfg(args.backbone, args.lead)
    device = torch.device(cfg.device)
    print(f"Backbone : {args.backbone}")
    print(f"Lead     : {args.lead}")
    print(f"Device   : {device}")
    print(f"Ckpt     : {ckpt_path}")

    npz_path = resolve_npz(cfg)
    test_ds  = DroughtDataset(npz_path, cfg, "test")
    loader   = torch.utils.data.DataLoader(
        test_ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(cfg.pin_memory and device.type == "cuda"),
        drop_last=False,
    )
    N = len(test_ds)
    print(f"Test samples: {N}")

    # Load model
    model = DroughtNetV2(cfg).to(device)
    ckpt  = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    ep    = ckpt.get("epoch", "?")
    score = ckpt.get("best_score", float("nan"))
    print(f"Loaded epoch {ep}  val_HSS={score:.4f}")

    probs = run_inference(model, loader, device)   # (N, 3, H, W)
    print(f"Inference done. P(SEV) mean={probs[:, 0].mean():.4f}")

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Ground truth and metadata
    raw       = np.load(npz_path, allow_pickle=False)
    times_int = raw["times_int"]
    mask      = raw["mask_refined"].astype(bool)
    SMP_all   = raw["SMP"].astype(np.float32)
    y_all     = raw["y"].astype(np.int8)

    H, W   = mask.shape
    vr, vc = np.where(mask)
    lead   = cfg.lead

    true_class   = np.full((N, H, W), -1, dtype=np.int8)
    smp_target   = np.zeros((N, H, W), dtype=np.float32)
    target_dates = []
    input_ranges = []

    for i, t in enumerate(test_ds.valid_t):
        t   = int(t)
        tgt = t + lead
        true_class[i, vr, vc] = y_all[tgt]
        smp_target[i, vr, vc] = SMP_all[tgt]
        target_dates.append(yyyymm_to_str(int(times_int[tgt])))
        t0 = t - cfg.seq_len + 1
        input_ranges.append(
            f"{yyyymm_to_str(int(times_int[t0]))} – "
            f"{yyyymm_to_str(int(times_int[t]))}"
        )

    pred_class = np.argmax(probs, axis=1).astype(np.int8)

    np.savez(
        args.output,
        probs_sev    = probs[:, 0],
        probs_mod    = probs[:, 1],
        probs_nd     = probs[:, 2],
        pred_class   = pred_class,
        true_class   = true_class,
        smp_target   = smp_target,
        mask         = mask,
        valid_t      = test_ds.valid_t.astype(np.int64),
        target_dates = np.array(target_dates, dtype=object),
        input_ranges = np.array(input_ranges, dtype=object),
    )
    print(f"\nSaved: {args.output}  (N={N}  H={H}  W={W})")
    print(f"Date range: {target_dates[0]} … {target_dates[-1]}")


if __name__ == "__main__":
    main()

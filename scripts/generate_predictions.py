#!/usr/bin/env python3
# scripts/generate_predictions.py
"""
Generate single-seed predictions for any backbone + lead combo.

Checkpoint mapping:
  mamba_dual lead=1  →  checkpoints/mamba_dual_seed_42/best_model.pt
  mamba_dual lead=2  →  checkpoints/mamba_dual_lead2_seed_42/best_model.pt
  mamba_dual lead=3  →  checkpoints/mamba_dual_lead3_seed_42/best_model.pt
  mamba_full lead=1  →  checkpoints/mamba_full_lead1/best_model.pt
  mamba_full lead=2  →  checkpoints/mamba_full_lead2/best_model.pt
  mamba_full lead=3  →  checkpoints/mamba_full_lead3/best_model.pt

Usage:
    python scripts/generate_predictions.py --backbone mamba_dual --lead 1
    # Output: predictions_mamba_dual_lead1.npz

Output arrays:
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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import CRISPConfig
from models.drought_mamba import DroughtMamba
from data.dataset import DroughtDataset
from data.calibration import fit_temperature, apply_temperature


MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

CKPT_MAP = {
    ("mamba_dual", 1): "checkpoints/mamba_dual_seed_42/best_model.pt",
    ("mamba_dual", 2): "checkpoints/mamba_dual_lead2_seed_42/best_model.pt",
    ("mamba_dual", 3): "checkpoints/mamba_dual_lead3_seed_42/best_model.pt",
    ("mamba_full", 1): "checkpoints/mamba_full_lead1/best_model.pt",
    ("mamba_full", 2): "checkpoints/mamba_full_lead2/best_model.pt",
    ("mamba_full", 3): "checkpoints/mamba_full_lead3/best_model.pt",
}


def yyyymm_to_str(yyyymm: int) -> str:
    yr, mo = yyyymm // 100, yyyymm % 100
    return f"{MONTH_NAMES[mo - 1]} {yr}"


def build_cfg(backbone: str, lead: int,
              per_timestep_context: bool = False,
              motion_features: bool = False,
              sts_mamba: bool = False) -> CRISPConfig:
    cfg = CRISPConfig()
    cfg.lead = lead
    cfg.patch_spatial = False
    if backbone == "mamba_dual":
        cfg.dual_stream = True
        cfg.spatial_mamba = False
    elif backbone == "mamba_full":
        cfg.dual_stream = True
        cfg.spatial_mamba = True
    else:
        raise ValueError(f"Unknown backbone: {backbone}")
    if per_timestep_context:
        cfg.per_timestep_context = True
        cfg.in_channels += 10
    if motion_features:
        cfg.motion_features = True
        cfg.in_channels += 3
    if sts_mamba:
        cfg.sts_mamba = True
    return cfg


def resolve_npz(cfg: CRISPConfig) -> str:
    path = cfg.npz_path
    if not os.path.isabs(path):
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.normpath(os.path.join(base, path))
    if not os.path.exists(path):
        raise FileNotFoundError(f"NPZ not found: {path}")
    return path


@torch.no_grad()
def run_inference(model: DroughtMamba, loader, device: torch.device,
                  T: float = 1.0) -> np.ndarray:
    """
    Calibrated softmax probs (N, 3, H, W) float32.
    T is the temperature scaling factor fitted on the val set (default 1.0 = no scaling).
    T < 1 sharpens (model is underconfident); T > 1 softens (overconfident).
    """
    all_probs = []
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)["logits"]              # (B, 3, H, W)
        if T != 1.0:
            logits = apply_temperature(logits, T)
        probs  = F.softmax(logits, dim=1)        # (B, 3, H, W)
        all_probs.append(probs.cpu().float().numpy())
    return np.concatenate(all_probs, axis=0)     # (N, 3, H, W)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", required=True,
                        choices=["mamba_dual", "mamba_full"])
    parser.add_argument("--lead", type=int, required=True, choices=[1, 2, 3])
    parser.add_argument("--ckpt", type=str, default=None,
                        help="Override checkpoint path (default: auto from CKPT_MAP)")
    parser.add_argument("--output", default=None,
                        help="Output npz path (default: predictions_<backbone>_lead<N>.npz)")
    parser.add_argument("--per_timestep_context", action="store_true",
                        help="Model was trained with per_timestep_context (adds 10 channels)")
    parser.add_argument("--motion_features", action="store_true",
                        help="Model was trained with motion_features (adds 3 channels)")
    parser.add_argument("--sts_mamba", action="store_true",
                        help="Model was trained with sts_mamba")
    args = parser.parse_args()

    if args.output is None:
        args.output = f"predictions_{args.backbone}_lead{args.lead}.npz"

    if args.ckpt is not None:
        ckpt_path = args.ckpt
    else:
        ckpt_key  = (args.backbone, args.lead)
        ckpt_path = CKPT_MAP[ckpt_key]
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    cfg    = build_cfg(args.backbone, args.lead,
                       per_timestep_context=args.per_timestep_context,
                       motion_features=args.motion_features,
                       sts_mamba=args.sts_mamba)
    device = torch.device(cfg.device)
    print(f"Backbone : {args.backbone}")
    print(f"Lead     : {args.lead}")
    print(f"Device   : {device}")
    print(f"Ckpt     : {ckpt_path}")

    npz_path = resolve_npz(cfg)
    test_ds  = DroughtDataset(npz_path, cfg, "test")
    val_ds   = DroughtDataset(npz_path, cfg, "val")
    loader   = torch.utils.data.DataLoader(
        test_ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(cfg.pin_memory and device.type == "cuda"),
        drop_last=False,
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(cfg.pin_memory and device.type == "cuda"),
        drop_last=False,
    )
    N = len(test_ds)
    print(f"Test samples: {N}")

    model = DroughtMamba(cfg).to(device)
    ckpt  = torch.load(ckpt_path, map_location=device, weights_only=False)
    missing, unexpected = model.load_state_dict(ckpt["model_state"], strict=False)
    other_missing = [k for k in missing if "cascade_head" not in k]
    if other_missing:
        print(f"  WARNING: missing keys: {other_missing[:5]}")
    model.eval()
    ep    = ckpt.get("epoch", "?")
    score = ckpt.get("best_score", float("nan"))
    print(f"Loaded epoch {ep}  val_HSS={score:.4f}")

    # Temperature scaling: use saved T if available, otherwise refit on val set
    T = ckpt.get("temperature", None)
    if T is not None:
        print(f"Temperature: T={T:.4f} (from checkpoint)")
    else:
        print("Temperature: not in checkpoint — refitting on val set...")
        T = fit_temperature(model, val_loader, device)
        print(f"Temperature: T={T:.4f} (refitted)")
        # Persist T so future calls skip refitting
        ckpt_cpu = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ckpt_cpu["temperature"] = round(float(T), 6)
        torch.save(ckpt_cpu, ckpt_path)
        print(f"  Saved T={T:.4f} back into {ckpt_path}")

    probs = run_inference(model, loader, device, T=T)   # (N, 3, H, W)
    print(f"Inference done (calibrated). P(SEV) mean={probs[:, 0].mean():.4f}")

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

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
        temperature  = np.float32(T),
    )
    print(f"\nSaved: {args.output}  (N={N}  H={H}  W={W}  T={T:.4f})")
    print(f"Date range: {target_dates[0]} … {target_dates[-1]}")
    print(f"Probabilities are CALIBRATED (temperature-scaled, T={T:.4f})")


if __name__ == "__main__":
    main()

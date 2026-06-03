#!/usr/bin/env python3
# scripts/precompute_cascade.py
"""
Pre-compute raw softmax predictions from a trained DroughtMamba checkpoint.

Runs inference on train, val, and test splits (shuffle=False, no augmentation)
and saves the results as a cascade predictions file consumed by DroughtDataset.

Output npz keys:
  train_probs : (N_train, 3, H, W) float32   — P(SEV), P(MOD), P(ND)
  val_probs   : (N_val,   3, H, W) float32
  test_probs  : (N_test,  3, H, W) float32

Index alignment: row i in {split}_probs corresponds to dataset.valid_t[i]
for that split (shuffle=False enforced).

Usage:
    # L1 (no cascade input)
    python scripts/precompute_cascade.py \\
        --ckpt checkpoints/mamba_dual_ptc_f4_seed_42/best_model.pt \\
        --lead 1 --seed 42 \\
        --output experiments/cascade_preds_ptc_f4_lead1_seed42.npz

    # L2 (was trained with L1 cascade input — must pass it for correct in_channels)
    python scripts/precompute_cascade.py \\
        --ckpt checkpoints/mamba_dual_lead2_ptc_f4_casc_seed_42/best_model.pt \\
        --lead 2 --seed 42 \\
        --cascade_input_file experiments/cascade_preds_ptc_f4_lead1_seed42.npz \\
        --output experiments/cascade_preds_ptc_f4_lead2_seed42.npz
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import CRISPConfig
from models.drought_mamba import DroughtMamba
from data.dataset import DroughtDataset


def build_cfg_from_ckpt(ckpt_path: str, lead: int,
                        cascade_input_file: str | None,
                        persist_decay: float) -> CRISPConfig:
    """Build CRISPConfig by auto-detecting flags from the checkpoint state dict."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd   = ckpt["model_state"]

    cfg = CRISPConfig()
    cfg.lead          = lead
    cfg.patch_spatial = any("patch_transformer" in k for k in sd)
    cfg.dual_stream   = any("temporal_mamba_recent" in k for k in sd)
    cfg.spatial_mamba = any("spatial_mamba.mamba_fwd" in k for k in sd)
    cfg.pre_temporal_spatial  = any("_pre_spatial.dw" in k for k in sd)
    cfg.pre_spatial_mamba     = any("_pre_spatial_mamba.norm" in k for k in sd)
    cfg.sts_mamba             = any("_sts_pre.norm" in k for k in sd)
    cfg.learned_persist_scale = any("persist_scale" in k for k in sd)

    # Auto-detect in_channels from first conv weight
    if "feat_proj.dw.weight" in sd:
        cfg.in_channels = sd["feat_proj.dw.weight"].shape[0]

    # Reconstruct which data flags were active by working backwards from in_channels.
    # Base = 31. motion_features += 3. per_timestep_context += 10. cascade_input += 3.
    base = 31
    inferred_extra = cfg.in_channels - base

    # cascade_input_file adds 3 — check if model was trained with cascade
    if cascade_input_file is not None:
        cfg.cascade_input_file = cascade_input_file
        inferred_extra -= 3

    # Remaining extra channels must be from motion_features (3) or per_timestep_context (10)
    if inferred_extra == 10:
        cfg.per_timestep_context = True
    elif inferred_extra == 3:
        cfg.motion_features = True
    elif inferred_extra == 13:
        cfg.per_timestep_context = True
        cfg.motion_features = True
    elif inferred_extra == 12:
        cfg.regional_context = True
    elif inferred_extra != 0:
        print(f"  WARNING: unexpected extra channels={inferred_extra} — using raw in_channels")

    cfg.persist_decay = persist_decay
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
def run_split(model: DroughtMamba, ds: DroughtDataset,
              batch_size: int, device: torch.device) -> np.ndarray:
    """Run inference on a dataset split. Returns (N, 3, H, W) raw softmax."""
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,       # MUST be False for index alignment
        num_workers=4,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )
    all_probs = []
    for batch in loader:
        x = batch[0].to(device, non_blocking=True)
        logits = model(x)["logits"]
        probs  = F.softmax(logits, dim=1)
        all_probs.append(probs.cpu().float().numpy())
    return np.concatenate(all_probs, axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt",   required=True,
                        help="Path to checkpoint (best_model.pt)")
    parser.add_argument("--lead",   type=int, required=True, choices=[1, 2, 3])
    parser.add_argument("--seed",   type=int, required=True)
    parser.add_argument("--output", required=True,
                        help="Output path, e.g. experiments/cascade_preds_lead1_seed42.npz")
    parser.add_argument("--cascade_input_file", type=str, default=None,
                        help="If the model was trained with a cascade input file, "
                             "pass it here so the dataset builds the correct number of channels.")
    parser.add_argument("--persist_decay", type=float, default=1.0,
                        help="Persist decay used during training (applied at inference). Default 1.0.")
    args = parser.parse_args()

    if not os.path.exists(args.ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {args.ckpt}")

    cfg    = build_cfg_from_ckpt(args.ckpt, args.lead,
                                  args.cascade_input_file, args.persist_decay)
    device = torch.device(cfg.device)

    print(f"Lead             : {args.lead}")
    print(f"Seed             : {args.seed}")
    print(f"Ckpt             : {args.ckpt}")
    print(f"Device           : {device}")
    print(f"in_channels      : {cfg.in_channels}")
    print(f"dual_stream      : {cfg.dual_stream}")
    print(f"per_timestep_ctx : {cfg.per_timestep_context}")
    print(f"motion_features  : {cfg.motion_features}")
    print(f"pre_temporal_sp  : {cfg.pre_temporal_spatial}")
    print(f"persist_decay    : {cfg.persist_decay}")
    print(f"cascade_input    : {cfg.cascade_input_file}")

    from models.drought_mamba_aspp import DroughtMambaASPP
    ckpt_data = torch.load(args.ckpt, map_location=device, weights_only=False)
    sd = ckpt_data["model_state"]
    is_aspp = any("local_refine.branches" in k or "local_refine.global_branch" in k for k in sd)
    model = (DroughtMambaASPP(cfg) if is_aspp else DroughtMamba(cfg)).to(device)

    missing, unexpected = model.load_state_dict(sd, strict=False)
    other_missing = [k for k in missing if "cascade_head" not in k]
    if other_missing:
        print(f"  WARNING: missing keys: {other_missing[:5]}")
    model.eval()

    ep    = ckpt_data.get("epoch", "?")
    score = ckpt_data.get("best_score", float("nan"))
    print(f"Loaded epoch {ep}  val_HSS={score:.4f}")

    npz_path = resolve_npz(cfg)
    results = {}
    for split in ("train", "val", "test"):
        ds = DroughtDataset(npz_path, cfg, split)
        print(f"\nRunning {split} split ({len(ds)} samples)  x.shape[0]={cfg.in_channels}...")
        probs = run_split(model, ds, cfg.batch_size, device)
        assert probs.shape == (len(ds), 3, cfg.spatial_h, cfg.spatial_w), \
            f"Shape error for {split}: {probs.shape}"
        results[f"{split}_probs"] = probs
        print(f"  {split}_probs: {probs.shape}  P(SEV) mean={probs[:, 0].mean():.4f}")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    np.savez(args.output, **results)
    print(f"\nSaved: {args.output}")
    print(f"  Keys: { {k: v.shape for k, v in results.items()} }")


if __name__ == "__main__":
    main()

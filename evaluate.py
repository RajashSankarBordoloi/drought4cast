# evaluate.py

#!/usr/bin/env python3
"""
Evaluation & Prediction Export.
Loads best checkpoint, runs full inference on test (or any) split,
computes metrics, saves predictions as .npz for visualization scripts.

Usage:
    python evaluate.py \
        --data_path preprocessed_data_seq_len_6.npz \
        --mask_path IMD_Rainfall_Grid_Index.mat \
        --checkpoint checkpoints/best_model.pt \
        --output predictions.npz \
        --split test
"""
from __future__ import annotations

import argparse
import sys
import os
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import CRISPConfig
from utils.reproducibility import seed_everything
from utils.dataset import load_data
from models.crisp_st_model import CRISPSTDroughtNet
from training.metrics import compute_all_metrics


def get_time_info(idx_train: np.ndarray, idx_val: np.ndarray,
                  split: str, n_samples: int, seq_len: int = 6,
                  lead_time: int = 1) -> dict:
    """
    Reconstruct actual dates for each sample.
    Base date: June 1981 (month index 0 in the 492-month series).

    For a sample at offset i within its split:
        - original_time_start depends on which split
        - input months:  [start, start+1, ..., start+seq_len-1]
        - target month:  start + seq_len + lead_time - 1
    """
    import pandas as pd

    base = pd.Timestamp("1981-06-01")

    # Original time index of the first windowed sample in each split
    # Train: t_start=0, Val: t_start=348, Test: t_start=420
    n_tr = len(idx_train)
    n_va = len(idx_val)

    if split == "train":
        orig_t_start = 0
    elif split == "val":
        orig_t_start = 348        # from preprocessing: t_val_s
    elif split == "test":
        orig_t_start = 420        # from preprocessing: t_test_s
    else:
        raise ValueError(f"Unknown split: {split}")

    records = []
    for i in range(n_samples):
        t0 = orig_t_start + i
        input_months = list(range(t0, t0 + seq_len))
        target_month = t0 + seq_len + lead_time - 1

        input_dates = [base + pd.DateOffset(months=m) for m in input_months]
        target_date = base + pd.DateOffset(months=target_month)

        records.append({
            "sample_idx": i,
            "input_start": input_dates[0].strftime("%b %Y"),
            "input_end": input_dates[-1].strftime("%b %Y"),
            "target_date": target_date.strftime("%b %Y"),
            "input_range_str": f"{input_dates[0].strftime('%b %Y')} - {input_dates[-1].strftime('%b %Y')}",
            "target_date_obj": target_date,
        })
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--mask_path", required=True)
    parser.add_argument("--checkpoint", default="checkpoints/best_model.pt")
    parser.add_argument("--output", default="predictions.npz")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch_size", type=int, default=4)
    args = parser.parse_args()

    cfg = CRISPConfig()
    cfg.data_path = args.data_path
    cfg.mask_path = args.mask_path
    cfg.batch_size = args.batch_size
    if args.device:
        cfg.device = args.device

    seed_everything(cfg.seed)

    # Load data
    data = load_data(cfg)
    mask = data["mask"]     # (H, W) bool
    loader = data[f"{args.split}_loader"]
    device = torch.device(cfg.device)

    # Load model
    model = CRISPSTDroughtNet(cfg).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Loaded model from epoch {ckpt['epoch']} "
          f"(best recall: {ckpt.get('best_score', ckpt.get('best_recall', 0.0)):.4f})")

    # Inference
    all_pred, all_target = [], []
    mask_dev = mask.to(device)

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            y_safe = torch.nan_to_num(y, nan=0.0)

            out = model(x)
            all_pred.append(out["pred"].cpu())
            all_target.append(y_safe.cpu())

    preds = torch.cat(all_pred, dim=0).numpy()     # (N, 1, H, W)
    targets = torch.cat(all_target, dim=0).numpy()  # (N, 1, H, W)
    mask_np = mask.numpy()                           # (H, W)

    n_samples = preds.shape[0]
    print(f"\n[{args.split.upper()}] {n_samples} samples")

    # Metrics (land-only)
    metrics = compute_all_metrics(
        torch.from_numpy(preds), torch.from_numpy(targets),
        mask, cfg.extreme_recall_threshold,
    )
    print("Metrics (land pixels only):")
    for k, v in metrics.items():
        print(f"  {k}: {v:.6f}")

    # Time info
    time_info = get_time_info(
        data["idx_train"], data["idx_val"],
        args.split, n_samples, cfg.seq_len,
    )

    # Save
    input_ranges = [r["input_range_str"] for r in time_info]
    target_dates = [r["target_date"] for r in time_info]

    np.savez_compressed(
        args.output,
        predictions=preds,          # (N, 1, H, W)
        targets=targets,            # (N, 1, H, W)
        mask=mask_np,               # (H, W)
        input_ranges=input_ranges,  # list of strings
        target_dates=target_dates,  # list of strings
        metrics=metrics,
        split=args.split,
    )
    print(f"\nSaved to {args.output}")
    print(f"  predictions: {preds.shape}")
    print(f"  Date range: {target_dates[0]} -> {target_dates[-1]}")


if __name__ == "__main__":
    main()

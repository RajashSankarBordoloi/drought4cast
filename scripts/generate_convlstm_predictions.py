#!/usr/bin/env python3
# scripts/generate_convlstm_predictions.py
"""Dump calibrated ConvLSTM spatial predictions to predictions_convlstm_lead{L}.npz.

The ConvLSTM baseline only ever saved scalar-metric JSONs (experiments/baselines/
convlstm_lead{L}_seed42.json) -- never the (T,H,W) prediction grids. This forward-passes
the seed-42 checkpoints over the test set and writes an npz with the SAME schema as the
deployed predictions_mamba_dual_lead{L}.npz, so the head-to-head map figure can read both
the same way. Calibration mirrors the deployed pipeline: scalar temperature fit on the
validation NLL (fit_T), same protocol as generate_predictions_ensemble.py.

ConvLSTM has no CUDA-only kernel, so this runs fine on CPU (uses GPU if present).
Single seed (42) -- the ConvLSTM baseline is a single run (state in any comparison caption).

Usage: python scripts/generate_convlstm_predictions.py [--leads 1 2 3]
"""
from __future__ import annotations
import argparse, os, sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CRISPConfig
from data.dataset import DroughtDataset
from models.convlstm import ConvLSTMBaseline
from scripts.generate_predictions_ensemble import yyyymm_to_str, collect_logits, fit_T


def ckpt_path(lead: int) -> str:
    return f"checkpoints/convlstm_lead{lead}_seed42/best_model.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--leads", type=int, nargs="+", default=[1, 2, 3])
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n", flush=True)

    for lead in args.leads:
        ckpt = ckpt_path(lead)
        if not os.path.exists(ckpt):
            print(f"!! Lead {lead}: checkpoint {ckpt} missing -- SKIP", flush=True)
            continue
        cfg = CRISPConfig()
        cfg.lead = lead
        out_path = f"predictions_convlstm_lead{lead}.npz"
        print(f"=== Lead {lead} -> {out_path} ===", flush=True)

        kw = dict(batch_size=cfg.batch_size, shuffle=False, num_workers=2,
                  pin_memory=(device.type == "cuda"), drop_last=False)
        val_ds = DroughtDataset(cfg.npz_path, cfg, "val")
        test_ds = DroughtDataset(cfg.npz_path, cfg, "test")
        val_loader = DataLoader(val_ds, **kw)
        test_loader = DataLoader(test_ds, **kw)
        N = len(test_ds)

        model = ConvLSTMBaseline(cfg).to(device)
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state"])

        vlog, vtgt = collect_logits(model, val_loader, device)
        T = fit_T(vlog, vtgt)
        tlog, _ = collect_logits(model, test_loader, device)
        probs = F.softmax(tlog / T, dim=1).numpy().astype(np.float32)   # (N,3,H,W)
        pred_class = np.argmax(probs, axis=1).astype(np.int8)

        # ── Metadata (identical schema to generate_predictions_ensemble.py) ──
        raw = np.load(cfg.npz_path, allow_pickle=False)
        times_int = raw["times_int"]
        mask = raw["mask_refined"].astype(bool)
        SMP_all = raw["SMP"].astype(np.float32)
        y_all = raw["y"].astype(np.int8)
        H, W = mask.shape
        vr, vc = np.where(mask)

        true_class = np.full((N, H, W), -1, dtype=np.int8)
        smp_target = np.zeros((N, H, W), dtype=np.float32)
        target_dates, input_ranges = [], []
        for i, t in enumerate(test_ds.valid_t):
            t = int(t); tgt = t + lead
            true_class[i, vr, vc] = y_all[tgt]
            smp_target[i, vr, vc] = SMP_all[tgt]
            target_dates.append(yyyymm_to_str(int(times_int[tgt])))
            t0 = t - cfg.seq_len + 1
            input_ranges.append(f"{yyyymm_to_str(int(times_int[t0]))} – "
                                f"{yyyymm_to_str(int(times_int[t]))}")

        np.savez(
            out_path,
            probs_sev=probs[:, 0], probs_mod=probs[:, 1], probs_nd=probs[:, 2],
            pred_class=pred_class, true_class=true_class, smp_target=smp_target,
            mask=mask, valid_t=test_ds.valid_t.astype(np.int64),
            target_dates=np.array(target_dates, dtype=object),
            input_ranges=np.array(input_ranges, dtype=object),
            conv_T=np.float32(T), seed=np.int64(42),
        )
        print(f"  Saved {out_path}  (N={N}, T={T:.3f}, "
              f"P(SEV) mean={probs[:, 0].mean():.4f})\n", flush=True)

    print("Done.", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Quick AUC re-eval for a trained ConvLSTM checkpoint.
Loads existing checkpoint, runs eval_auc, patches the JSON result.

Usage:
    python scripts/eval_convlstm_auc.py --lead 1 --seed 42
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import CRISPConfig
from data.dataset import DroughtDataset
from models.convlstm import ConvLSTMBaseline
from data.calibration import apply_temperature
from sklearn.metrics import roc_auc_score


def compute_auc(pos_scores, neg_scores):
    y_true  = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
    y_score = np.concatenate([pos_scores, neg_scores])
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lead", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--ckpt_dir", type=str, default="checkpoints")
    args = p.parse_args()

    onset_path   = "onset_eval_pairs.json"
    control_path = "non_onset_eval_pairs.json"
    result_path  = os.path.join("experiments", "baselines",
                                f"convlstm_lead{args.lead}_seed{args.seed}.json")

    cfg = CRISPConfig()
    cfg.lead = args.lead
    cfg.seed = args.seed
    if args.device:
        cfg.device = args.device

    device = torch.device(cfg.device)

    # Load result to get T
    with open(result_path) as f:
        result = json.load(f)
    T = result["T"]

    # Load model
    model = ConvLSTMBaseline(cfg).to(device)
    ckpt = torch.load(os.path.join(args.ckpt_dir, "best_model.pt"),
                      map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # Apply temperature
    def forward_cal(x):
        with torch.no_grad():
            out = model(x.unsqueeze(0).to(device))
            logits = apply_temperature(out["logits"], T)
            probs  = torch.softmax(logits, dim=1)
            return probs[0, 0].cpu().numpy()  # (H, W) P(SEV)

    test_ds = DroughtDataset(cfg.npz_path, cfg, "test")
    vr, vc  = test_ds.valid_r, test_ds.valid_c

    with open(onset_path)   as f: onset_pairs   = json.load(f)
    with open(control_path) as f: control_pairs = json.load(f)

    onset_pairs   = [p for p in onset_pairs   if p["lead"] == cfg.lead]
    control_pairs = [p for p in control_pairs if p.get("lead", cfg.lead) == cfg.lead]

    def get_psev(t_month):
        idxs = np.where(test_ds.times_int == t_month)[0]
        if not len(idxs): return None, None
        t_idx = int(idxs[0])
        sidxs = np.where(test_ds.valid_t == t_idx)[0]
        if not len(sidxs): return None, None
        x, y = test_ds[int(sidxs[0])]
        return forward_cal(x), y.numpy()

    onset_psev_sev    = []
    control_psev_land = []

    for pair in onset_pairs:
        psev, y_grid = get_psev(pair["t_month"])
        if psev is None: continue
        sev_mask = (y_grid[vr, vc] == 0)
        onset_psev_sev.extend(psev[vr, vc][sev_mask].tolist())

    for pair in control_pairs:
        psev, _ = get_psev(pair["t_month"])
        if psev is None: continue
        control_psev_land.extend(psev[vr, vc].tolist())

    auc = compute_auc(np.array(onset_psev_sev), np.array(control_psev_land))
    print(f"[AUC] lead={cfg.lead} seed={cfg.seed}  "
          f"n_onset_pix={len(onset_psev_sev)}  "
          f"n_ctrl_pix={len(control_psev_land)}  AUC={auc:.4f}")

    # Patch result JSON
    result["auc"] = auc
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[Saved] {result_path}")


if __name__ == "__main__":
    main()

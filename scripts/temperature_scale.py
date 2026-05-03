"""
temperature_scale.py
Post-hoc temperature scaling for drought4cast models.

Fits a single scalar T per trained checkpoint by minimising NLL on the
validation set. Dividing logits by T before softmax softens (T>1) or
sharpens (T<1) the predicted probability distribution without changing
the argmax — deterministic metrics (HSS, macro-F1) are completely unaffected.

Usage
-----
    python scripts/temperature_scale.py --run_dir experiments/<run_dir>

Outputs written to run_dir/:
    temperature.json   — fitted T + before/after probabilistic metrics

Reference
---------
    Guo et al. (2017) "On Calibration of Modern Neural Networks"
    ICML 2017. Temperature scaling is Section 3.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import yaml
from scipy.optimize import minimize_scalar

# ── Project root on sys.path ──────────────────────────────────────────────────
_SCRIPT_DIR   = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.data.dataset    import DroughtDataset
from src.models           import build_model
from src.training.metrics import compute_probabilistic_metrics, IGNORE_IDX


# ── HELPERS ───────────────────────────────────────────────────────────────────

def _compute_clim_probs(npz_path: Path) -> torch.Tensor:
    """
    Compute training-period class prevalences [P(SEV), P(MOD), P(ND)].
    Identical to the function in evaluate.py — replicated here to keep
    temperature_scale.py self-contained without circular imports.
    """
    data    = np.load(npz_path, allow_pickle=False)
    y_train = data["y"][data["train_idx"]]
    valid   = y_train.flatten()
    valid   = valid[valid >= 0]
    counts  = np.bincount(valid, minlength=3).astype(np.float64)
    probs   = counts / counts.sum()
    return torch.tensor(probs, dtype=torch.float32)


@torch.no_grad()
def collect_logits(
    model:      torch.nn.Module,
    dataloader: DataLoader,
    device:     str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Run model in eval mode and collect raw pre-softmax logits.

    Returns
    -------
    all_logits  : (N_samples, N_pix, 3)  float32, CPU
    all_targets : (N_samples, N_pix)     int64,   CPU
    """
    model.eval()
    logits_list, tgt_list = [], []

    for x_spat, x_tele, y_target in dataloader:
        x_spat = x_spat.to(device)
        x_tele = x_tele.to(device)
        logits = model(x_spat, x_tele)    # (B, N, 3)
        logits_list.append(logits.cpu())
        tgt_list.append(y_target)         # already CPU

    return (
        torch.cat(logits_list, dim=0),    # (N_samples, N_pix, 3)
        torch.cat(tgt_list,    dim=0),    # (N_samples, N_pix)
    )


def _nll_with_temperature(
    T:       float,
    logits:  torch.Tensor,   # (M, 3) — flattened, masked, CPU
    targets: torch.Tensor,   # (M,)   — int64, values in {0, 1, 2}, CPU
) -> float:
    """
    Mean cross-entropy of softmax(logits / T) vs targets.
    Objective function passed to scipy.optimize.minimize_scalar.
    F.cross_entropy uses log-sum-exp internally — numerically stable.
    """
    return F.cross_entropy(logits / T, targets).item()


def fit_temperature(
    logits:   torch.Tensor,
    targets:  torch.Tensor,
    T_bounds: tuple[float, float] = (0.05, 10.0),
) -> tuple[float, float]:
    """
    Fit optimal temperature scalar T by minimising val NLL.

    Uses scipy bounded golden-section search — correct for this 1-D
    smooth convex objective; converges in ~20 function evaluations.

    Parameters
    ----------
    logits   : (M, 3) — valid (unmasked) pixels only, CPU float32
    targets  : (M,)   — valid labels in {0, 1, 2}, CPU int64
    T_bounds : search interval for T

    Returns
    -------
    T_opt   : optimal temperature scalar
    nll_opt : NLL at T_opt
    """
    result = minimize_scalar(
        _nll_with_temperature,
        bounds  = T_bounds,
        method  = "bounded",
        args    = (logits, targets),
    )
    return float(result.x), float(result.fun)


# ── MAIN ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Fit temperature scaling for a trained drought4cast model"
    )
    parser.add_argument("--run_dir",    type=str, required=True,
                        help="Path to the experiment run directory")
    parser.add_argument("--checkpoint", type=str, default="best_model.pt",
                        help="Checkpoint filename (default: best_model.pt)")
    parser.add_argument("--device",     type=str, default=None,
                        help="Device override (default: auto-detect)")
    args = parser.parse_args()

    run_dir = Path(args.run_dir).expanduser().absolute()
    if not run_dir.exists():
        print(f"  ERROR: Run directory not found: {run_dir}")
        sys.exit(1)

    # ── Config ────────────────────────────────────────────────────────────
    config_path = run_dir / "config_snapshot.yaml"
    if not config_path.exists():
        print(f"  ERROR: config_snapshot.yaml not found in {run_dir}")
        sys.exit(1)
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    # ── Device ────────────────────────────────────────────────────────────
    if args.device:
        device = args.device
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    print("=" * 60)
    print(f"  Temperature scaling")
    print(f"  run_dir    : {run_dir.name}")
    print(f"  checkpoint : {args.checkpoint}")
    print(f"  model      : {cfg['model']['type']}")
    print(f"  device     : {device}")
    print("=" * 60)

    # ── Checkpoint ────────────────────────────────────────────────────────
    ckpt_path = run_dir / args.checkpoint
    if not ckpt_path.exists():
        print(f"  ERROR: Checkpoint not found: {ckpt_path}")
        sys.exit(1)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    # ── Data ──────────────────────────────────────────────────────────────
    data_dir = Path(os.environ.get(
        "DROUGHT4CAST_DATA", _PROJECT_ROOT / "data"
    ))
    npz_path = data_dir / "processed" / cfg["data"]["npz_file"]
    if not npz_path.exists():
        print(f"  ERROR: Data file not found: {npz_path}")
        sys.exit(1)

    # ── Model ─────────────────────────────────────────────────────────────
    model = build_model(cfg, npz_path=npz_path)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    model.eval()
    print(f"  Model loaded: {cfg['model']['type']}")

    # ── Val dataloader ────────────────────────────────────────────────────
    dcfg = cfg["data"]
    ds   = DroughtDataset(npz_path, "val", dcfg["seq_len"], dcfg["lead"])
    loader = DataLoader(
        ds,
        batch_size  = dcfg["batch_size"],
        shuffle     = False,
        num_workers = dcfg["num_workers"],
        pin_memory  = False,    # calibration step is fast; keep simple
    )
    print(f"  Val set: {len(ds)} samples, {len(loader)} batches")

    # ── Collect raw logits ────────────────────────────────────────────────
    print(f"\n  Collecting val logits...")
    t0 = time.time()
    all_logits, all_targets = collect_logits(model, loader, device)
    print(f"  Done in {time.time() - t0:.1f}s  |  "
          f"logits: {tuple(all_logits.shape)}")

    # ── Climatological probs for CRPSS ────────────────────────────────────
    clim_probs = _compute_clim_probs(npz_path)

    # ── Before-calibration metrics ────────────────────────────────────────
    probs_before   = F.softmax(all_logits, dim=-1)
    metrics_before = compute_probabilistic_metrics(
        probs_before, all_targets, clim_probs=clim_probs,
    )

    # ── Flatten and mask for scipy ────────────────────────────────────────
    logits_flat   = all_logits.reshape(-1, 3)
    targets_flat  = all_targets.reshape(-1)
    valid_mask    = targets_flat != IGNORE_IDX
    logits_valid  = logits_flat[valid_mask]       # (M, 3) — no masked pixels
    targets_valid = targets_flat[valid_mask]      # (M,)

    nll_before = _nll_with_temperature(1.0, logits_valid, targets_valid)
    print(f"  Valid pixels: {targets_valid.numel():,}  |  NLL at T=1.0: {nll_before:.5f}")

    # ── Fit T ─────────────────────────────────────────────────────────────
    print(f"\n  Fitting temperature (scipy bounded search on [0.05, 10.0])...")
    t0 = time.time()
    T_opt, nll_opt = fit_temperature(logits_valid, targets_valid)
    print(f"  Done in {time.time() - t0:.2f}s")
    print(f"  T = {T_opt:.4f}  ({'softening' if T_opt > 1.0 else 'sharpening'})")
    print(f"  NLL: {nll_before:.5f}  →  {nll_opt:.5f}  "
          f"(Δ = {nll_opt - nll_before:+.5f})")

    # ── After-calibration metrics ─────────────────────────────────────────
    probs_after   = F.softmax(all_logits / T_opt, dim=-1)
    metrics_after = compute_probabilistic_metrics(
        probs_after, all_targets, clim_probs=clim_probs,
    )

    # ── Print comparison ──────────────────────────────────────────────────
    print(f"\n  {'Metric':<14}  {'T=1.0 (before)':>15}  {'T={:.4f} (after)'.format(T_opt):>18}  {'Delta':>8}")
    print(f"  {'-'*14}  {'-'*15}  {'-'*18}  {'-'*8}")
    for key in ["ece_sev", "bss_sev", "crpss"]:
        b = metrics_before[key]
        a = metrics_after[key]
        d = a - b
        arrow = "↑" if d > 0 else "↓"
        print(f"  {key:<14}  {b:>15.4f}  {a:>18.4f}  {d:>+7.4f} {arrow}")

    # ── Save temperature.json ─────────────────────────────────────────────
    output = {
        "temperature":    round(T_opt, 6),
        "checkpoint":     args.checkpoint,
        "fit_split":      "val",
        "val_nll_before": round(nll_before, 6),
        "val_nll_after":  round(nll_opt, 6),
        "before": {k: round(v, 4) for k, v in metrics_before.items()},
        "after":  {k: round(v, 4) for k, v in metrics_after.items()},
    }
    out_path = run_dir / "temperature.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\n  Saved: {out_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()

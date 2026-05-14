"""
evaluate.py
Post-training evaluation for drought4cast.

Loads a trained checkpoint, runs inference on the test (or val) set,
computes all deterministic + probabilistic metrics, and saves a
structured JSON results file for the paper's comparison tables.

Usage
-----
    # Evaluate best checkpoint on test set (default):
    python scripts/evaluate.py --run_dir experiments/baseline_20260404_085710

    # Evaluate on validation set:
    python scripts/evaluate.py --run_dir experiments/baseline_20260404_085710 --split val

    # Evaluate last checkpoint instead of best:
    python scripts/evaluate.py --run_dir experiments/baseline_20260404_085710 --checkpoint last_model.pt

Outputs written to run_dir/:
    eval_<split>.json   — full metric dict + confusion matrix + metadata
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

# Ensure project root is on sys.path
_SCRIPT_DIR   = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.data.dataset       import DroughtDataset
from src.models              import build_model
from src.training.metrics    import (
    compute_metrics,
    compute_probabilistic_metrics,
    _flatten_and_mask,
    _confusion_matrix,
    N_CLASSES,
    IGNORE_IDX,
)


# ── HELPERS ──────────────────────────────────────────────────────────────────

def _compute_clim_probs(npz_path: Path) -> torch.Tensor:
    """
    Compute training-period class prevalences [P(SEV), P(MOD), P(ND)].
    These are FREQUENCIES (sum to 1), not inverse-frequency weights.
    Used as the climatological reference for BSS and CRPSS.
    """
    data    = np.load(npz_path, allow_pickle=False)
    y_train = data["y"][data["train_idx"]]
    valid   = y_train.flatten()
    valid   = valid[valid >= 0]
    counts  = np.bincount(valid, minlength=3).astype(np.float64)
    probs   = counts / counts.sum()
    return torch.tensor(probs, dtype=torch.float32)


@torch.no_grad()
def run_inference(
    model:       torch.nn.Module,
    dataloader:  DataLoader,
    device:      str,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Run model on a full dataloader.

    Parameters
    ----------
    temperature : scalar T applied as logits/T before softmax.
                  T=1.0 (default) → no change. T>1 softens, T<1 sharpens.
                  Loaded automatically from temperature.json when present.
                  Argmax (preds) is invariant to T — deterministic metrics
                  are unaffected.

    Returns
    -------
    all_probs   : (N_samples, N_pix, 3) softmax probabilities
    all_preds   : (N_samples, N_pix)     argmax class predictions
    all_targets : (N_samples, N_pix)     true labels
    """
    model.eval()
    probs_list, preds_list, tgt_list = [], [], []

    for x_spat, x_tele, y_target in dataloader:
        x_spat = x_spat.to(device)
        x_tele = x_tele.to(device)

        logits = model(x_spat, x_tele)                        # (B, N, 3)
        probs  = F.softmax(logits / temperature, dim=-1).cpu() # (B, N, 3)
        preds  = logits.argmax(dim=-1).cpu()                   # (B, N) — argmax invariant to T

        probs_list.append(probs)
        preds_list.append(preds)
        tgt_list.append(y_target)                              # already CPU

    return (
        torch.cat(probs_list,  dim=0),
        torch.cat(preds_list,  dim=0),
        torch.cat(tgt_list,    dim=0),
    )


def _format_confusion_matrix(cm: torch.Tensor) -> dict:
    """Convert (3,3) confusion matrix to a readable dict."""
    labels = ["SEV", "MOD", "ND"]
    return {
        f"true_{labels[i]}_pred_{labels[j]}": int(cm[i, j])
        for i in range(N_CLASSES)
        for j in range(N_CLASSES)
    }


# ── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained drought4cast model")
    parser.add_argument("--run_dir",    type=str, required=True,
                        help="Path to the experiment run directory")
    parser.add_argument("--split",      type=str, default="test",
                        choices=["val", "test"],
                        help="Which split to evaluate on (default: test)")
    parser.add_argument("--checkpoint", type=str, default="best_model.pt",
                        help="Checkpoint filename (default: best_model.pt)")
    parser.add_argument("--device",     type=str, default=None,
                        help="Device override (default: auto-detect)")
    args = parser.parse_args()

    run_dir = Path(args.run_dir).expanduser().absolute()
    if not run_dir.exists():
        print(f"  ERROR: Run directory not found: {run_dir}")
        sys.exit(1)

    # ── Load config from snapshot ─────────────────────────────────────────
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

    # ── Print header ──────────────────────────────────────────────────────
    print("=" * 60)
    print(f"  drought4cast evaluation")
    print(f"  run_dir    : {run_dir}")
    print(f"  checkpoint : {args.checkpoint}")
    print(f"  split      : {args.split}")
    print(f"  model      : {cfg['model']['type']}")
    print(f"  device     : {device}")
    print("=" * 60)

    # ── Load checkpoint ───────────────────────────────────────────────────
    ckpt_path = run_dir / args.checkpoint
    if not ckpt_path.exists():
        print(f"  ERROR: Checkpoint not found: {ckpt_path}")
        sys.exit(1)

    print(f"\n  Loading checkpoint: {ckpt_path.name}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    print(f"  Trained epoch: {ckpt.get('epoch', '?')}")
    print(f"  Train metrics: {ckpt.get('metrics', {})}")

    # ── Data path ─────────────────────────────────────────────────────────
    data_dir = Path(os.environ.get(
        "DROUGHT4CAST_DATA", _PROJECT_ROOT / "data"
    ))
    npz_path = data_dir / "processed" / cfg["data"]["npz_file"]
    if not npz_path.exists():
        print(f"  ERROR: Data file not found: {npz_path}")
        sys.exit(1)

    # ── Build model and load weights ──────────────────────────────────────
    model = build_model(cfg, npz_path=npz_path)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Model loaded: {cfg['model']['type']} ({n_params:,} params)")

    dcfg = cfg["data"]
    ds = DroughtDataset(npz_path, args.split, dcfg["seq_len"], dcfg["lead"])
    loader = DataLoader(
        ds,
        batch_size  = dcfg["batch_size"],
        shuffle     = False,
        num_workers = dcfg["num_workers"],
        pin_memory  = dcfg.get("pin_memory", True),
    )
    print(f"  {args.split} set: {len(ds)} samples, {len(loader)} batches")

    # ── Temperature scaling ───────────────────────────────────────────────
    # Auto-load T from temperature.json if present (written by temperature_scale.py).
    # T=1.0 means no calibration — evaluate.py is fully backward-compatible.
    temperature = 1.0
    temp_path   = run_dir / "temperature.json"
    if temp_path.exists():
        with open(temp_path) as f:
            temperature = float(json.load(f)["temperature"])
        print(f"  Temperature scaling: T={temperature:.4f} (loaded from temperature.json)")
    else:
        print(f"  Temperature scaling: T=1.0 (no temperature.json found — uncalibrated)")

    # ── Inference ─────────────────────────────────────────────────────────
    print(f"\n  Running inference on {args.split} set...")
    t0 = time.time()
    all_probs, all_preds, all_targets = run_inference(
        model, loader, device, temperature=temperature,
    )
    infer_time = time.time() - t0
    print(f"  Inference time: {infer_time:.1f}s")

    # ── Deterministic metrics ─────────────────────────────────────────────
    det_metrics = compute_metrics(all_preds, all_targets)

    # ── Confusion matrix ──────────────────────────────────────────────────
    preds_flat, tgts_flat = _flatten_and_mask(all_preds, all_targets)
    cm = _confusion_matrix(preds_flat, tgts_flat)
    cm_dict = _format_confusion_matrix(cm)

    # ── Probabilistic metrics ─────────────────────────────────────────────
    clim_probs = _compute_clim_probs(npz_path)
    prob_metrics = compute_probabilistic_metrics(
        all_probs, all_targets, clim_probs=clim_probs,
    )

    # ── Pixel counts ──────────────────────────────────────────────────────
    n_valid = int(tgts_flat.numel())
    class_counts = {
        "SEV": int((tgts_flat == 0).sum()),
        "MOD": int((tgts_flat == 1).sum()),
        "ND":  int((tgts_flat == 2).sum()),
    }
    class_pcts = {k: round(v / n_valid * 100, 2) for k, v in class_counts.items()}

    # ── Assemble results ──────────────────────────────────────────────────
    results = {
        "metadata": {
            "run_dir":        str(run_dir),
            "checkpoint":     args.checkpoint,
            "split":          args.split,
            "model_type":     cfg["model"]["type"],
            "lead":           dcfg["lead"],
            "seq_len":        dcfg["seq_len"],
            "n_params":       n_params,
            "n_samples":      len(ds),
            "n_valid_pixels": n_valid,
            "train_epoch":    ckpt.get("epoch", None),
            "inference_sec":  round(infer_time, 2),
            "temperature":    round(temperature, 6),
        },
        "class_distribution": {
            "counts": class_counts,
            "pct":    class_pcts,
        },
        "clim_probs": {
            "SEV": round(clim_probs[0].item(), 4),
            "MOD": round(clim_probs[1].item(), 4),
            "ND":  round(clim_probs[2].item(), 4),
        },
        "deterministic": {k: round(v, 4) if not np.isnan(v) else None
                          for k, v in det_metrics.items()},
        "probabilistic": {k: round(v, 4) if not np.isnan(v) else None
                          for k, v in prob_metrics.items()},
        "confusion_matrix": cm_dict,
    }

    # ── Save JSON ─────────────────────────────────────────────────────────
    out_path = run_dir / f"eval_{args.split}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved: {out_path}")

    # ── Print summary ─────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(f"  EVALUATION RESULTS ({args.split} set, lead={dcfg['lead']})")
    print("=" * 60)

    print(f"\n  Class distribution:")
    for cls in ["SEV", "MOD", "ND"]:
        print(f"    {cls}: {class_counts[cls]:>8,}  ({class_pcts[cls]:>5.1f}%)")

    print(f"\n  Deterministic metrics:")
    print(f"    macro_f1       : {det_metrics['macro_f1']:.4f}")
    print(f"    f1_sev         : {det_metrics['f1_sev']:.4f}")
    print(f"    f1_mod         : {det_metrics['f1_mod']:.4f}")
    print(f"    f1_nd          : {det_metrics['f1_nd']:.4f}")
    print(f"    recall_sev     : {det_metrics['recall_sev']:.4f}")
    print(f"    precision_sev  : {det_metrics['precision_sev']:.4f}")
    print(f"    accuracy       : {det_metrics['accuracy']:.4f}")
    print(f"    kappa / hss    : {det_metrics['kappa']:.4f}")
    print(f"    ets_sev        : {det_metrics['ets_sev']:.4f}")
    print(f"    csi_sev        : {det_metrics['csi_sev']:.4f}")
    print(f"    pss_sev        : {det_metrics['pss_sev']:.4f}")

    print(f"\n  Probabilistic metrics:")
    print(f"    ece_sev        : {prob_metrics['ece_sev']:.4f}")
    print(f"    bss_sev        : {prob_metrics['bss_sev']:.4f}")
    print(f"    crpss          : {prob_metrics['crpss']:.4f}")

    print(f"\n  Confusion matrix (rows=true, cols=pred):")
    labels = ["SEV", "MOD", "ND "]
    print(f"    {'':>8}  {'SEV':>8}  {'MOD':>8}  {'ND':>8}")
    for i, lbl in enumerate(labels):
        row = [int(cm[i, j]) for j in range(N_CLASSES)]
        total = sum(row)
        pcts  = [r / total * 100 if total > 0 else 0 for r in row]
        print(f"    {lbl:>8}  {row[0]:>8,}  {row[1]:>8,}  {row[2]:>8,}"
              f"   ({pcts[0]:4.1f}% {pcts[1]:4.1f}% {pcts[2]:4.1f}%)")

    print("\n" + "=" * 60)


# ── SELF-TEST ────────────────────────────────────────────────────────────────

def _self_test():
    """Smoke test with synthetic data — no real checkpoint needed."""
    import tempfile, math
    from torch.utils.data import Dataset

    torch.manual_seed(0)
    B, T, C_s, C_tc, N = 2, 6, 13, 8, 50

    class _SynDS(Dataset):
        def __len__(self): return 10
        def __getitem__(self, i):
            x_spat = torch.randn(T, C_s, N)
            x_tele = torch.randn(T, C_tc)
            m = (i % 12) + 1
            x_tele[:, 6] = math.sin(2 * math.pi * m / 12)
            x_tele[:, 7] = math.cos(2 * math.pi * m / 12)
            y = torch.randint(0, 3, (N,))
            return x_spat, x_tele, y

    # Build a tiny model, save a fake checkpoint, then evaluate
    from src.models.pixel_lstm import PixelLSTM

    model = PixelLSTM(n_spatial_ch=C_s, n_telecon_ch=C_tc, n_classes=3,
                      hidden_dim=32, num_layers=1, dropout=0.0)

    ds     = _SynDS()
    loader = DataLoader(ds, batch_size=B, shuffle=False)

    # 1. Inference
    probs, preds, targets = run_inference(model, loader, "cpu")
    assert probs.shape   == (10, N, 3), f"probs shape: {probs.shape}"
    assert preds.shape   == (10, N),    f"preds shape: {preds.shape}"
    assert targets.shape == (10, N),    f"targets shape: {targets.shape}"
    print("1. run_inference shapes: OK")

    # 2. Probabilities sum to 1
    prob_sums = probs.sum(dim=-1)
    assert torch.allclose(prob_sums, torch.ones_like(prob_sums), atol=1e-5)
    print("2. Softmax probabilities sum to 1: OK")

    # 3. Deterministic metrics
    det = compute_metrics(preds, targets)
    assert "macro_f1" in det
    assert 0.0 <= det["accuracy"] <= 1.0
    print(f"3. Deterministic metrics: macro_f1={det['macro_f1']:.4f}, acc={det['accuracy']:.4f}  OK")

    # 4. Probabilistic metrics
    clim = torch.tensor([0.069, 0.207, 0.724])
    prob = compute_probabilistic_metrics(probs, targets, clim_probs=clim)
    assert "ece_sev" in prob
    assert "bss_sev" in prob
    assert "crpss"   in prob
    print(f"4. Probabilistic metrics: ece={prob['ece_sev']:.4f}, "
          f"bss={prob['bss_sev']:.4f}, crpss={prob['crpss']:.4f}  OK")

    # 5. Confusion matrix
    pf, tf = _flatten_and_mask(preds, targets)
    cm = _confusion_matrix(pf, tf)
    assert cm.shape == (3, 3)
    assert cm.sum() == pf.numel()
    cm_d = _format_confusion_matrix(cm)
    assert len(cm_d) == 9
    print(f"5. Confusion matrix: {cm.sum().item()} pixels, 9 entries  OK")

    # 6. JSON serialization
    results = {
        "deterministic": {k: round(v, 4) for k, v in det.items()},
        "probabilistic": {k: round(v, 4) for k, v in prob.items()},
        "confusion_matrix": cm_d,
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(results, f, indent=2)
        tmp_path = f.name
    # Read back and verify
    with open(tmp_path) as f:
        loaded = json.load(f)
    assert loaded["deterministic"]["macro_f1"] == round(det["macro_f1"], 4)
    os.unlink(tmp_path)
    print("6. JSON round-trip: OK")

    print("\nAll evaluate.py checks passed.")


if __name__ == "__main__":
    # If no --run_dir provided, run self-test
    if len(sys.argv) == 1 or (len(sys.argv) == 2 and sys.argv[1] == "--self-test"):
        _self_test()
    else:
        main()

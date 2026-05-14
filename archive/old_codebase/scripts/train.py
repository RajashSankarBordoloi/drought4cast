"""
train.py
Main training entry point for drought4cast.

Usage
-----
    # Run with base config (pixel_lstm, lead=1):
    python scripts/train.py

    # Run with experiment override:
    python scripts/train.py --experiment pixel_lstm_lead3

    # Override individual values:
    python scripts/train.py --experiment pixel_lstm_lead1 --lr 5e-4 --epochs 50

    # Specify GPU:
    python scripts/train.py --device cuda:0

Outputs are written to experiments/<name>_<timestamp>/:
    config_snapshot.yaml   full merged config (for exact reproducibility)
    git_hash.txt           current git commit hash (if in a git repo)
    best_model.pt          checkpoint at best val_macro_f1
    last_model.pt          checkpoint at final epoch
    train_log.csv          per-epoch metrics log
"""

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import numpy as np
import yaml

# Ensure project root is on sys.path for imports
_SCRIPT_DIR   = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.data.dataset     import build_dataloaders
from src.models           import build_model
from src.training.trainer  import Trainer


# ── CONFIG LOADING ────────────────────────────────────────────────────────────

def _load_config(experiment: str | None) -> dict:
    """
    Load base.yaml, then deep-merge an experiment override if specified.
    """
    base_path = _PROJECT_ROOT / "configs" / "base.yaml"
    with open(base_path) as f:
        cfg = yaml.safe_load(f)

    if experiment:
        exp_path = _PROJECT_ROOT / "configs" / "experiments" / f"{experiment}.yaml"
        if not exp_path.exists():
            raise FileNotFoundError(f"Experiment config not found: {exp_path}")
        with open(exp_path) as f:
            overrides = yaml.safe_load(f) or {}
        cfg = _deep_merge(cfg, overrides)

    return cfg


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base (override wins on conflicts)."""
    merged = base.copy()
    for k, v in override.items():
        if k in merged and isinstance(merged[k], dict) and isinstance(v, dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def _apply_cli_overrides(cfg: dict, args: argparse.Namespace) -> dict:
    """Apply CLI flag overrides to the merged config."""
    if args.lr is not None:
        cfg["training"]["lr"] = args.lr
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["data"]["batch_size"] = args.batch_size
    if args.seed is not None:
        cfg["experiment"]["seed"] = args.seed
    return cfg


# ── REPRODUCIBILITY ──────────────────────────────────────────────────────────

def _set_seed(seed: int):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _get_git_hash() -> str:
    """Return short git hash, or 'no-git' if not in a repo."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
            cwd=str(_PROJECT_ROOT),
        )
        return result.stdout.strip() if result.returncode == 0 else "no-git"
    except Exception:
        return "no-git"


# ── OUTPUT DIRECTORY ─────────────────────────────────────────────────────────

def _create_run_dir(cfg: dict) -> Path:
    """
    Create a timestamped run directory under experiments/.

    Format: experiments/<experiment_name>_YYYYMMDD_HHMMSS/
    """
    exp_name  = cfg["experiment"]["name"]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir   = _PROJECT_ROOT / "experiments" / f"{exp_name}_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _save_run_metadata(run_dir: Path, cfg: dict):
    """Write config snapshot and git hash to the run directory."""
    with open(run_dir / "config_snapshot.yaml", "w") as f:
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)

    git_hash = _get_git_hash()
    (run_dir / "git_hash.txt").write_text(git_hash + "\n")


# ── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train a drought4cast model")
    parser.add_argument("--experiment", type=str, default=None,
                        help="Name of experiment config (without .yaml)")
    parser.add_argument("--device", type=str, default=None,
                        help="Device: cpu, cuda, cuda:0, etc.")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    # ── Config ────────────────────────────────────────────────────────────
    cfg = _load_config(args.experiment)
    cfg = _apply_cli_overrides(cfg, args)

    # ── Device ────────────────────────────────────────────────────────────
    if args.device:
        device = args.device
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    # ── Seed ──────────────────────────────────────────────────────────────
    seed = cfg["experiment"]["seed"]
    _set_seed(seed)

    # ── Print header ──────────────────────────────────────────────────────
    print("=" * 60)
    print(f"  drought4cast training")
    print(f"  model      : {cfg['model']['type']}")
    print(f"  experiment : {cfg['experiment']['name']}")
    print(f"  device     : {device}")
    print(f"  seed       : {seed}")
    print("=" * 60)

    # ── Data ──────────────────────────────────────────────────────────────
    data_dir = Path(os.environ.get(
        "DROUGHT4CAST_DATA", _PROJECT_ROOT / "data"
    ))
    npz_path = data_dir / "processed" / cfg["data"]["npz_file"]

    if not npz_path.exists():
        print(f"\n  ERROR: Data file not found: {npz_path}")
        print("  Run preprocess.py first, or set DROUGHT4CAST_DATA env var.")
        sys.exit(1)

    dcfg = cfg["data"]
    train_loader, val_loader, _test_loader, class_weights = build_dataloaders(
        npz_path,
        seq_len     = dcfg["seq_len"],
        lead        = dcfg["lead"],
        batch_size  = dcfg["batch_size"],
        num_workers = dcfg["num_workers"],
        pin_memory  = dcfg["pin_memory"],
        device      = device,
    )

    # ── Model ─────────────────────────────────────────────────────────────
    model = build_model(cfg, npz_path=npz_path)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n  Model: {cfg['model']['type']}  ({n_params:,} params)")

    # ── Output directory ──────────────────────────────────────────────────
    run_dir = _create_run_dir(cfg)
    _save_run_metadata(run_dir, cfg)
    print(f"  Run dir: {run_dir}")

    # ── Train ─────────────────────────────────────────────────────────────
    t0 = time.time()

    trainer = Trainer(
        model         = model,
        train_loader  = train_loader,
        val_loader    = val_loader,
        config        = cfg,
        class_weights = class_weights,
        output_dir    = run_dir,
        device        = device,
    )
    best_metrics = trainer.train()

    elapsed = time.time() - t0
    minutes = elapsed / 60.0

    # ── Results summary ───────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  RESULTS")
    print("=" * 60)
    print(f"  Best epoch       : {best_metrics.get('epoch', '?')}")
    print(f"  val_macro_f1     : {best_metrics.get('macro_f1', 0):.4f}")
    print(f"  val_f1_sev       : {best_metrics.get('f1_sev', 0):.4f}")
    print(f"  val_f1_mod       : {best_metrics.get('f1_mod', 0):.4f}")
    print(f"  val_f1_nd        : {best_metrics.get('f1_nd', 0):.4f}")
    print(f"  val_recall_sev   : {best_metrics.get('recall_sev', 0):.4f}")
    print(f"  val_hss          : {best_metrics.get('hss', 0):.4f}")
    print(f"  val_ets_sev      : {best_metrics.get('ets_sev', 0):.4f}")
    print(f"  Training time    : {minutes:.1f} min")
    print(f"  Outputs          : {run_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()

"""
hp_sweep.py
Hyperparameter sweep for drought4cast DL models.

Trains each configuration once (seed=42) and evaluates on the VALIDATION set.
The best config by val_hss is reported. Then use multiseed_train.py with
that config for final test-set results with mean +/- std.

Usage
-----
    # Sweep PixelLSTM hyperparameters:
    python scripts/hp_sweep.py --experiment pixel_lstm_lead1

    # Sweep ConvLSTM:
    python scripts/hp_sweep.py --experiment convlstm_lead1

    # Custom sweep (override defaults):
    python scripts/hp_sweep.py --experiment pixel_lstm_lead1 --lr 1e-4 5e-4 1e-3 --hidden_dim 128 256

Output
------
    experiments/<experiment>_sweep_<timestamp>/
        config_001/         run dir for first config
        config_002/         run dir for second config
        ...
        sweep_results.json  all configs + val metrics, sorted by val_hss
"""

import argparse
import itertools
import json
import os
import subprocess
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

_SCRIPT_DIR   = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent

# ── DEFAULT SWEEP GRIDS ──────────────────────────────────────────────────────
# These are the key hyperparameters that matter most.
# Keep the grid small — each config takes ~6-12 min on GPU.

SWEEP_GRIDS = {
    "pixel_lstm": {
        "lr":         [5e-4, 1e-3, 2e-3],
        "hidden_dim": [128, 256],
        "dropout":    [0.2, 0.3, 0.4],
        "num_layers": [2],
    },
    "pixel_gru": {
        "lr":         [5e-4, 1e-3, 2e-3],
        "hidden_dim": [128, 256],
        "dropout":    [0.2, 0.3, 0.4],
        "num_layers": [2],
    },
    "pixel_tcn": {
        "lr":         [5e-4, 1e-3, 2e-3],
        "d_model":    [64, 128],
        "dropout":    [0.1, 0.2, 0.3],
        "n_layers":   [4],
    },
    "patch_tst": {
        "lr":         [5e-4, 1e-3, 2e-3],
        "d_model":    [32, 64],
        "dropout":    [0.05, 0.1, 0.2],
        "n_layers":   [2],
    },
    "pixel_mamba": {
        "lr":         [5e-4, 1e-3, 2e-3],
        "d_model":    [64, 128],
        "dropout":    [0.05, 0.1, 0.2],
        "d_state":    [16],
    },
    "convlstm": {
        "lr":         [5e-4, 1e-3, 2e-3],
        "hidden_dim": [32, 64],
        "dropout":    [0.2, 0.3],
        "kernel_size": [3],
        "num_layers": [2],
    },
    "drought_mamba": {
        "lr":        [5e-4, 1e-3],
        "d_model":   [64, 128],
        "d_spatial": [32, 64],
        "dropout":   [0.2, 0.3],
    },
}


def build_sweep_configs(model_type: str, cli_overrides: dict) -> list[dict]:
    """
    Build list of hyperparam dicts from either CLI overrides or default grid.
    """
    if cli_overrides:
        grid = cli_overrides
    elif model_type in SWEEP_GRIDS:
        grid = SWEEP_GRIDS[model_type]
    else:
        grid = {"lr": [5e-4, 1e-3, 2e-3]}

    # Build cartesian product
    keys = sorted(grid.keys())
    values = [grid[k] for k in keys]
    configs = []
    for combo in itertools.product(*values):
        configs.append(dict(zip(keys, combo)))

    return configs


def run_config_with_temp_yaml(
    base_experiment: str | None,
    hp: dict,
    config_dir: Path,
    device: str | None,
    model_type: str,
    train_timeout_sec: int = 3600,
    eval_timeout_sec: int = 600,
) -> tuple[dict | None, str]:
    """
    Create a temporary experiment yaml with the given hyperparams,
    run training + val evaluation, return (results, status).
    status values: ok, train_timeout, train_failed, run_dir_missing,
    eval_timeout, eval_failed, eval_json_missing.
    """
    import yaml

    # Load base experiment config (or base.yaml)
    configs_dir = _PROJECT_ROOT / "configs"
    if base_experiment:
        exp_path = configs_dir / "experiments" / f"{base_experiment}.yaml"
        if exp_path.exists():
            with open(exp_path) as f:
                exp_cfg = yaml.safe_load(f) or {}
        else:
            exp_cfg = {}
    else:
        exp_cfg = {}

    # Apply hyperparams to the config
    if "model" not in exp_cfg:
        exp_cfg["model"] = {}
    if "training" not in exp_cfg:
        exp_cfg["training"] = {}

    exp_cfg["model"]["type"] = model_type

    # Model hyperparams — covers all Tier 1/2/3 model args
    for k in [
        "hidden_dim", "num_layers", "dropout", "kernel_size",
        "d_model", "n_layers", "d_state", "d_conv", "expand",
        "patch_len", "stride", "n_heads", "d_ff",
        "d_spatial", "d_embed", "recent_steps",          # DroughtMamba HPs
    ]:
        if k in hp:
            exp_cfg["model"][k] = hp[k]

    # Training hyperparams
    for k in ["lr", "weight_decay", "focal_gamma", "warmup_epochs"]:
        if k in hp:
            exp_cfg["training"][k] = hp[k]

    # Unique experiment name
    hp_str = "_".join(f"{k}{v}" for k, v in sorted(hp.items()))
    exp_name = f"sweep_{model_type}_{hp_str}"
    if "experiment" not in exp_cfg:
        exp_cfg["experiment"] = {}
    exp_cfg["experiment"]["name"] = exp_name

    # Write temporary yaml (unique name to avoid race conditions)
    temp_yaml = configs_dir / "experiments" / f"_sweep_{uuid.uuid4().hex[:8]}.yaml"
    with open(temp_yaml, "w") as f:
        yaml.dump(exp_cfg, f, default_flow_style=False, sort_keys=False)

    try:
        # Train
        cmd = [
            sys.executable, str(_SCRIPT_DIR / "train.py"),
            "--experiment", temp_yaml.stem,
            "--seed", "42",
        ]
        if device:
            cmd += ["--device", device]

        try:
            result = subprocess.run(
                cmd, cwd=str(_PROJECT_ROOT),
                capture_output=True, text=True, timeout=train_timeout_sec,
            )
        except subprocess.TimeoutExpired:
            print(f"    TRAIN TIMEOUT after {train_timeout_sec}s")
            return None, "train_timeout"

        if result.returncode != 0:
            print(f"    TRAIN FAILED:\n{result.stderr[-500:]}")
            return None, "train_failed"

        # Parse run_dir
        run_dir = None
        for line in result.stdout.split("\n"):
            if "Run dir:" in line:
                run_dir = Path(line.split("Run dir:")[-1].strip())
                break

        if run_dir is None or not run_dir.exists():
            print(f"    ERROR: Could not find run_dir")
            return None, "run_dir_missing"

        # Move to config_dir
        if config_dir.exists():
            import shutil
            shutil.rmtree(config_dir)
        run_dir.rename(config_dir)

        # Evaluate on VAL
        eval_cmd = [
            sys.executable, str(_SCRIPT_DIR / "evaluate.py"),
            "--run_dir", str(config_dir),
            "--split", "val",
        ]
        if device:
            eval_cmd += ["--device", device]

        try:
            eval_result = subprocess.run(
                eval_cmd, cwd=str(_PROJECT_ROOT),
                capture_output=True, text=True, timeout=eval_timeout_sec,
            )
        except subprocess.TimeoutExpired:
            print(f"    EVAL TIMEOUT after {eval_timeout_sec}s")
            return None, "eval_timeout"

        if eval_result.returncode != 0:
            print(f"    EVAL FAILED:\n{eval_result.stderr[-500:]}")
            return None, "eval_failed"

        eval_json = config_dir / "eval_val.json"
        if eval_json.exists():
            with open(eval_json) as f:
                return json.load(f), "ok"
        return None, "eval_json_missing"

    finally:
        # Clean up temp yaml
        if temp_yaml.exists():
            try:
                temp_yaml.unlink()
            except PermissionError:
                print(f"    WARNING: could not delete temp yaml: {temp_yaml}")


def main():
    parser = argparse.ArgumentParser(description="Hyperparameter sweep for drought4cast")
    parser.add_argument("--experiment", type=str, default=None,
                        help="Base experiment config to sweep over")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--train_timeout_sec", type=int, default=3600,
                        help="Per-config training timeout in seconds (default 3600)")
    parser.add_argument("--eval_timeout_sec", type=int, default=600,
                        help="Per-config evaluation timeout in seconds (default 600)")
    # Allow specifying sweep values per hyperparam
    parser.add_argument("--lr",         type=float, nargs="+", default=None)
    parser.add_argument("--hidden_dim", type=int,   nargs="+", default=None)
    parser.add_argument("--dropout",    type=float, nargs="+", default=None)
    parser.add_argument("--num_layers", type=int,   nargs="+", default=None)
    parser.add_argument("--kernel_size", type=int,  nargs="+", default=None)
    args = parser.parse_args()

    # Determine model type from experiment config
    import yaml
    if args.experiment:
        exp_path = _PROJECT_ROOT / "configs" / "experiments" / f"{args.experiment}.yaml"
        if exp_path.exists():
            with open(exp_path) as f:
                exp_cfg = yaml.safe_load(f) or {}
            model_type = exp_cfg.get("model", {}).get("type", "pixel_lstm")
        else:
            model_type = "pixel_lstm"
    else:
        base_path = _PROJECT_ROOT / "configs" / "base.yaml"
        with open(base_path) as f:
            base_cfg = yaml.safe_load(f)
        model_type = base_cfg["model"]["type"]

    # Build CLI override grid (if any args provided)
    cli_grid = {}
    if args.lr:         cli_grid["lr"] = args.lr
    if args.hidden_dim: cli_grid["hidden_dim"] = args.hidden_dim
    if args.dropout:    cli_grid["dropout"] = args.dropout
    if args.num_layers: cli_grid["num_layers"] = args.num_layers
    if args.kernel_size: cli_grid["kernel_size"] = args.kernel_size

    configs = build_sweep_configs(model_type, cli_grid if cli_grid else None)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = _PROJECT_ROOT / "experiments" / f"{model_type}_sweep_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print(f"  Hyperparameter Sweep")
    print(f"  model      : {model_type}")
    print(f"  experiment : {args.experiment or 'base'}")
    print(f"  configs    : {len(configs)}")
    print(f"  timeouts   : train={args.train_timeout_sec}s, eval={args.eval_timeout_sec}s")
    print(f"  output     : {output_dir}")
    print("=" * 60)

    for i, hp in enumerate(configs):
        print(f"\n  Config {i+1}/{len(configs)}: {hp}")

    t0 = time.time()
    results = []

    for i, hp in enumerate(configs):
        config_dir = output_dir / f"config_{i+1:03d}"
        print(f"\n{'='*60}")
        print(f"  [{i+1}/{len(configs)}] {hp}")
        print(f"{'='*60}")

        eval_data, status = run_config_with_temp_yaml(
            args.experiment, hp, config_dir, args.device, model_type,
            train_timeout_sec=args.train_timeout_sec,
            eval_timeout_sec=args.eval_timeout_sec,
        )

        if eval_data is not None:
            val_macro_f1 = eval_data["deterministic"]["macro_f1"]
            val_f1_sev   = eval_data["deterministic"]["f1_sev"]
            val_hss      = eval_data["deterministic"]["hss"]
            print(f"    val_macro_f1={val_macro_f1:.4f}  "
                  f"f1_sev={val_f1_sev:.4f}  hss={val_hss:.4f}")
            results.append({
                "config_idx": i + 1,
                "hyperparams": hp,
                "val_metrics": eval_data["deterministic"],
                "val_prob_metrics": eval_data["probabilistic"],
            })
        else:
            print(f"    FAILED ({status}) — skipping")
            results.append({
                "config_idx": i + 1,
                "hyperparams": hp,
                "val_metrics": None,
                "status": status,
            })

    elapsed = (time.time() - t0) / 60.0

    # ── Sort by val_hss ───────────────────────────────────────────────────
    valid_results = [r for r in results if r.get("val_metrics") is not None]
    valid_results.sort(key=lambda r: r["val_metrics"]["hss"], reverse=True)
    status_counts: dict[str, int] = {}
    for r in results:
        if r.get("val_metrics") is None:
            s = r.get("status", "failed")
            status_counts[s] = status_counts.get(s, 0) + 1

    # ── Save ──────────────────────────────────────────────────────────────
    sweep_output = {
        "model_type":   model_type,
        "experiment":   args.experiment,
        "n_configs":    len(configs),
        "n_succeeded":  len(valid_results),
        "status_counts": status_counts,
        "total_time_min": round(elapsed, 1),
        "ranked_results": valid_results,
        "all_results":    results,
    }
    sweep_path = output_dir / "sweep_results.json"
    with open(sweep_path, "w") as f:
        json.dump(sweep_output, f, indent=2)

    # ── Print ranking ─────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print(f"  SWEEP RESULTS — ranked by val_hss  ({len(valid_results)}/{len(configs)} succeeded)")
    print("=" * 80)
    print(f"  {'Rank':>4}  {'macro_f1':>9}  {'f1_sev':>8}  {'hss':>8}  Config")
    print("  " + "-" * 72)
    for rank, r in enumerate(valid_results, 1):
        d = r["val_metrics"]
        hp_str = ", ".join(f"{k}={v}" for k, v in sorted(r["hyperparams"].items()))
        print(f"  {rank:>4}  {d['macro_f1']:>9.4f}  {d['f1_sev']:>8.4f}  "
              f"{d['hss']:>8.4f}  {hp_str}")

    if valid_results:
        best = valid_results[0]
        print(f"\n  BEST CONFIG: {best['hyperparams']}")
        print(f"  val_hss = {best['val_metrics']['hss']:.4f}")

        # Auto-save best config yaml for direct use with multiseed_train.py
        # File: configs/experiments/<model_type>_best_sweep.yaml
        best_yaml_path = (
            _PROJECT_ROOT / "configs" / "experiments"
            / f"{model_type}_best_sweep.yaml"
        )
        import yaml
        # Load base experiment config (same logic as run_config_with_temp_yaml)
        base_exp_cfg: dict = {}
        if args.experiment:
            exp_path = _PROJECT_ROOT / "configs" / "experiments" / f"{args.experiment}.yaml"
            if exp_path.exists():
                with open(exp_path) as f:
                    base_exp_cfg = yaml.safe_load(f) or {}

        if "model" not in base_exp_cfg:
            base_exp_cfg["model"] = {}
        if "training" not in base_exp_cfg:
            base_exp_cfg["training"] = {}

        base_exp_cfg["model"]["type"] = model_type
        best_hp = best["hyperparams"]

        model_hp_keys = {
            "hidden_dim", "num_layers", "dropout", "kernel_size",
            "d_model", "n_layers", "d_state", "d_conv", "expand",
            "patch_len", "stride", "n_heads", "d_ff",
        }
        training_hp_keys = {"lr", "weight_decay", "focal_gamma", "warmup_epochs"}

        for k, v in best_hp.items():
            if k in model_hp_keys:
                base_exp_cfg["model"][k] = v
            elif k in training_hp_keys:
                base_exp_cfg["training"][k] = v
        if "experiment" not in base_exp_cfg:
            base_exp_cfg["experiment"] = {}
        base_exp_cfg["experiment"]["name"] = f"{model_type}_best_sweep"
        base_exp_cfg["_sweep_meta"] = {
            "source_sweep": str(sweep_path),
            "val_hss": best["val_metrics"]["hss"],
        }

        with open(best_yaml_path, "w") as f:
            yaml.dump(base_exp_cfg, f, default_flow_style=False, sort_keys=False)
        print(f"  Best config saved: {best_yaml_path}")
        print(f"  → run: python scripts/multiseed_train.py"
              f" --experiment {model_type}_best_sweep --seeds 5")

    print(f"\n  Total time: {elapsed:.1f} min")
    print(f"  Results: {sweep_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()

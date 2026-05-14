"""
multiseed_train.py
Train a model with multiple seeds and aggregate results.

Runs scripts/train.py N times with different seeds, evaluates each on the
test set, then reports mean +/- std for all metrics — the standard for
publication-quality results.

Usage
-----
    # Default: 5 seeds (42,43,44,45,46), pixel_lstm lead-1
    python scripts/multiseed_train.py --experiment pixel_lstm_lead1

    # Custom seeds:
    python scripts/multiseed_train.py --experiment convlstm_lead1 --seeds 0 1 2 3 4

    # 3 seeds with custom args forwarded to train.py:
    python scripts/multiseed_train.py --experiment pixel_lstm_lead1 --seeds 42 43 44 --lr 5e-4

Output
------
    experiments/<experiment>_multiseed_<timestamp>/
        seed_42/                run dir for seed 42
        seed_43/                run dir for seed 43
        ...
        summary.json            per-seed + aggregated mean/std metrics
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

_SCRIPT_DIR   = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent


def run_single_seed(
    experiment: str | None,
    seed: int,
    output_dir: Path,
    extra_args: list[str],
    device: str | None,
) -> dict | None:
    """
    Run train.py + evaluate.py for a single seed.
    Returns the eval_test.json dict, or None on failure.
    """
    seed_dir = output_dir / f"seed_{seed}"

    # ── Train ─────────────────────────────────────────────────────────────
    cmd = [
        sys.executable, str(_SCRIPT_DIR / "train.py"),
        "--seed", str(seed),
    ]
    if experiment:
        cmd += ["--experiment", experiment]
    if device:
        cmd += ["--device", device]
    cmd += extra_args

    print(f"\n{'='*60}")
    print(f"  Seed {seed}: Training")
    print(f"{'='*60}")

    result = subprocess.run(
        cmd, cwd=str(_PROJECT_ROOT),
        capture_output=True, text=True, timeout=3600,
    )

    if result.returncode != 0:
        print(f"  FAILED (seed {seed}):\n{result.stderr[-500:]}")
        return None

    # Parse run_dir from train.py output
    run_dir = None
    for line in result.stdout.split("\n"):
        if "Run dir:" in line:
            run_dir = Path(line.split("Run dir:")[-1].strip())
            break

    if run_dir is None or not run_dir.exists():
        print(f"  ERROR: Could not find run_dir in train.py output")
        print(result.stdout[-500:])
        return None

    # Move run dir into our multiseed directory
    target = seed_dir
    if target.exists():
        import shutil
        shutil.rmtree(target)
    run_dir.rename(target)

    print(result.stdout)

    # ── Temperature scaling on val set ────────────────────────────────────
    # Fit scalar T before touching the test set. evaluate.py will auto-load
    # temperature.json and apply T during inference. Non-fatal: if scaling
    # fails, the pipeline degrades gracefully to T=1.0 (uncalibrated).
    print(f"  Seed {seed}: Fitting temperature on val set...")
    temp_cmd = [
        sys.executable, str(_SCRIPT_DIR / "temperature_scale.py"),
        "--run_dir", str(target),
    ]
    if device:
        temp_cmd += ["--device", device]

    temp_result = subprocess.run(
        temp_cmd, cwd=str(_PROJECT_ROOT),
        capture_output=True, text=True, timeout=300,
    )
    if temp_result.returncode != 0:
        print(f"  WARNING: Temperature scaling failed (seed {seed}), "
              f"proceeding with T=1.0\n{temp_result.stderr[-300:]}")
    else:
        print(temp_result.stdout)

    # ── Evaluate on test set ──────────────────────────────────────────────
    print(f"  Seed {seed}: Evaluating on test set...")
    eval_cmd = [
        sys.executable, str(_SCRIPT_DIR / "evaluate.py"),
        "--run_dir", str(target),
        "--split", "test",
    ]
    if device:
        eval_cmd += ["--device", device]

    eval_result = subprocess.run(
        eval_cmd, cwd=str(_PROJECT_ROOT),
        capture_output=True, text=True, timeout=600,
    )

    if eval_result.returncode != 0:
        print(f"  Evaluation FAILED (seed {seed}):\n{eval_result.stderr[-500:]}")
        return None

    print(eval_result.stdout)

    # ── Load eval results ─────────────────────────────────────────────────
    eval_json = target / "eval_test.json"
    if not eval_json.exists():
        print(f"  ERROR: eval_test.json not found in {target}")
        return None

    with open(eval_json) as f:
        return json.load(f)


def aggregate_results(all_results: list[dict], seeds: list[int]) -> dict:
    """
    Compute mean +/- std across seeds for all metrics.
    """
    det_keys  = list(all_results[0]["deterministic"].keys())
    prob_keys = list(all_results[0]["probabilistic"].keys())

    agg = {"n_seeds": len(seeds), "seeds": seeds}

    for section, keys in [("deterministic", det_keys), ("probabilistic", prob_keys)]:
        agg[section] = {}
        for k in keys:
            values = []
            for r in all_results:
                v = r[section].get(k)
                if v is not None:
                    values.append(v)
            if values:
                agg[section][k] = {
                    "mean": round(float(np.mean(values)), 4),
                    "std":  round(float(np.std(values)), 4),
                    "min":  round(float(np.min(values)), 4),
                    "max":  round(float(np.max(values)), 4),
                    "values": [round(v, 4) for v in values],
                }
            else:
                agg[section][k] = {"mean": None, "std": None}

    return agg


def print_summary(agg: dict):
    """Print a formatted mean +/- std summary."""
    print("\n" + "=" * 70)
    print(f"  MULTI-SEED SUMMARY  ({agg['n_seeds']} seeds: {agg['seeds']})")
    print("=" * 70)

    print("\n  Deterministic metrics:")
    for k, v in agg["deterministic"].items():
        if v["mean"] is not None:
            print(f"    {k:<18} : {v['mean']:.4f} +/- {v['std']:.4f}  "
                  f"[{v['min']:.4f}, {v['max']:.4f}]")

    print("\n  Probabilistic metrics:")
    for k, v in agg["probabilistic"].items():
        if v["mean"] is not None:
            print(f"    {k:<18} : {v['mean']:.4f} +/- {v['std']:.4f}  "
                  f"[{v['min']:.4f}, {v['max']:.4f}]")

    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Multi-seed training for drought4cast",
        # Allow unknown args to be forwarded to train.py
    )
    parser.add_argument("--experiment", type=str, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--device", type=str, default=None)
    args, extra = parser.parse_known_args()

    exp_name  = args.experiment or "baseline"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = _PROJECT_ROOT / "experiments" / f"{exp_name}_multiseed_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print(f"  Multi-seed training")
    print(f"  experiment : {exp_name}")
    print(f"  seeds      : {args.seeds}")
    print(f"  output     : {output_dir}")
    if extra:
        print(f"  extra args : {extra}")
    print("=" * 60)

    t0 = time.time()
    all_results = []
    failed_seeds = []

    for seed in args.seeds:
        result = run_single_seed(
            args.experiment, seed, output_dir, extra, args.device,
        )
        if result is not None:
            all_results.append(result)
        else:
            failed_seeds.append(seed)

    elapsed = (time.time() - t0) / 60.0

    if not all_results:
        print("\n  ERROR: All seeds failed!")
        sys.exit(1)

    # ── Aggregate ─────────────────────────────────────────────────────────
    successful_seeds = [s for s in args.seeds if s not in failed_seeds]
    agg = aggregate_results(all_results, successful_seeds)

    # ── Save ──────���───────────────────────────────────────────────────────
    summary = {
        "experiment":    exp_name,
        "seeds":         args.seeds,
        "failed_seeds":  failed_seeds,
        "total_time_min": round(elapsed, 1),
        "per_seed_results": {
            str(seed): all_results[i]
            for i, seed in enumerate(successful_seeds)
        },
        "aggregated": agg,
    }
    summary_path = output_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n  Total time: {elapsed:.1f} min")
    if failed_seeds:
        print(f"  Failed seeds: {failed_seeds}")
    print(f"  Summary saved: {summary_path}")

    print_summary(agg)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Permutation feature importance for mamba_dual (5 seeds × 3 leads).

Two panels:
  1. Group-level ΔHSS: 8 semantic channel groups.
  2. Individual TC ΔHSS: 6 TC channels (ONI, IOD, PDO, MJO1/2/3) — answers H7.

Outputs:
  experiments/feature_importance/permutation_importance.json
  experiments/feature_importance/permutation_importance.png

Usage:
  python scripts/feature_importance.py [--n_repeats 3] [--device cuda]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from config import CRISPConfig
from models.drought_mamba import DroughtMamba
from data.dataset import DroughtDataset
from data.calibration import fit_temperature, apply_temperature
from training.metrics import hss

# ── Constants ─────────────────────────────────────────────────────────────────

SEEDS = [42, 43, 44, 45, 46]
LEADS = [1, 2, 3]
NPZ   = "data/processed/preprocessed_data_seq_len_6.npz"

GROUPS: dict[str, list[int]] = {
    "spatial_weather":  list(range(0, 9)),
    "wind_direction":   list(range(9, 13)),
    "drought_history":  list(range(13, 16)),
    "smp_persistence":  [16],
    "tc_all":           list(range(17, 23)),
    "forecast_month":   list(range(23, 25)),
    "input_month":      list(range(25, 27)),
    "coordinates":      list(range(27, 31)),
}

TC_CHANNELS: dict[str, list[int]] = {
    "oni":  [17],
    "iod":  [18],
    "pdo":  [19],
    "mjo1": [20],
    "mjo2": [21],
    "mjo3": [22],
}

GROUP_LABELS = {
    "spatial_weather": "Spatial weather\n(ch 0–8)",
    "wind_direction":  "Wind direction\n(ch 9–12)",
    "drought_history": "Drought class\nhistory (ch 13–15)",
    "smp_persistence": "SMP persistence\n(ch 16)",
    "tc_all":          "TC indices (all)\n(ch 17–22)",
    "forecast_month":  "Forecast month\n(ch 23–24)",
    "input_month":     "Input month\n(ch 25–26)",
    "coordinates":     "Coordinates\n(ch 27–30)",
}

TC_LABELS = {
    "oni": "ONI\n(El Niño)", "iod": "IOD", "pdo": "PDO",
    "mjo1": "MJO RMM1", "mjo2": "MJO RMM2", "mjo3": "MJO RMM3",
}


def ckpt_path(seed: int, lead: int) -> str:
    if lead == 1:
        return f"checkpoints/mamba_dual_seed_{seed}/best_model.pt"
    return f"checkpoints/mamba_dual_lead{lead}_seed_{seed}/best_model.pt"


def build_cfg(lead: int) -> CRISPConfig:
    cfg = CRISPConfig()
    cfg.lead          = lead
    cfg.dual_stream   = True
    cfg.patch_spatial = False
    cfg.spatial_mamba = False
    return cfg


# ── Core helpers ──────────────────────────────────────────────────────────────

def preload_dataset(dataset) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Load all (x, y) pairs into memory. Returns (xs, ys) lists."""
    xs, ys = [], []
    for i in range(len(dataset)):
        x, y = dataset[i]
        xs.append(x)
        ys.append(y)
    return xs, ys


def _apply_permutation(
    xs: list[torch.Tensor],
    perm: list[int],
    channels: list[int],
) -> list[torch.Tensor]:
    """
    Return new list where xs_perm[i][channels] = xs[perm[i]][channels].
    All other channels are unchanged. Does not modify xs in place.
    """
    result = []
    for i, x in enumerate(xs):
        x_perm = x.clone()
        x_perm[channels] = xs[perm[i]][channels]
        result.append(x_perm)
    return result


@torch.no_grad()
def eval_hss(model, xs: list[torch.Tensor], ys: list[torch.Tensor],
             T, device: str) -> float:
    """Run inference on pre-loaded (xs, ys), return calibrated HSS."""
    all_logits, all_targets = [], []
    for x, y in zip(xs, ys):
        logits = model(x.unsqueeze(0).to(device))["logits"]   # (1, 3, H, W)
        all_logits.append(apply_temperature(logits, T).cpu())
        all_targets.append(y.unsqueeze(0))
    return hss(torch.cat(all_logits), torch.cat(all_targets))


@torch.no_grad()
def permuted_hss(model, xs: list[torch.Tensor], ys: list[torch.Tensor],
                 T, device: str, channels: list[int],
                 n_repeats: int = 3) -> float:
    """
    Mean HSS over n_repeats random channel permutations.
    Each repeat: xs_perm[i][channels] = xs[perm[i]][channels]
    where perm is a random permutation of sample indices.
    """
    n = len(xs)
    scores = []
    for _ in range(n_repeats):
        perm = torch.randperm(n).tolist()
        xs_perm = _apply_permutation(xs, perm, channels)
        scores.append(eval_hss(model, xs_perm, ys, T, device))
    return float(np.mean(scores))


# ── Computation ───────────────────────────────────────────────────────────────

def compute_importance(n_repeats: int, device: str) -> dict:
    """
    Returns nested dict:
      results[lead][seed] = {
          "baseline": float,
          "groups": {group_name: float},   # permuted HSS (NOT delta yet)
          "tc":     {tc_name: float},
      }
    """
    results: dict[int, list[dict]] = {L: [] for L in LEADS}

    for lead in LEADS:
        print(f"\n{'='*60}\nLead = {lead}\n{'='*60}")
        cfg     = build_cfg(lead)
        test_ds = DroughtDataset(NPZ, cfg, "test")
        val_ds  = DroughtDataset(NPZ, cfg, "val")

        print(f"  Pre-loading {len(test_ds)} test samples …", flush=True)
        xs, ys = preload_dataset(test_ds)

        for seed in SEEDS:
            print(f"\n  seed={seed}", flush=True)

            # Load model + calibration temperature
            model = DroughtMamba(cfg).to(device)
            ck    = torch.load(ckpt_path(seed, lead),
                               map_location=device, weights_only=False)
            # Deployed mamba_dual checkpoints predate the (unused-at-inference)
            # cascade_head, so load non-strictly — but guard that the ONLY
            # mismatch is cascade_head, never a silently-wrong architecture.
            missing, unexpected = model.load_state_dict(ck["model_state"],
                                                        strict=False)
            assert not unexpected, f"unexpected keys: {unexpected}"
            assert all(k.startswith("cascade_head") for k in missing), \
                f"unexpected missing keys: {missing}"
            model.eval()

            val_loader = DataLoader(val_ds, batch_size=4,
                                    shuffle=False, num_workers=0)
            T = fit_temperature(model, val_loader, device)
            print(f"    T={T:.3f}", flush=True)

            # Baseline
            base = eval_hss(model, xs, ys, T, device)
            print(f"    baseline HSS = {base:.4f}", flush=True)

            # Group permutations
            group_scores: dict[str, float] = {}
            for name, channels in GROUPS.items():
                score = permuted_hss(model, xs, ys, T, device,
                                     channels, n_repeats)
                delta = base - score
                group_scores[name] = score
                print(f"    {name:20s}  perm_HSS={score:.4f}  ΔHSS={delta:+.4f}",
                      flush=True)

            # Individual TC permutations
            tc_scores: dict[str, float] = {}
            for name, channels in TC_CHANNELS.items():
                score = permuted_hss(model, xs, ys, T, device,
                                     channels, n_repeats)
                delta = base - score
                tc_scores[name] = score
                print(f"    tc/{name:16s}  perm_HSS={score:.4f}  ΔHSS={delta:+.4f}",
                      flush=True)

            results[lead].append({
                "seed":     seed,
                "T":        T,
                "baseline": base,
                "groups":   group_scores,
                "tc":       tc_scores,
            })

    return results


def save_json(results: dict, out_path: Path) -> None:
    """Compute ΔHSS stats and save to JSON."""
    summary: dict = {}
    for lead, seed_rows in results.items():
        bases   = np.array([r["baseline"] for r in seed_rows])
        g_names = list(GROUPS.keys())
        t_names = list(TC_CHANNELS.keys())

        group_delta: dict[str, dict] = {}
        for name in g_names:
            deltas = bases - np.array([r["groups"][name] for r in seed_rows])
            group_delta[name] = {
                "mean": float(deltas.mean()),
                "std":  float(deltas.std(ddof=1) if len(deltas) > 1 else 0.0),
                "per_seed": deltas.tolist(),
            }

        tc_delta: dict[str, dict] = {}
        for name in t_names:
            deltas = bases - np.array([r["tc"][name] for r in seed_rows])
            tc_delta[name] = {
                "mean": float(deltas.mean()),
                "std":  float(deltas.std(ddof=1) if len(deltas) > 1 else 0.0),
                "per_seed": deltas.tolist(),
            }

        summary[str(lead)] = {
            "baseline_mean": float(bases.mean()),
            "baseline_std":  float(bases.std(ddof=1) if len(bases) > 1 else 0.0),
            "groups": group_delta,
            "tc":     tc_delta,
        }

    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved: {out_path}")


# ── Plotting ──────────────────────────────────────────────────────────────────

LEAD_COLORS = {1: "#2166ac", 2: "#4dac26", 3: "#d6604d"}


def plot_two_panel(json_path: Path, out_png: Path) -> None:
    with open(json_path) as f:
        summary = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # ── Panel 1: Group importance ─────────────────────────────────────────────
    ax = axes[0]
    g_names = list(GROUPS.keys())
    # Sort by lead=1 mean ΔHSS descending
    g_order = sorted(g_names,
                     key=lambda n: summary["1"]["groups"][n]["mean"],
                     reverse=True)
    y_pos   = np.arange(len(g_order))
    bar_h   = 0.22
    offsets = [-bar_h, 0, bar_h]

    for k, lead in enumerate([1, 2, 3]):
        means = [summary[str(lead)]["groups"][n]["mean"] for n in g_order]
        stds  = [summary[str(lead)]["groups"][n]["std"]  for n in g_order]
        ax.barh(y_pos + offsets[k], means, height=bar_h,
                xerr=stds, capsize=3,
                color=LEAD_COLORS[lead], label=f"Lead {lead}",
                error_kw={"elinewidth": 1.2})

    ax.set_yticks(y_pos)
    ax.set_yticklabels([GROUP_LABELS[n] for n in g_order], fontsize=9)
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("ΔHSS (baseline − permuted)", fontsize=10)
    ax.set_title("Group-level permutation importance", fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(axis="x", alpha=0.3)
    ax.invert_yaxis()

    # ── Panel 2: Individual TC importance ────────────────────────────────────
    ax = axes[1]
    t_names = list(TC_CHANNELS.keys())
    # Sort by lead=1 mean ΔHSS descending
    t_order = sorted(t_names,
                     key=lambda n: summary["1"]["tc"][n]["mean"],
                     reverse=True)
    y_pos   = np.arange(len(t_order))

    for k, lead in enumerate([1, 2, 3]):
        means = [summary[str(lead)]["tc"][n]["mean"] for n in t_order]
        stds  = [summary[str(lead)]["tc"][n]["std"]  for n in t_order]
        ax.barh(y_pos + offsets[k], means, height=bar_h,
                xerr=stds, capsize=3,
                color=LEAD_COLORS[lead], label=f"Lead {lead}",
                error_kw={"elinewidth": 1.2})

    ax.set_yticks(y_pos)
    ax.set_yticklabels([TC_LABELS[n] for n in t_order], fontsize=9)
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("ΔHSS (baseline − permuted)", fontsize=10)
    ax.set_title("Individual teleconnection channel importance", fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(axis="x", alpha=0.3)
    ax.invert_yaxis()

    fig.suptitle(
        "DroughtMamba permutation importance — five-seed mean ± std\n"
        "(higher ΔHSS = more important to model skill)",
        fontsize=11, y=1.01
    )
    fig.tight_layout()
    fig.savefig(out_png, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_png}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--n_repeats", type=int, default=3,
                   help="Permutations per group (default 3)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out_dir", default="experiments/feature_importance")
    return p.parse_args()


def main() -> None:
    args    = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results  = compute_importance(args.n_repeats, args.device)
    json_out = out_dir / "permutation_importance.json"
    save_json(results, json_out)

    png_out  = out_dir / "permutation_importance.png"
    plot_two_panel(json_out, png_out)


if __name__ == "__main__":
    main()

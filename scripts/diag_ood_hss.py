#!/usr/bin/env python3
"""
Diagnostic 2: HSS on OOD-input months vs clean months.

A test month is "OOD" if its last input timestep (valid_t[i]) has more than
100 pixels with |z| > 6 in any of the 9 z-scored spatial channels.

Outputs:
  experiments/diag_ood_hss.json
  experiments/diag_ood_hss.png
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRED_TMPL = os.path.join(ROOT, "predictions_v3_temporal_lead{lead}.npz")
DATA_PATH = os.path.join(ROOT, "data/processed/preprocessed_data_seq_len_6.npz")
OUT_JSON  = os.path.join(ROOT, "experiments/diag_ood_hss.json")
OUT_PNG   = os.path.join(ROOT, "experiments/diag_ood_hss.png")

OOD_CLIP  = 6.0
OOD_PIXEL_THRESHOLD = 100   # must have >100 OOD pixels to count as OOD month


def _hss_numpy(pred_cls, true_cls, mask):
    valid = mask & (true_cls >= 0) & (pred_cls >= 0)
    p = pred_cls[valid].astype(int)
    t = true_cls[valid].astype(int)
    if len(p) == 0:
        return float("nan")
    N = len(p)
    correct = (p == t).sum()
    row = np.bincount(t, minlength=3).astype(float)
    col = np.bincount(p, minlength=3).astype(float)
    expected = (row @ col) / N
    denom = N - expected
    return float("nan") if denom == 0 else float((correct - expected) / denom)


def classify_ood(valid_t, data):
    """
    For each sample i, check if the last input timestep (valid_t[i]) has OOD z-scores.
    Returns boolean array (n_samples,).
    """
    xs = data["X_spatial"]   # (T, 13, N_pix)
    n = len(valid_t)
    is_ood = np.zeros(n, dtype=bool)
    max_ood_pixels = np.zeros(n, dtype=int)
    worst_channel = [""] * n
    worst_z = np.zeros(n)
    ch_names = ["soilmoisture", "rainfall", "MaxTemp", "MinTemp",
                "PET", "VPD", "ndvi", "WS10m", "WS2m"]

    for i, t in enumerate(valid_t):
        xs_t = xs[int(t), :9, :]   # (9, N_pix) — last input timestep, z-scored channels only
        ood_counts = (np.abs(xs_t) > OOD_CLIP).sum(axis=1)  # (9,)
        total_ood = ood_counts.sum()
        if total_ood > OOD_PIXEL_THRESHOLD:
            is_ood[i] = True
        max_ood_pixels[i] = int(total_ood)
        worst_ch = int(np.abs(xs_t).max(axis=1).argmax())
        worst_channel[i] = ch_names[worst_ch]
        worst_z[i] = float(np.abs(xs_t[worst_ch]).max())

    return is_ood, max_ood_pixels, worst_channel, worst_z


def run_lead(lead, data):
    pred = np.load(PRED_TMPL.format(lead=lead), allow_pickle=True)
    mask = pred["mask"]
    valid_t = pred["valid_t"]
    target_dates = pred["target_dates"]

    is_ood, max_ood_px, worst_ch, worst_z = classify_ood(valid_t, data)

    hss_per_sample = [
        _hss_numpy(pred["pred_class"][i], pred["true_class"][i], mask)
        for i in range(len(valid_t))
    ]
    sev_per_sample = [
        float((pred["true_class"][i][mask & (pred["true_class"][i] >= 0)] == 0).mean())  # 0 = SEV
        for i in range(len(valid_t))
    ]

    ood_idx  = np.where(is_ood)[0]
    clean_idx = np.where(~is_ood)[0]

    def _group_stats(idx):
        vals = [hss_per_sample[i] for i in idx if not np.isnan(hss_per_sample[i])]
        sevs = [sev_per_sample[i] for i in idx]
        return {
            "n_months": len(idx),
            "mean_hss": float(np.mean(vals)) if vals else float("nan"),
            "std_hss":  float(np.std(vals))  if vals else float("nan"),
            "mean_sev": float(np.mean(sevs)) if sevs else float("nan"),
        }

    ood_months_info = [
        {"date": str(target_dates[i]), "max_ood_pixels": int(max_ood_px[i]),
         "worst_ch": worst_ch[i], "worst_z": round(float(worst_z[i]), 1),
         "hss": round(float(hss_per_sample[i]), 4), "sev": round(sev_per_sample[i], 4)}
        for i in ood_idx
    ]

    print(f"\n  lead={lead}: {is_ood.sum()} OOD months, {(~is_ood).sum()} clean months")
    print(f"  OOD  : mean_HSS={_group_stats(ood_idx)['mean_hss']:+.4f}  "
          f"mean_SEV={_group_stats(ood_idx)['mean_sev']:.3f}")
    print(f"  Clean: mean_HSS={_group_stats(clean_idx)['mean_hss']:+.4f}  "
          f"mean_SEV={_group_stats(clean_idx)['mean_sev']:.3f}")
    for info in ood_months_info:
        print(f"    {info['date']}: HSS={info['hss']:+.4f}  SEV={info['sev']:.3f}  "
              f"ood_px={info['max_ood_pixels']}  worst={info['worst_ch']} z={info['worst_z']}")

    return {
        "ood":   _group_stats(ood_idx),
        "clean": _group_stats(clean_idx),
        "ood_months": ood_months_info,
    }


def main():
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    data = np.load(DATA_PATH, allow_pickle=False)

    all_results = {}
    for lead in [1, 2, 3]:
        all_results[f"lead{lead}"] = run_lead(lead, data)

    with open(OUT_JSON, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved {OUT_JSON}")

    # --- Figure ---
    fig, axes = plt.subplots(1, 3, figsize=(12, 5), sharey=True)
    for ax, lead in zip(axes, [1, 2, 3]):
        res = all_results[f"lead{lead}"]
        groups = ["OOD months", "Clean months"]
        means  = [res["ood"]["mean_hss"], res["clean"]["mean_hss"]]
        stds   = [res["ood"]["std_hss"],  res["clean"]["std_hss"]]
        colors = ["#E53935", "#43A047"]
        bars = ax.bar(groups, means, color=colors, alpha=0.8)
        ax.errorbar(groups, means, yerr=stds, fmt="none", color="black", capsize=6)
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_title(f"Lead = {lead}")
        ax.set_ylabel("HSS (mean ± std across months)")
        for bar, m in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width()/2, m + 0.005,
                    f"{m:.3f}", ha="center", fontsize=9)

    fig.suptitle(f"HSS: OOD-input months (|z|>6, >100px) vs clean months\n"
                 f"(seed 42, test set, OOD defined at last input timestep)")
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=150)
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()

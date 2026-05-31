#!/usr/bin/env python3
"""
Diagnostic 1: Per-event HSS breakdown.

Computes HSS separately for the 2016-17 drought event, 2018-19 drought event,
and quiescent (non-drought) months. Also computes persistence (hard) HSS for
the same groupings as a baseline.

Outputs:
  experiments/diag_perevent_hss.json
  experiments/diag_perevent_hss.png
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
OUT_JSON  = os.path.join(ROOT, "experiments/diag_perevent_hss.json")
OUT_PNG   = os.path.join(ROOT, "experiments/diag_perevent_hss.png")

# Target month ranges (inclusive) for each event.
# Keys are event labels; values are (start_YYYYMM, end_YYYYMM).
EVENTS = {
    "2016-17 drought": (201610, 201702),
    "2018-19 drought": (201810, 201906),
}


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


def _persistence_pred(data, t_idx, mask):
    """Hard persistence: predict the drought class at the input's last timestep."""
    y_cls = data["y"]  # (T, N_pix)
    vr, vc = np.where(mask)
    y_last = y_cls[t_idx]               # (N_pix,) class at last input step
    pred_grid = np.full(mask.shape, -1, dtype=np.int8)
    pred_grid[vr, vc] = y_last
    return pred_grid


def classify_months(target_yyyymm_arr):
    """Return dict: event_name -> boolean index array."""
    groups = {ev: np.zeros(len(target_yyyymm_arr), dtype=bool) for ev in EVENTS}
    groups["quiescent"] = np.ones(len(target_yyyymm_arr), dtype=bool)
    for ev, (start, end) in EVENTS.items():
        in_ev = (target_yyyymm_arr >= start) & (target_yyyymm_arr <= end)
        groups[ev] = in_ev
        groups["quiescent"] &= ~in_ev
    return groups


def run_lead(lead, data):
    pred = np.load(PRED_TMPL.format(lead=lead), allow_pickle=True)
    mask = pred["mask"]                              # (H, W) bool
    valid_t = pred["valid_t"]                        # (71,) int64
    times = data["times_int"]                        # (492,) YYYYMM

    # Target month for each sample (t + lead)
    target_yyyymm = np.array([int(times[int(t) + lead]) for t in valid_t])

    groups = classify_months(target_yyyymm)

    results = {}
    for ev_name, idx in groups.items():
        if idx.sum() == 0:
            results[ev_name] = {"n_months": 0, "model_hss": float("nan"),
                                "persist_hss": float("nan"),
                                "mean_sev_frac": float("nan")}
            continue

        # Model HSS (pooled over all valid pixels in this event's months)
        pred_cls_all = pred["pred_class"][idx]   # (n, H, W)
        true_cls_all = pred["true_class"][idx]   # (n, H, W)
        # pool: treat all months as one batch
        pred_flat = pred_cls_all.reshape(-1, *mask.shape)  # already (n, H, W)
        true_flat = true_cls_all.reshape(-1, *mask.shape)

        model_hss_vals = [_hss_numpy(pred_flat[i], true_flat[i], mask)
                          for i in range(pred_flat.shape[0])]
        model_hss = float(np.nanmean(model_hss_vals))

        # Hard persistence HSS
        vt_ev = valid_t[idx]
        persist_hss_vals = []
        for i, t_val in enumerate(vt_ev):
            p_grid = _persistence_pred(data, int(t_val), mask)
            h = _hss_numpy(p_grid, true_flat[i], mask)
            persist_hss_vals.append(h)
        persist_hss = float(np.nanmean(persist_hss_vals))

        # Mean SEV fraction across event months
        sev_frac_vals = [
            float((true_flat[i][mask & (true_flat[i] >= 0)] == 0).mean())
            for i in range(true_flat.shape[0])
        ]

        results[ev_name] = {
            "n_months": int(idx.sum()),
            "model_hss": model_hss,
            "persist_hss": persist_hss,
            "mean_sev_frac": float(np.mean(sev_frac_vals)),
        }

    return results


def main():
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    data = np.load(DATA_PATH, allow_pickle=False)

    all_results = {}
    for lead in [1, 2, 3]:
        all_results[f"lead{lead}"] = run_lead(lead, data)
        for ev, r in all_results[f"lead{lead}"].items():
            print(f"  lead={lead}  {ev:<22s}  n={r['n_months']:3d}  "
                  f"model_HSS={r['model_hss']:+.4f}  "
                  f"persist_HSS={r['persist_hss']:+.4f}  "
                  f"SEV%={r['mean_sev_frac']:.3f}")

    with open(OUT_JSON, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved {OUT_JSON}")

    # --- Figure ---
    events_ordered = ["2016-17 drought", "2018-19 drought", "quiescent"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharey=False)
    colors = {"model": "#2196F3", "persistence": "#FF9800"}

    for ax, lead in zip(axes, [1, 2, 3]):
        res = all_results[f"lead{lead}"]
        x = np.arange(len(events_ordered))
        width = 0.35
        model_hss   = [res[ev]["model_hss"]   for ev in events_ordered]
        persist_hss = [res[ev]["persist_hss"] for ev in events_ordered]
        n_months    = [res[ev]["n_months"]     for ev in events_ordered]

        b1 = ax.bar(x - width/2, model_hss,   width, label="v3_temporal", color=colors["model"])
        b2 = ax.bar(x + width/2, persist_hss, width, label="Persistence", color=colors["persistence"])
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_title(f"Lead = {lead}")
        ax.set_xticks(x)
        labels_x = [f"{ev}\n(n={n})" for ev, n in zip(events_ordered, n_months)]
        ax.set_xticklabels(labels_x, fontsize=8)
        ax.set_ylabel("HSS")
        ax.legend(fontsize=8)
        # annotate values
        for bar_group in [b1, b2]:
            for bar in bar_group:
                h = bar.get_height()
                ax.annotate(f"{h:.3f}", xy=(bar.get_x() + bar.get_width()/2, h),
                            xytext=(0, 3), textcoords="offset points",
                            ha="center", fontsize=7)

    fig.suptitle("Per-event HSS: v3_temporal vs Hard Persistence (seed 42, test set)")
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=150)
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()

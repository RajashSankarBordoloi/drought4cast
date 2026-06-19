#!/usr/bin/env python
"""Report figure: correlation structure of the physical input channels.

Shows the pairwise (Pearson) correlation among the nine z-scored physical
predictors (channels 0-8) over the training period, pooled across land pixels and
months. The point is structural: the inputs are not independent -- temperature,
PET and VPD form a tight evaporative-demand cluster, soil moisture and NDVI track
each other -- which is why the input set is kept lean.

Provenance: computed from the preprocessed .npz (the standardised fields the model
actually reads), training months only.

Output: report/figures/predictor_corr.png
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

NPZ = Path("data/processed/preprocessed_data_seq_len_6.npz")
OUT = Path("report/figures/predictor_corr.png")

# channels 0-8 in their stored order, with display labels
LABELS = ["Soil moisture", "Rainfall", "Max. temp.", "Min. temp.", "PET",
          "VPD", "NDVI", "Wind speed 10\\,m", "Wind speed 2\\,m"]
# matplotlib mathtext does not take \\, ; use plain labels for rendering
LABELS = ["Soil moisture", "Rainfall", "Max. temp.", "Min. temp.", "PET",
          "VPD", "NDVI", "Wind 10m", "Wind 2m"]


def main():
    f = np.load(NPZ, allow_pickle=True)
    tr = f["train_idx"]
    names = [n.decode() if isinstance(n, bytes) else str(n)
             for n in f["channel_names"]]
    assert names[:9] == ["soilmoisture", "rainfall", "MaxTemp", "MinTemp", "PET",
                         "VPD", "ndvi", "WS10m", "WS2m"], names[:9]
    X = f["X_spatial"][tr][:, :9, :]              # (348, 9, 4949)
    flat = X.transpose(1, 0, 2).reshape(9, -1)    # (9, 348*4949)
    # guard against any residual NaNs
    finite = np.isfinite(flat).all(axis=0)
    flat = flat[:, finite]
    C = np.corrcoef(flat)

    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(9)); ax.set_xticklabels(LABELS, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(9)); ax.set_yticklabels(LABELS, fontsize=8)
    for i in range(9):
        for j in range(9):
            v = C[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > 0.55 else "black")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Pearson $r$", fontsize=9)
    cb.ax.tick_params(labelsize=8)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT}")
    print("corr matrix:\n", np.round(C, 2))


if __name__ == "__main__":
    main()

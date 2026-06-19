#!/usr/bin/env python
"""Report figure: seasonal cycle of the core input variables.

Builds a clean 2x3 panel of the climatological monthly mean (+/- 1 std) of the
six core variables, to make the point that every field is dominated by a large,
smooth annual cycle -- the visual justification for (a) a within-calendar-month
percentile target and (b) per-variable standardisation of the inputs.

Provenance: built from the RAW .nc statistics already cached in
``experiments/raw_analysis/summary.json`` (produced by ``analyse_raw_data.py``),
i.e. the data as delivered, before any standardisation. No .nc reload, no GPU.

Output: report/figures/data_seasonal.png
"""
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

SUMMARY = Path("experiments/raw_analysis/summary.json")
OUT = Path("report/figures/data_seasonal.png")

# (json key, display title, y-axis unit label)
PANELS = [
    ("soilmoisture", "Soil moisture", r"m$^3$ m$^{-3}$"),
    ("rainfall",     "Rainfall",      r"mm month$^{-1}$"),
    ("MaxTemp",      "Max. temperature", r"$^\circ$C"),
    ("PET",          "Potential ET",  r"mm day$^{-1}$"),
    ("VPD",          "Vapour-pressure deficit", "kPa"),
    ("ndvi",         "NDVI",          "unitless"),
]
MONTHS = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]


def main():
    ss = json.load(open(SUMMARY))["season_stats"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.6))
    xs = np.arange(1, 13)
    for ax, (key, title, unit) in zip(axes.ravel(), PANELS):
        mm = np.array(ss[key]["monthly_mean"])
        sd = np.array(ss[key]["monthly_std"])
        # monsoon shading (Jun-Sep) first so the line sits on top
        ax.axvspan(5.5, 9.5, color="seagreen", alpha=0.10, lw=0,
                   label="Monsoon (Jun–Sep)")
        ax.plot(xs, mm, "o-", color="steelblue", lw=2, ms=4)
        ax.fill_between(xs, mm - sd, mm + sd, color="steelblue", alpha=0.18)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel(unit, fontsize=9)
        ax.set_xticks(xs)
        ax.set_xticklabels(MONTHS, fontsize=8)
        ax.set_xlim(0.5, 12.5)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(alpha=0.25, lw=0.5)
    axes.ravel()[0].legend(loc="upper left", fontsize=7, framealpha=0.6)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()

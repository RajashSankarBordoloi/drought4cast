#!/usr/bin/env python3
"""
Backlog 2.1 variant (b) — per-pixel linear-trend extrapolation of SMP.

For each target time tau (calendar month m, year y), fit a per-pixel OLS of
SMP against year using ONLY the same calendar month in years < y, then
evaluate the line at year y. This is the IceNet-style "linear trend forecast"
channel: it tells the model where the warming-era drift has moved a pixel's
soil-moisture percentile, which the 1981-2010 z-stats cannot express.

Causality: the newest sample ever used for target tau is (y-1, m) = tau-12,
which precedes every forecast init tau-lead for lead <= 12. The channel is
therefore identical for all leads 1-3 and one (T, H, W) array serves all.

Per pixel-month sample count n (years < y):
  n >= 5  -> OLS extrapolation to year y
  1<=n<5  -> mean of available years (trend too noisy to fit)
  n == 0  -> 0.5 (climatological neutral; only the first year of the series)
Predictions are clipped to [0, 1] (SMP is a percentile).

Ocean pixels are filled with 0.5, matching precompute_smp_smooth.py.

Output: data/processed/smp_trend.npz
  key 'smp_trend': float32 (T=492, H=129, W=135)
"""
from __future__ import annotations

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MIN_OLS_YEARS = 5
FILL_OCEAN    = 0.5

NPZ_IN  = "data/processed/preprocessed_data_seq_len_6.npz"
NPZ_OUT = "data/processed/smp_trend.npz"


def main() -> None:
    print(f"Loading {NPZ_IN} ...")
    d = np.load(NPZ_IN, allow_pickle=True)

    SMP          = d["SMP"].astype(np.float64)      # (T, N_pix)
    times_int    = d["times_int"]                    # (T,) YYYYMM
    mask_refined = d["mask_refined"]                 # (H, W) bool
    T, N_pix     = SMP.shape
    H, W         = mask_refined.shape
    vr, vc       = np.where(mask_refined)

    years  = times_int // 100
    months = times_int % 100
    print(f"  T={T}, N_pix={N_pix}, grid=({H}, {W}), "
          f"span={times_int[0]}..{times_int[-1]}")

    trend_pred = np.full((T, N_pix), FILL_OCEAN, dtype=np.float64)

    for m in range(1, 13):
        idxs = np.where(months == m)[0]              # ascending in time
        yrs  = years[idxs].astype(np.float64)        # (K,)
        Y    = SMP[idxs]                             # (K, N_pix)
        for k, tau in enumerate(idxs):
            if k == 0:
                continue                             # n=0 -> keep 0.5
            x, yk = yrs[:k], yrs[k]
            yy = Y[:k]                               # (k, N_pix)
            if k < MIN_OLS_YEARS:
                trend_pred[tau] = yy.mean(axis=0)
                continue
            sx, sxx = x.sum(), (x * x).sum()
            sy  = yy.sum(axis=0)                     # (N_pix,)
            sxy = x @ yy                             # (N_pix,)
            denom = k * sxx - sx * sx
            slope = (k * sxy - sx * sy) / denom
            intercept = (sy - slope * sx) / k
            trend_pred[tau] = intercept + slope * yk

    np.clip(trend_pred, 0.0, 1.0, out=trend_pred)

    # Sanity: causality by construction (only years < y used); report drift.
    test0 = int(d["test_idx"][0])
    print(f"  land mean pred: train {trend_pred[:test0].mean():.4f}  "
          f"test {trend_pred[test0:].mean():.4f}  "
          f"(raw SMP test mean {SMP[test0:].mean():.4f})")

    grid = np.full((T, H, W), FILL_OCEAN, dtype=np.float32)
    grid[:, vr, vc] = trend_pred.astype(np.float32)

    print(f"Saving {NPZ_OUT} ...")
    np.savez_compressed(NPZ_OUT, smp_trend=grid)
    sz_mb = os.path.getsize(NPZ_OUT) / 1e6
    print(f"Done — {NPZ_OUT} ({sz_mb:.1f} MB)  shape={grid.shape}")
    print(f"Land stats: min={grid[:, vr, vc].min():.3f}  "
          f"max={grid[:, vr, vc].max():.3f}  mean={grid[:, vr, vc].mean():.3f}")


if __name__ == "__main__":
    main()

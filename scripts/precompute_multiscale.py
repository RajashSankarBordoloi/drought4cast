#!/usr/bin/env python3
"""
Backlog 2.3 — multi-timescale accumulation channels (SPI/SPEI-style).

Six standardized accumulation channels, the only untried route to >6-month
memory (seq_len 9/12 are within noise; raw monthly lags are a weak encoding
at N_eff≈68, yet IOD/ENSO precursor signal lives at 6-12 months):

  spi3  spi6  spi12  — trailing 3/6/12-month accumulated RAINFALL (precip)
  spei3 spei6 spei12 — trailing 3/6/12-month accumulated WATER BALANCE (P-PET)

"Gaussian SPI/SPEI": accumulate, then standardize per-pixel-per-calendar-month
on the TRAIN period (Gaussian approximation of the usual gamma fit; the backlog
spec is "z-scored on train"). Per-calendar-month standardization removes the
seasonal cycle so the channel is a true wet/dry anomaly, not redundant with the
month encoding.

Raw rainfall and PET are RECONSTRUCTED from the z-scored NPZ (no separate raw
file needed):
  rainfall was log1p(min(raw, 1414)) then per-pixel-month z-scored
    -> raw_mm = expm1(z * clim_std[1] + clim_mean[1])         (mm/month, capped)
  PET was per-pixel-month z-scored directly (units mm/day, ~4 mean)
    -> raw_pet = z * clim_std[4] + clim_mean[4]               (mm/day)
    -> pet_mm  = raw_pet * days_in_month                      (mm/month)
  water balance D = raw_mm - pet_mm                           (mm/month)

Causality: every channel at timestep t uses only months <= t (trailing window).
Standardization stats come from TRAIN months only (no leakage). Windows without
a full W months of history (the first W-1 timesteps) are set to the per-pixel-
month train mean -> standardized value 0 (neutral), matching SPI's "undefined
for incomplete windows" convention; those timesteps are early-train only.

Output: data/processed/multiscale.npz
  key 'multiscale' : float32 (6, T=492, H=129, W=135)  [spi3,6,12, spei3,6,12]
  key 'names'      : the 6 channel names (documentation)
Ocean pixels filled with 0 (neutral), as in precompute_smp_smooth.py.
"""
from __future__ import annotations

import os
import sys
import calendar
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

NPZ_IN  = "data/processed/preprocessed_data_seq_len_6.npz"
NPZ_OUT = "data/processed/multiscale.npz"

RAIN_VI  = 1            # normed-var / channel index of rainfall
PET_VI   = 4            # normed-var / channel index of PET
WINDOWS  = (3, 6, 12)
STD_FLOOR = 1e-3        # guard against constant accumulations (arid pixels)
FILL_OCEAN = 0.0


def reconstruct(X, clim_mean, clim_std, mi, vi):
    """Invert per-pixel-month z-score: raw = z*std + mean. mi = month-1 per t."""
    return X[:, vi, :] * clim_std[vi][mi] + clim_mean[vi][mi]


def trailing_accum(series_TN, W):
    """Trailing W-month sum; first W-1 rows = NaN (incomplete window)."""
    T, N = series_TN.shape
    csum = np.cumsum(series_TN, axis=0)
    out = np.full((T, N), np.nan, dtype=np.float64)
    out[W - 1] = csum[W - 1]
    out[W:] = csum[W:] - csum[:-W]
    return out                                    # (T, N), NaN for t < W-1


def zscore_ppm(acc_TN, train_mask, months_all):
    """Per-pixel-per-calendar-month z-score using TRAIN months only.
    NaN windows (incomplete) -> 0 after standardization (neutral)."""
    T, N = acc_TN.shape
    z = np.zeros((T, N), dtype=np.float32)
    for m in range(1, 13):
        tr = np.where(train_mask & (months_all == m) & ~np.isnan(acc_TN[:, 0]))[0]
        all_m = np.where(months_all == m)[0]
        mu = np.nanmean(acc_TN[tr], axis=0)                  # (N,)
        sd = np.nanstd(acc_TN[tr], axis=0)
        sd = np.maximum(sd, STD_FLOOR)
        zi = (acc_TN[all_m] - mu) / sd
        zi = np.where(np.isnan(zi), 0.0, zi)                 # incomplete -> neutral
        z[all_m] = zi.astype(np.float32)
    return z


def main() -> None:
    print(f"Loading {NPZ_IN} ...")
    d = np.load(NPZ_IN, allow_pickle=True)
    X         = d["X_spatial"].astype(np.float64)            # (T, 13, N) z-scored
    clim_mean = d["clim_mean"].astype(np.float64)            # (9, 12, N)
    clim_std  = d["clim_std"].astype(np.float64)
    times_int = d["times_int"]
    mask      = d["mask_refined"]
    train_idx = d["train_idx"]
    T, _, N   = X.shape
    H, W_     = mask.shape
    vr, vc    = np.where(mask)

    years  = times_int // 100
    months = (times_int % 100).astype(int)
    mi     = months - 1                                      # 0..11 per t
    dim    = np.array([calendar.monthrange(int(y), int(m))[1]
                       for y, m in zip(years, months)], dtype=np.float64)  # (T,)

    train_mask = np.zeros(T, dtype=bool)
    train_mask[train_idx] = True

    rain_mm = np.expm1(reconstruct(X, clim_mean, clim_std, mi, RAIN_VI))  # (T, N)
    pet_day = reconstruct(X, clim_mean, clim_std, mi, PET_VI)
    pet_mm  = pet_day * dim[:, None]                                       # (T, N)
    wbal    = rain_mm - pet_mm                                            # (T, N) D

    print(f"  T={T}, N_pix={N}, grid=({H},{W_})")
    print(f"  rain_mm mean={rain_mm.mean():.1f}  pet_mm mean={pet_mm.mean():.1f}  "
          f"D mean={wbal.mean():.1f} mm/month")

    names, layers = [], []
    for (src, tag) in ((rain_mm, "spi"), (wbal, "spei")):
        for Wd in WINDOWS:
            acc = trailing_accum(src, Wd)
            z   = zscore_ppm(acc, train_mask, months)         # (T, N) float32
            names.append(f"{tag}{Wd}")
            layers.append(z)
            tr_full = train_mask & ~np.isnan(acc[:, 0])
            print(f"  {tag}{Wd:<2}  train z mean={z[tr_full].mean():+.3f} "
                  f"std={z[tr_full].std():.3f}  "
                  f"test z mean={z[d['test_idx']].mean():+.3f}")

    # Stack to grid (6, T, H, W), ocean = FILL_OCEAN
    out = np.full((len(layers), T, H, W_), FILL_OCEAN, dtype=np.float32)
    for c, z in enumerate(layers):
        out[c, :, vr, vc] = z.T                               # (N,T)->broadcast

    print(f"Saving {NPZ_OUT} ...")
    np.savez_compressed(NPZ_OUT, multiscale=out,
                        names=np.array(names, dtype="S8"))
    sz = os.path.getsize(NPZ_OUT) / 1e6
    print(f"Done — {NPZ_OUT} ({sz:.1f} MB)  shape={out.shape}  channels={names}")


if __name__ == "__main__":
    main()

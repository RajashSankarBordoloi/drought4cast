#!/usr/bin/env python3
"""
Precompute 650-km Gaussian-smoothed SMP for IB-1 experiment.

Decorrelation length = 650 km, pixel resolution = 0.25 deg ≈ 28 km.
sigma = 650 / 28 ≈ 23.2 cells.

Ocean pixels are filled with 0.5 (climatological neutral) before filtering
so coastal land pixels aren't pulled toward 0 by missing data edge effects.
The stored array retains the full grid (H, W) — dataset slices land pixels.

Output: data/processed/smp_smooth_650km.npz
  key 'smp_smooth': float32 (T=492, H=129, W=135)
  key 'sigma_cells': scalar (documentation)
"""
from __future__ import annotations

import os
import sys
import numpy as np
from scipy.ndimage import gaussian_filter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PIXEL_KM   = 28.0       # 0.25 deg ≈ 28 km
DECORR_KM  = 650.0
SIGMA      = DECORR_KM / PIXEL_KM   # ≈ 23.2 cells
FILL_OCEAN = 0.5                     # neutral SMP for ocean pixels

NPZ_IN  = "data/processed/preprocessed_data_seq_len_6.npz"
NPZ_OUT = "data/processed/smp_smooth_650km.npz"


def main() -> None:
    print(f"Loading {NPZ_IN} ...")
    d = np.load(NPZ_IN, allow_pickle=True)

    SMP          = d["SMP"].astype(np.float32)      # (T, N_pix)
    mask_refined = d["mask_refined"]                 # (H, W) bool
    T, N_pix     = SMP.shape
    H, W         = mask_refined.shape
    vr, vc       = np.where(mask_refined)

    print(f"  T={T}, N_pix={N_pix}, grid=({H}, {W}), sigma={SIGMA:.1f} cells")

    smp_smooth = np.empty((T, H, W), dtype=np.float32)

    for t in range(T):
        grid = np.full((H, W), FILL_OCEAN, dtype=np.float32)
        grid[vr, vc] = SMP[t]
        smp_smooth[t] = gaussian_filter(grid, sigma=SIGMA)

        if t % 50 == 0:
            print(f"  t={t:3d}/{T}  land mean={SMP[t].mean():.3f}  "
                  f"smooth mean={smp_smooth[t][vr, vc].mean():.3f}")

    print(f"\nSaving {NPZ_OUT} ...")
    np.savez_compressed(NPZ_OUT, smp_smooth=smp_smooth, sigma_cells=np.float32(SIGMA))

    sz_mb = os.path.getsize(NPZ_OUT) / 1e6
    print(f"Done — {NPZ_OUT} ({sz_mb:.1f} MB)")
    print(f"Shape: {smp_smooth.shape}  dtype: {smp_smooth.dtype}")
    print(f"Land pixel stats: min={smp_smooth[:, vr, vc].min():.3f}  "
          f"max={smp_smooth[:, vr, vc].max():.3f}  "
          f"mean={smp_smooth[:, vr, vc].mean():.3f}")


if __name__ == "__main__":
    main()

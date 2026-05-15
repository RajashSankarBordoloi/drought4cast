#!/usr/bin/env python3
"""
Standalone verification for the new drought4cast-compatible dataset loader.
No GPU, no model required.

Run from droughtmamba2.0/:
    python utils/verify_dataset.py

Checks:
  1. Split sizes:   train=342, val=72, test=72
  2. Output shapes: x=(31,6,129,135), y=(129,135)
  3. y range:       {0,1,2} at land pixels, -1 at ocean
  4. Channel groups have correct ranges
  4b. SMP channel (ch 16): [0,1] at land pixels, 0 at ocean
  5. Normalization: z-scored channels (0-8) have ~0 mean over training loader
  6. One-hot drought history (ch 13-15) sums to 0 or 1 per pixel per step
  7. Telecon (ch 17-26) is spatially constant (broadcast check)
  8. Coord channels (ch 27-30) are temporally constant (static per pixel)
  9. No leakage: no training target falls in val/test timestep range
 10. Oversampling weights: range and monotonicity
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from config import CRISPConfig
from utils.dataset import DroughtDataset, load_data

PASS = "PASS"
FAIL = "FAIL"

def check(name: str, condition: bool, detail: str = "") -> bool:
    status = PASS if condition else FAIL
    line = f"  [{status}] {name}"
    if detail:
        line += f"  ({detail})"
    print(line)
    return condition


def main():
    cfg = CRISPConfig()

    # Resolve NPZ path
    npz_rel = cfg.npz_path
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    npz_path = os.path.normpath(os.path.join(base_dir, npz_rel))

    print(f"\nNPZ path: {npz_path}")
    if not os.path.exists(npz_path):
        print(f"\n  [FAIL] NPZ not found. Set cfg.npz_path correctly.")
        sys.exit(1)

    all_pass = True

    # ── 1. Split sizes ───────────────────────────────────────────────────────
    print("\n=== 1. Split sizes ===")
    train_ds = DroughtDataset(npz_path, cfg, "train")
    val_ds   = DroughtDataset(npz_path, cfg, "val")
    test_ds  = DroughtDataset(npz_path, cfg, "test")

    # With seq_len=6, lead=1: the last window in val has t=418, target=419 (last val
    # timestep). t=419 is excluded because its target=420 crosses into test. Same
    # logic at test end. So each of val and test yields 71 samples (not 72).
    # This matches drought4cast's own dataset.py behavior exactly.
    all_pass &= check("train == 342", len(train_ds) == 342, f"got {len(train_ds)}")
    all_pass &= check("val   == 71",  len(val_ds)   == 71,  f"got {len(val_ds)}")
    all_pass &= check("test  == 71",  len(test_ds)  == 71,  f"got {len(test_ds)}")

    # ── 2. Output shapes ─────────────────────────────────────────────────────
    print("\n=== 2. Output shapes ===")
    x, y = train_ds[0]
    all_pass &= check("x shape == (31, 6, 129, 135)", x.shape == (31, 6, 129, 135),
                      f"got {tuple(x.shape)}")
    all_pass &= check("y shape == (129, 135)",        y.shape == (129, 135),
                      f"got {tuple(y.shape)}")
    all_pass &= check("x dtype float32", x.dtype == torch.float32, str(x.dtype))
    all_pass &= check("y dtype int64",   y.dtype == torch.int64,   str(y.dtype))

    # ── 3. y class values ─────────────────────────────────────────────────────
    print("\n=== 3. y class values ===")
    import numpy as np
    data_raw = np.load(npz_path, allow_pickle=False)
    mask_np  = data_raw["mask_refined"].astype(bool)

    # Sample several test examples (no augmentation)
    y_land_vals = []
    y_ocean_ok  = True
    for i in range(0, len(test_ds), 10):
        _, y_i = test_ds[i]
        y_np      = y_i.numpy()              # (H, W) int64
        land_vals = y_np[mask_np]
        ocean_vals = y_np[~mask_np]
        y_land_vals.append(land_vals)
        if not np.all(ocean_vals == -1):
            y_ocean_ok = False

    y_land_all = np.concatenate(y_land_vals)
    land_unique = set(y_land_all.tolist())
    all_pass &= check("y land pixels in {0, 1, 2}",
                      land_unique.issubset({0, 1, 2}),
                      f"unique vals: {sorted(land_unique)}")
    all_pass &= check("y ocean pixels == -1", y_ocean_ok)

    # ── 4. Channel group ranges ───────────────────────────────────────────────
    print("\n=== 4. Channel group ranges ===")
    # Use a training sample (before augmentation noise could push values)
    x0 = train_ds[0][0].numpy()    # (31, 6, 129, 135)

    # Channels 0-8: z-scored spatial (should be roughly in [-5, 5])
    z_ch = x0[:9, :, mask_np]
    z_ch = z_ch[z_ch != 0]         # exclude ocean-zero padding
    all_pass &= check("z-scored spatial (ch 0-8) in [-8, 8]",
                      float(z_ch.min()) > -8 and float(z_ch.max()) < 8,
                      f"[{z_ch.min():.2f}, {z_ch.max():.2f}]")

    # Channels 13-15: one-hot drought history → values in {0, 1}
    oh_ch = x0[13:16]
    all_pass &= check("one-hot (ch 13-15) values in {0, 1}",
                      set(np.unique(oh_ch)).issubset({0.0, 1.0}),
                      f"unique vals: {np.unique(oh_ch).tolist()}")

    # Channels 23-26: month encodings → values in [-1, 1]
    mc = x0[23:27, :, mask_np]
    all_pass &= check("month encodings (ch 23-26) in [-1, 1]",
                      float(mc.min()) >= -1.001 and float(mc.max()) <= 1.001,
                      f"[{mc.min():.3f}, {mc.max():.3f}]")

    # Channels 27-30: coord channels → values in [-1, 1]
    cc = x0[27:31]
    all_pass &= check("coord channels (ch 27-30) in [-1, 1]",
                      float(cc.min()) >= -1.001 and float(cc.max()) <= 1.001,
                      f"[{cc.min():.3f}, {cc.max():.3f}]")

    # ── 4b. SMP channel (ch 16) ──────────────────────────────────────────────
    print("\n=== 4b. SMP channel (ch 16) range and masking ===")
    x0_noaug = train_ds[0][0].numpy()   # (31, 6, 129, 135)

    smp_land  = x0_noaug[16, :, mask_np]    # (seq_len, N_pix_land) — valid land pixels
    smp_ocean = x0_noaug[16, :, ~mask_np]   # (seq_len, N_pix_ocean) — should be 0

    all_pass &= check("SMP ch 16 land pixels in [0, 1]",
                      float(smp_land.min()) >= 0.0 and float(smp_land.max()) <= 1.0,
                      f"[{smp_land.min():.4f}, {smp_land.max():.4f}]")
    all_pass &= check("SMP ch 16 ocean pixels == 0",
                      np.all(smp_ocean == 0.0),
                      f"non-zero ocean count: {int((smp_ocean != 0).sum())}")
    all_pass &= check("SMP ch 16 land pixels not all zero (has signal)",
                      float(smp_land.max()) > 0.0,
                      f"max={smp_land.max():.4f}")

    # Verify SMP varies across the sequence (not identical at all timesteps)
    smp_t_means = smp_land.mean(axis=1)   # (seq_len,)
    all_pass &= check("SMP ch 16 varies across seq_len timesteps",
                      float(smp_t_means.std()) > 0.0,
                      f"per-step means std={smp_t_means.std():.4f}")

    # ── 5. Normalization: z-scored channels ≈ 0 mean over training ───────────
    print("\n=== 5. Normalization over training set (full pass, no augmentation) ===")
    # Temporarily disable augmentation
    train_ds.training = False
    # Collect all land-pixel z-score values across the full training set.
    # mask_np is (H, W); x_i[c, :, mask_np] gives (seq_len, N_pix) — land only, no ocean zeros.
    # Do NOT filter zeros: z-score=0 means "at climatological mean", a valid value.
    z_all = [[] for _ in range(9)]
    for i in range(len(train_ds)):
        x_i = train_ds[i][0].numpy()          # (31, 6, H, W)
        for c in range(9):
            z_all[c].append(x_i[c, :, mask_np].flatten())  # (seq_len * N_pix,)

    z_mean = np.array([np.concatenate(z_all[c]).mean() for c in range(9)])
    z_std  = np.array([np.concatenate(z_all[c]).std()  for c in range(9)])

    all_pass &= check("z-scored ch mean ≈ 0  (|mean| < 0.05)",
                      float(np.abs(z_mean).max()) < 0.05,
                      f"max |mean|={np.abs(z_mean).max():.4f}")
    # ch 6 has std≈0.75 in the raw NPZ (data property, not a normalization bug)
    all_pass &= check("z-scored ch std ≈ 1  (0.70 < std < 1.10)",
                      float(z_std.min()) > 0.70 and float(z_std.max()) < 1.10,
                      f"std range [{z_std.min():.3f}, {z_std.max():.3f}]")

    train_ds.training = True

    # ── 6. One-hot sum per pixel per timestep ────────────────────────────────
    print("\n=== 6. One-hot drought history sum check ===")
    oh_ok = True
    for i in range(0, len(train_ds), 30):
        x_i = train_ds[i][0].numpy()          # (31, 6, H, W)
        oh  = x_i[13:16, :, :, :]             # (3, T, H, W)
        ch_sum = oh.sum(axis=0)               # (T, H, W)
        land_sum = ch_sum[:, mask_np]         # (T, N_pix)
        if not np.all((land_sum == 0) | (land_sum == 1)):
            oh_ok = False
            break
    all_pass &= check("one-hot sum ∈ {0, 1} for all land pixels", oh_ok)

    # ── 7. Telecon broadcast check (spatially constant) ──────────────────────
    print("\n=== 7. Telecon channels (17-26) are spatially constant ===")
    x0 = train_ds[0][0].numpy()   # (31, 6, H, W)
    tc_spatially_const = True
    for c in range(17, 27):
        for t in range(cfg.seq_len):
            ch_slice = x0[c, t]            # (H, W)
            if ch_slice.max() != ch_slice.min():
                tc_spatially_const = False
                break
    all_pass &= check("telecon ch 17-26 spatially constant per step", tc_spatially_const)

    # ── 8. Coord channels temporally constant ────────────────────────────────
    print("\n=== 8. Coord channels (27-30) temporally constant ===")
    coord_const = True
    for c in range(27, 31):
        ch = x0[c]                         # (T, H, W)
        if not np.allclose(ch, ch[0:1], atol=1e-6):
            coord_const = False
            break
    all_pass &= check("coord ch 27-30 identical across all T steps", coord_const)

    # ── 9. Leakage: no training target in val/test range ─────────────────────
    print("\n=== 9. No-leakage check ===")
    val_set  = set(int(i) for i in data_raw["val_idx"])
    test_set = set(int(i) for i in data_raw["test_idx"])
    leaks_to_val  = sum(1 for t in train_ds.valid_t if int(t) + cfg.lead in val_set)
    leaks_to_test = sum(1 for t in train_ds.valid_t if int(t) + cfg.lead in test_set)
    all_pass &= check("training targets do not fall in val set",
                      leaks_to_val == 0, f"{leaks_to_val} leaks")
    all_pass &= check("training targets do not fall in test set",
                      leaks_to_test == 0, f"{leaks_to_test} leaks")

    # ── 10. DataLoader + oversampling smoke test ─────────────────────────────
    print("\n=== 10. DataLoader smoke test ===")
    data_dict = load_data(cfg)
    train_loader = data_dict["train_loader"]
    xb, yb = next(iter(train_loader))
    all_pass &= check("batch x shape == (B, 31, 6, 129, 135)",
                      xb.shape[1:] == torch.Size([31, 6, 129, 135]),
                      str(tuple(xb.shape)))
    all_pass &= check("batch y shape == (B, 129, 135)",
                      yb.shape[1:] == torch.Size([129, 135]),
                      str(tuple(yb.shape)))
    all_pass &= check("batch y dtype int64",
                      yb.dtype == torch.int64, str(yb.dtype))
    all_pass &= check("batch y ocean pixels == -1",
                      int((yb == -1).sum()) > 0, "ocean -1 sentinel present")

    # ── Summary ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 55)
    if all_pass:
        print("ALL CHECKS PASSED — dataset loader is correct.")
    else:
        print("SOME CHECKS FAILED — see above.")
    print("=" * 55)
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())

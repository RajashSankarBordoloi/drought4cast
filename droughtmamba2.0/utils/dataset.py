# utils/dataset.py

"""
Dataset loader for droughtmamba2.0 using drought4cast's leakage-audited NPZ.

Input NPZ format (drought4cast/data/processed/preprocessed_data_seq_len_6.npz):
  X_spatial  : (492, 13, N_pix)  float32  — z-scored per-pixel per-month, training stats only
  X_telecon  : (492, 6)          float32  — z-scored teleconnection indices
  y          : (492, N_pix)      int8     — 3-class: 0=SEV, 1=MOD, 2=ND, -1=ocean/invalid
  SMP        : (492, N_pix)      float32  — continuous SMP percentile in [0, 1]
  times_int  : (492,)            int32    — YYYYMM per timestep
  mask_refined: (129, 135)       bool     — True = valid land pixel
  train_idx  : (348,)  val_idx: (72,)  test_idx: (72,)

Output per sample (B, total_in_channels=31, seq_len=6, H=129, W=135):
  Channels 0–12 : z-scored spatial features (soilmoisture, rainfall, MaxTemp, …)
  Channels 13–15: one-hot drought state history (SEV, MOD, ND) at each input step
  Channel  16   : continuous SMP percentile [0,1] at each input step (land only, ocean=0)
  Channels 17–22: z-scored teleconnection indices (broadcast to full grid)
  Channels 23–24: sin/cos of forecast month (broadcast, constant across seq_len)
  Channels 25–26: sin/cos of input month (varies per timestep, broadcast to grid)
  Channels 27–30: coordinate channels (sin/cos lat, sin/cos lon) — static, no grad

Target y: (H, W) int64  — drought class {0=SEV, 1=MOD, 2=ND}, -1 at ocean/invalid pixels.

Split: 342 train / 72 val / 72 test  (matching drought4cast exactly).
Windowing: t = index of last input timestep; target at t + lead.
"""
from __future__ import annotations

import math
import os

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from typing import Dict, Tuple

from config import CRISPConfig


# ---------------------------------------------------------------------------
# Coordinate channels (static, computed once)
# ---------------------------------------------------------------------------

def build_coord_channels(cfg: CRISPConfig) -> np.ndarray:
    """Return (4, H, W) float32 sin/cos lat-lon channels."""
    lat = np.linspace(cfg.lat_min, cfg.lat_max, cfg.spatial_h, dtype=np.float64)
    lon = np.linspace(cfg.lon_min, cfg.lon_max, cfg.spatial_w, dtype=np.float64)
    lat_grid, lon_grid = np.meshgrid(np.deg2rad(lat), np.deg2rad(lon), indexing="ij")
    return np.stack([
        np.sin(lat_grid), np.cos(lat_grid),
        np.sin(lon_grid), np.cos(lon_grid),
    ], axis=0).astype(np.float32)   # (4, H, W)


# ---------------------------------------------------------------------------
# Oversampling weights
# ---------------------------------------------------------------------------

def compute_sample_weights(
    smp_targets: np.ndarray,       # (n_train,) SMP percentile at target timestep
    factor: float = 3.0,
    drought_threshold: float = 0.3,
) -> np.ndarray:
    """
    Per-sample weight: drought-heavy target months are upsampled.
    smp_targets: already masked to land pixels (shape: (n_train, N_pix)).
    """
    n = smp_targets.shape[0]
    weights = np.ones(n, dtype=np.float64)
    for i in range(n):
        drought_frac = float(np.mean(smp_targets[i] < drought_threshold))
        weights[i] = 1.0 + (factor - 1.0) * min(drought_frac / drought_threshold, 1.0)
    return weights


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class DroughtDataset(Dataset):
    """
    Sliding-window drought forecast dataset wrapping the drought4cast NPZ.

    Parameters
    ----------
    npz_path : path to preprocessed_data_seq_len_6.npz
    cfg      : CRISPConfig
    split    : 'train' | 'val' | 'test'
    """

    def __init__(self, npz_path: str, cfg: CRISPConfig, split: str):
        assert split in ("train", "val", "test")

        data = np.load(npz_path, allow_pickle=False)

        # Full time series — ~143 MB total, kept in RAM
        # Clip z-scored channels (0-8) to [-6, 6]: training values are already
        # within [-5.3, 5.3] so this is a no-op for training. Val/test has OOD
        # extremes up to ±33 (VPD) due to std_floor underestimation in preprocessing;
        # clipping prevents these from disrupting GroupNorm in the encoder.
        # Channels 9-12 (sin/cos wind, raw [-1,1]) are left untouched.
        _xs = data["X_spatial"].astype(np.float32)
        _xs[:, :9, :] = np.clip(_xs[:, :9, :], -6.0, 6.0)
        self.X_spatial  = _xs                                    # (T, 13, N_pix)
        self.X_telecon  = data["X_telecon"].astype(np.float32)  # (T, 6)
        self.y_class    = data["y"].astype(np.int8)             # (T, N_pix)
        self.SMP        = data["SMP"].astype(np.float32)        # (T, N_pix)
        self.times_int  = data["times_int"]                     # (T,) YYYYMM

        mask = data["mask_refined"].astype(bool)                # (H, W)
        self.H, self.W  = mask.shape
        self.N_pix      = int(mask.sum())
        self.valid_r, self.valid_c = np.where(mask)             # pixel → grid coords

        self.seq_len    = cfg.seq_len
        self.lead       = cfg.lead
        self.T          = self.X_spatial.shape[0]
        self.split      = split

        # Build valid_t: index of last input timestep for each sample.
        # target timestep = t + lead must stay within this split.
        split_idx  = data[f"{split}_idx"]
        val_start  = int(data["val_idx"][0])
        test_start = int(data["test_idx"][0])
        split_end  = {"train": val_start, "val": test_start, "test": self.T}[split]

        self.valid_t = np.array([
            int(t) for t in split_idx
            if t >= self.seq_len - 1           # enough history
            and t + self.lead <= self.T - 1    # target exists
            and t + self.lead < split_end      # target stays in this split
        ], dtype=np.int64)

        # Static coordinate channels (4, H, W) — same for every sample
        self.coords = build_coord_channels(cfg)  # (4, H, W)

        # Augmentation parameters (training only)
        self.training       = (split == "train")
        self.noise_std      = cfg.aug_noise_std
        self.ch_drop_prob   = cfg.aug_channel_drop_prob
        self.n_dynamic      = cfg.in_channels   # 26 — only these get augmented

    def __len__(self) -> int:
        return len(self.valid_t)

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, torch.Tensor]:
        t    = int(self.valid_t[i])
        sl   = self.seq_len
        lead = self.lead
        H, W = self.H, self.W
        vr, vc = self.valid_r, self.valid_c

        # ── 1. Spatial features (13 channels, land pixels only) ─────────────
        x_spat = self.X_spatial[t - sl + 1 : t + 1].copy()    # (sl, 13, N_pix)

        # ── 2. One-hot drought history (3 channels, land pixels only) ───────
        y_hist = self.y_class[t - sl + 1 : t + 1]             # (sl, N_pix)
        y_1hot = np.zeros((sl, 3, self.N_pix), dtype=np.float32)
        for c in range(3):
            y_1hot[:, c, :] = (y_hist == c).astype(np.float32)
        # ocean pixels (y_class == -1) contribute all-zero vectors

        # ── 3. Continuous SMP history (1 channel, land pixels only) ────────
        # SMP is a percentile in [0,1] — tells the model exactly where in the
        # training distribution each pixel sits, not just its discrete class.
        # SMP=0.03 (deep drought) vs SMP=0.09 (borderline) are indistinguishable
        # from the one-hot alone; the continuous value provides that signal.
        smp_hist = self.SMP[t - sl + 1 : t + 1].copy()            # (sl, N_pix)
        smp_hist = smp_hist[:, np.newaxis, :]                      # (sl, 1, N_pix)

        # Combined per-pixel spatial: (sl, 17, N_pix)
        x_spat_17 = np.concatenate([x_spat, y_1hot, smp_hist], axis=1)

        # ── 4. Teleconnection indices (6 channels, global scalar per step) ──
        x_tc = self.X_telecon[t - sl + 1 : t + 1].copy()      # (sl, 6)

        # ── 5. Forecast-month encoding (2 channels, constant across sl) ─────
        fc_month = float(self.times_int[t + lead] % 100)       # 1 .. 12
        sin_fc = math.sin(2.0 * math.pi * fc_month / 12.0)
        cos_fc = math.cos(2.0 * math.pi * fc_month / 12.0)
        fc_enc = np.tile([[sin_fc, cos_fc]], (sl, 1))           # (sl, 2)

        # ── 6. Input-month encoding (2 channels, varies per step) ───────────
        in_enc = np.zeros((sl, 2), dtype=np.float32)
        for k in range(sl):
            step_t = t - sl + 1 + k
            in_m = float(self.times_int[step_t] % 100)
            in_enc[k] = [
                math.sin(2.0 * math.pi * in_m / 12.0),
                math.cos(2.0 * math.pi * in_m / 12.0),
            ]

        # Combined telecon: (sl, 10) = [6 TC + 2 fc_month + 2 in_month]
        x_tele_10 = np.concatenate([x_tc, fc_enc, in_enc], axis=1).astype(np.float32)

        # ── 7. Map pixel arrays → full grid (H, W) ──────────────────────────
        # All channels initialised to zero → ocean pixels remain zero throughout.

        x_dyn = np.zeros((sl, 27, H, W), dtype=np.float32)

        # Channels 0–16: spatial + drought history + SMP (land pixels only)
        x_dyn[:, :17, vr, vc] = x_spat_17                     # (sl, 17, N_pix)

        # Channels 17–26: telecon broadcast to ALL pixels
        x_dyn[:, 17:, :, :] = x_tele_10[:, :, np.newaxis, np.newaxis]

        # ── 8. Coordinate channels (4, H, W) broadcast across time ──────────
        coords_t = np.broadcast_to(
            self.coords[np.newaxis], (sl, 4, H, W)
        ).copy()                                                # (sl, 4, H, W)

        # Combined: (sl, 31, H, W)
        x_combined = np.concatenate(
            [x_dyn, coords_t], axis=1
        )                                                       # (sl, 31, H, W)

        # ── 9. Reshape to (C, T, H, W) for model ────────────────────────────
        x_out = x_combined.transpose(1, 0, 2, 3)               # (31, sl, H, W)

        # ── 10. Training augmentation ────────────────────────────────────────
        if self.training:
            # Gaussian noise only on z-scored spatial channels (0-8).
            # Channels 9-12 are sin/cos wind direction (raw [-1,1], not z-scored)
            #   — adding noise or zeroing them is semantically wrong.
            # Channels 13-15 are one-hot drought history — must stay binary.
            # Channel  16    is SMP percentile [0,1]  — must NOT be noised.
            # Channels 17-26 are telecon/month encodings — noise adds no value.
            # Channels 27-30 are coords — static, never augmented.
            noise = np.random.normal(0.0, self.noise_std,
                                     (9, sl, H, W)).astype(np.float32)
            x_out[:9] += noise
            # Channel dropout: only z-scored spatial channels (0-8)
            for c in range(9):
                if np.random.random() < self.ch_drop_prob:
                    x_out[c] = 0.0

        # ── 11. Target: drought class mapped to grid ─────────────────────────
        # y_class values: 0=SEV, 1=MOD, 2=ND, -1=ocean/invalid (from NPZ)
        # Ocean pixels (not in vr,vc) stay -1; invalid land pixels also -1.
        # Shape: (H, W) int64 — loss uses ignore_index=-1 to exclude both.
        y_cls_land = self.y_class[t + lead]                     # (N_pix,) int8
        y_cls_grid = np.full((H, W), -1, dtype=np.int64)
        y_cls_grid[vr, vc] = y_cls_land.astype(np.int64)

        return torch.from_numpy(x_out), torch.from_numpy(y_cls_grid)


# ---------------------------------------------------------------------------
# DataLoaders
# ---------------------------------------------------------------------------

def load_data(cfg: CRISPConfig) -> Dict:
    """Load drought4cast NPZ and return train/val/test DataLoaders + mask."""
    npz_path = cfg.npz_path
    if not os.path.isabs(npz_path):
        # Resolve relative to this file's directory (droughtmamba2.0/)
        base = os.path.dirname(os.path.abspath(__file__))
        npz_path = os.path.normpath(os.path.join(base, "..", npz_path))

    if not os.path.exists(npz_path):
        raise FileNotFoundError(
            f"drought4cast NPZ not found at: {npz_path}\n"
            "Set cfg.npz_path to the correct absolute or relative path."
        )

    train_ds = DroughtDataset(npz_path, cfg, "train")
    val_ds   = DroughtDataset(npz_path, cfg, "val")
    test_ds  = DroughtDataset(npz_path, cfg, "test")

    print(f"[Data] train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}")

    kw = dict(num_workers=cfg.num_workers, pin_memory=cfg.pin_memory, drop_last=False)

    # Build mask tensor for loss masking
    data = np.load(npz_path, allow_pickle=False)
    mask = torch.from_numpy(data["mask_refined"].astype(bool))

    # Training loader with optional drought-month oversampling
    if cfg.oversample_drought:
        smp_at_target = np.stack([
            train_ds.SMP[int(t) + cfg.lead]
            for t in train_ds.valid_t
        ], axis=0)                                              # (n_train, N_pix)
        sample_weights = compute_sample_weights(
            smp_at_target,
            factor=cfg.drought_oversample_factor,
            drought_threshold=0.3,
        )
        sampler = WeightedRandomSampler(
            weights=torch.from_numpy(sample_weights).double(),
            num_samples=len(train_ds),
            replacement=True,
        )
        train_loader = DataLoader(
            train_ds, batch_size=cfg.batch_size, sampler=sampler, **kw
        )
        wmin, wmax = sample_weights.min(), sample_weights.max()
        print(f"[Data] WeightedRandomSampler  weight range: {wmin:.2f}–{wmax:.2f}")
    else:
        train_loader = DataLoader(
            train_ds, batch_size=cfg.batch_size, shuffle=True, **kw
        )

    val_loader  = DataLoader(val_ds,  batch_size=cfg.batch_size, shuffle=False, **kw)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, **kw)

    return {
        "train_loader": train_loader,
        "val_loader":   val_loader,
        "test_loader":  test_loader,
        "mask":         mask,
        "idx_train":    data["train_idx"],
        "idx_val":      data["val_idx"],
        "idx_test":     data["test_idx"],
    }

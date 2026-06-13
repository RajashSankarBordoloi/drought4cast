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

Output per sample (B, in_channels=31, seq_len=6, H=129, W=135):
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
# Regional context helper (Fix B)
# ---------------------------------------------------------------------------

def _compute_regional_context(x_out: np.ndarray) -> np.ndarray:
    """
    Compute 12 regional context channels from the last timestep's drought state.

    x_out : (C, sl, H, W)
    Returns: (12, sl, H, W) — same values broadcast across all timesteps.

    Layout of 12 channels:
      0-2  : 7×7  uniform-pool of SEV, MOD, ND one-hot  (ch 13-15 at t)
      3-5  : 15×15 same
      6-8  : 31×31 same
      9    : N-S gradient of SEV (central-difference, boundary=0)
      10   : E-W gradient of SEV (central-difference, boundary=0)
      11   : ΔSMP = SMP[last] − SMP[prev]  (ch 16)
    """
    from scipy.ndimage import uniform_filter

    sl = x_out.shape[1]

    drought_last = x_out[13:16, -1, :, :]                      # (3, H, W)
    smp_last     = x_out[16, -1, :, :]                          # (H, W)
    smp_prev     = x_out[16, max(0, sl - 2), :, :]              # (H, W)

    out_ch = []
    for size in [7, 15, 31]:
        for c in range(3):
            out_ch.append(uniform_filter(drought_last[c], size=size, mode="reflect"))

    sev = drought_last[0]
    ns  = np.zeros_like(sev)
    ns[1:-1] = sev[2:] - sev[:-2]
    out_ch.append(ns)

    ew  = np.zeros_like(sev)
    ew[:, 1:-1] = sev[:, 2:] - sev[:, :-2]
    out_ch.append(ew)

    out_ch.append(smp_last - smp_prev)

    rc = np.stack(out_ch, axis=0).astype(np.float32)            # (12, H, W)
    return np.broadcast_to(rc[:, np.newaxis], (12, sl, rc.shape[1], rc.shape[2])).copy()


# ---------------------------------------------------------------------------
# Motion features helper (STX Fix 3)
# ---------------------------------------------------------------------------

def _compute_motion_features(x_out: np.ndarray) -> np.ndarray:
    """
    3 channels encoding WHERE drought is expanding or contracting.

    x_out : (C, sl, H, W)
    Returns: (3, sl, H, W) — same values broadcast across all timesteps.

    Layout:
      0 : SMP velocity  = SMP[t=-1] − SMP[t=max(0,t-3)]
          Negative → SMP dropping → drought entering this pixel.
          Positive → SMP rising   → drought exiting.
      1 : N-S spatial gradient of SMP at last timestep (central difference).
          Negative gradient in row direction = SMP lower to the north
          → drought frontier moving southward.
      2 : E-W spatial gradient of SMP at last timestep.

    Gradients normalised by the domain's spatial resolution (0.25°).
    No z-scoring; SMP is already [0,1] so velocity ∈ [−1,1],
    gradients ∈ [−4, 4] per degree — model normalises via feat_proj.
    """
    sl = x_out.shape[1]

    smp_now  = x_out[16, -1, :, :]                              # (H, W)
    smp_prev = x_out[16, max(0, sl - 4), :, :]                  # (H, W), ~3 steps back

    smp_vel  = (smp_now - smp_prev).astype(np.float32)          # (H, W)

    grad_ns  = np.zeros_like(smp_now, dtype=np.float32)
    grad_ns[1:-1] = (smp_now[2:] - smp_now[:-2]) / 2.0         # central diff

    grad_ew  = np.zeros_like(smp_now, dtype=np.float32)
    grad_ew[:, 1:-1] = (smp_now[:, 2:] - smp_now[:, :-2]) / 2.0

    mf = np.stack([smp_vel, grad_ns, grad_ew], axis=0)          # (3, H, W)
    return np.broadcast_to(mf[:, np.newaxis], (3, sl, mf.shape[1], mf.shape[2])).copy()


# ---------------------------------------------------------------------------
# Per-timestep spatial context helper (Tier 1)
# ---------------------------------------------------------------------------

def _compute_per_timestep_context(x_out: np.ndarray) -> np.ndarray:
    """
    10 channels that VARY across all T timesteps — unlike Fix B (last-t broadcast).

    At each timestep k computes:
      ch 0-2 : 7×7  uniform-pool of SEV, MOD, ND one-hot (ch 13-15 at t=k)
      ch 3-5 : 15×15 same
      ch 6-8 : 31×31 same
      ch 9   : SMP velocity at k = SMP[k] - SMP[max(0, k-1)]

    x_out : (C, T, H, W)
    Returns : (10, T, H, W) float32
    """
    from scipy.ndimage import uniform_filter

    C, T, H, W = x_out.shape
    out = np.zeros((10, T, H, W), dtype=np.float32)

    for k in range(T):
        drought_k = x_out[13:16, k, :, :]          # (3, H, W) SEV/MOD/ND one-hot
        smp_k     = x_out[16, k, :, :]              # (H, W)
        smp_prev  = x_out[16, max(0, k - 1), :, :]  # (H, W)

        ch = 0
        for size in [7, 15, 31]:
            for c in range(3):
                out[ch, k] = uniform_filter(drought_k[c], size=size, mode="reflect")
                ch += 1

        out[9, k] = smp_k - smp_prev               # velocity at this timestep

    return out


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

    def __init__(self, npz_path: str, cfg: CRISPConfig, split: str,
                 cascade_file: str | None = None):
        assert split in ("train", "val", "test", "trainval")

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
        if split == "trainval":
            # Backlog 1.3: train+val retraining — last-input months span both
            # original splits; targets may fall anywhere before the test period.
            split_idx = np.concatenate([data["train_idx"], data["val_idx"]])
        else:
            split_idx = data[f"{split}_idx"]
        val_start  = int(data["val_idx"][0])
        test_start = int(data["test_idx"][0])
        split_end  = {"train": val_start, "val": test_start, "test": self.T,
                      "trainval": test_start}[split]

        self.valid_t = np.array([
            int(t) for t in split_idx
            if t >= self.seq_len - 1           # enough history
            and t + self.lead <= self.T - 1    # target exists
            and t + self.lead < split_end      # target stays in this split
        ], dtype=np.int64)

        # Stored for subclass use (e.g. multi-task valid_t recomputation)
        self._split_end      = split_end
        self._split_idx_all  = split_idx.copy()

        # Static coordinate channels (4, H, W) — same for every sample
        self.coords = build_coord_channels(cfg)  # (4, H, W)

        # Augmentation parameters (training only)
        self.training       = split in ("train", "trainval")
        self.noise_std      = cfg.aug_noise_std
        self.ch_drop_prob   = cfg.aug_channel_drop_prob
        self.n_dynamic      = cfg.in_channels   # 26 — only these get augmented
        self.drought_history = cfg.drought_history  # EXP-02: zero ch 13-16
        self.hflip_aug        = cfg.hflip_aug         # EXP-05: horizontal flip
        self.tc_channels    = cfg.tc_channels     # A2: zero ch 17-22
        self.month_encoding = cfg.month_encoding  # A3: zero ch 23-26
        self.persist_decay  = getattr(cfg, "persist_decay", 1.0)  # scale ch 13-16

        # Fix B: regional context — 12 extra channels derived from neighbourhood
        # drought state (3 spatial scales × 3 classes + 2 gradients + ΔSMP).
        self.regional_context = getattr(cfg, "regional_context", False)

        # Fix D: input-level cascade — lead=1 P(SEV/MOD/ND) as 3 extra input channels.
        # Distinct from the output-conditioning self._cascade_preds above.
        self._casc_input: np.ndarray | None = None
        _casc_input_file = getattr(cfg, "cascade_input_file", None)
        if _casc_input_file is not None:
            ci_data = np.load(_casc_input_file, allow_pickle=False)
            ci_key  = f"{split}_probs"
            if ci_key not in ci_data:
                raise KeyError(
                    f"cascade_input_file missing key '{ci_key}'. "
                    f"Expected one of: train_probs, val_probs, test_probs"
                )
            self._casc_input = ci_data[ci_key].astype(np.float32)  # (N, 3, H, W)
            n_ci, n_ds = len(self._casc_input), len(self.valid_t)
            if n_ci > n_ds:
                self._casc_input = self._casc_input[:n_ds]
            elif n_ci < n_ds:
                raise ValueError(
                    f"cascade_input_file: split='{split}' has {n_ci} samples "
                    f"but dataset expects {n_ds}"
                )
        self.cascade_drop_prob    = getattr(cfg, "cascade_drop_prob", 0.3)
        self.motion_features      = getattr(cfg, "motion_features", False)
        self.per_timestep_context = getattr(cfg, "per_timestep_context", False)

        # Physics prior: pre-computed P(SEV) from ENSO/IOD/PDO logistic regression.
        # Broadcast as a constant channel across T=6 timesteps. Shape: (T_full, H, W).
        self._physics_prior: np.ndarray | None = None
        _phys_file = getattr(cfg, "physics_prior_file", None)
        if _phys_file is not None:
            phys_data = np.load(_phys_file, allow_pickle=False)
            key = f"prior_lead{cfg.lead}"
            if key not in phys_data:
                raise KeyError(
                    f"physics_prior_file missing key '{key}'. "
                    f"Expected one of: prior_lead1, prior_lead2, prior_lead3"
                )
            self._physics_prior = phys_data[key].astype(np.float32)  # (T_full, H, W)
            if self._physics_prior.shape != (self.T, self.H, self.W):
                raise ValueError(
                    f"physics_prior shape mismatch: got {self._physics_prior.shape}, "
                    f"expected ({self.T}, {self.H}, {self.W})"
                )

        # Backlog 2.1(b): per-pixel linear-trend extrapolation of SMP to the
        # TARGET month (IceNet-style trend-forecast channel). Shape (T_full,
        # H, W); in __getitem__ the map at t+lead is broadcast across seq_len.
        # Causal by construction: only same-calendar-month years < target year
        # enter the fit (see scripts/precompute_smp_trend.py).
        self._smp_trend: np.ndarray | None = None
        _trend_file = getattr(cfg, "smp_trend_file", None)
        if _trend_file is not None:
            tr_data = np.load(_trend_file, allow_pickle=False)
            if "smp_trend" not in tr_data:
                raise KeyError("smp_trend_file missing key 'smp_trend'")
            self._smp_trend = tr_data["smp_trend"].astype(np.float32)
            if self._smp_trend.shape != (self.T, self.H, self.W):
                raise ValueError(
                    f"smp_trend shape mismatch: got {self._smp_trend.shape}, "
                    f"expected ({self.T}, {self.H}, {self.W})"
                )

        # Backlog 2.3: multi-timescale SPI/SPEI accumulation channels. Shape
        # (C=6, T_full, H, W), time-varying — one map per input timestep, so
        # the Mamba sees evolving 3/6/12-month wet/dry memory. In __getitem__
        # we slice [:, t-sl+1:t+1]. Causal & train-standardized (see
        # scripts/precompute_multiscale.py).
        self._multiscale: np.ndarray | None = None
        _ms_file = getattr(cfg, "multiscale_file", None)
        if _ms_file is not None:
            ms_data = np.load(_ms_file, allow_pickle=False)
            if "multiscale" not in ms_data:
                raise KeyError("multiscale_file missing key 'multiscale'")
            self._multiscale = ms_data["multiscale"].astype(np.float32)
            if self._multiscale.shape[1:] != (self.T, self.H, self.W):
                raise ValueError(
                    f"multiscale shape mismatch: got {self._multiscale.shape}, "
                    f"expected (C, {self.T}, {self.H}, {self.W})")

        # Per-pixel train-period SEV frequency as a static 32nd input channel
        self.clim_sev: np.ndarray | None = None
        if getattr(cfg, "use_climatology", False):
            train_t  = data["train_idx"]
            y_train  = self.y_class[train_t]                     # (N_train, N_pix)
            sev_freq = (y_train == 0).mean(axis=0).astype(np.float32)  # (N_pix,)
            clim_grid = np.zeros((self.H, self.W), dtype=np.float32)
            clim_grid[self.valid_r, self.valid_c] = sev_freq
            self.clim_sev = clim_grid                             # (H, W) ∈ [0,1]

        # Cascade predictions from previous lead (optional — lead=2/3 only).
        # Loaded from a pre-computed npz with keys train_probs/val_probs/test_probs.
        # Shape: (N, 3, H, W) float32. Index i aligns with self.valid_t[i].
        self._cascade_preds: np.ndarray | None = None
        if cascade_file is not None:
            casc_data = np.load(cascade_file, allow_pickle=False)
            key = f"{split}_probs"
            if key not in casc_data:
                raise KeyError(
                    f"cascade_file missing key '{key}'. "
                    f"Expected one of: train_probs, val_probs, test_probs"
                )
            self._cascade_preds = casc_data[key].astype(np.float32)
            n_casc, n_ds = len(self._cascade_preds), len(self.valid_t)
            if n_casc < n_ds:
                raise ValueError(
                    f"Cascade shape mismatch for split='{split}': "
                    f"cascade has {n_casc} samples but dataset has {n_ds} — "
                    f"cascade file must have at least as many samples as the dataset"
                )
            if n_casc > n_ds:
                # Cascade was pre-computed with a lower lead (fewer samples dropped from end).
                # Indices align from the start, so truncate the tail.
                self._cascade_preds = self._cascade_preds[:n_ds]
            expected_shape = (3, self.H, self.W)
            if self._cascade_preds.shape[1:] != expected_shape:
                raise ValueError(
                    f"Cascade spatial shape mismatch for split='{split}': "
                    f"got {self._cascade_preds.shape[1:]}, expected {expected_shape}"
                )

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

        if not self.tc_channels:
            x_tc = np.zeros_like(x_tc)
        if not self.month_encoding:
            fc_enc = np.zeros_like(fc_enc)
            in_enc = np.zeros_like(in_enc)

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

        # ── 9b. Append climatology channel if enabled ───────────────────────
        if self.clim_sev is not None:
            clim_t = np.broadcast_to(
                self.clim_sev[np.newaxis, np.newaxis], (1, sl, H, W)
            ).copy()                                            # (1, sl, H, W)
            x_out = np.concatenate([x_out, clim_t], axis=0)    # (32, sl, H, W)

        # ── 10. Target: drought class mapped to grid ─────────────────────────
        # y_class values: 0=SEV, 1=MOD, 2=ND, -1=ocean/invalid (from NPZ)
        # Ocean pixels (not in vr,vc) stay -1; invalid land pixels also -1.
        # Shape: (H, W) int64 — loss uses ignore_index=-1 to exclude both.
        y_cls_land = self.y_class[t + lead]                     # (N_pix,) int8
        y_cls_grid = np.full((H, W), -1, dtype=np.int64)
        y_cls_grid[vr, vc] = y_cls_land.astype(np.int64)

        # ── 11. Ablation: zero drought-history channels (EXP-02) ─────────────
        if not self.drought_history:
            x_out[13:17] = 0.0

        # ── 11b. Drought-state decay (leads 2/3 flatness fix) ─────────────────
        # Scales channels 13-16 by persist_decay ∈ [0,1] at BOTH train and test.
        # Forces the model to forecast from meteorology when decay < 1.
        if self.persist_decay < 1.0:
            x_out[13:17] *= self.persist_decay

        # ── 12. Training augmentation ─────────────────────────────────────────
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
            # EXP-05: horizontal flip — flip feature channels 0-26 along W.
            # Coord channels 27-30 are kept fixed (they encode the true grid position).
            # y is also flipped so features and target stay spatially aligned.
            if self.hflip_aug and np.random.random() < 0.5:
                x_out[:27]  = x_out[:27, :, :, ::-1].copy()
                y_cls_grid  = y_cls_grid[:, ::-1].copy()

        # ── 12b. Append regional context channels (Fix B) ──────────────────────
        # Computed AFTER persist_decay and augmentation so it reflects the actual
        # input state seen by the model. Channels 13-16 are not augmented so the
        # regional context is deterministic modulo hflip (which is disabled by default).
        if self.regional_context:
            rc = _compute_regional_context(x_out)            # (12, sl, H, W)
            x_out = np.concatenate([x_out, rc], axis=0)

        # ── 12c. Append input-level cascade channels (Fix D) ───────────────────
        # Lead=1 P(SEV/MOD/ND) broadcast to (3, sl, H, W).
        # Training dropout: zero the 3 channels with probability cascade_drop_prob
        # to prevent the model from becoming dependent on cascade at test time.
        if self._casc_input is not None:
            casc = self._casc_input[i].copy()                # (3, H, W)
            if self.training and np.random.random() < self.cascade_drop_prob:
                casc = np.zeros_like(casc)
            casc_t = np.broadcast_to(
                casc[:, np.newaxis], (3, x_out.shape[1], self.H, self.W)
            ).copy()                                          # (3, sl, H, W)
            x_out = np.concatenate([x_out, casc_t], axis=0)

        # ── 12d. Append SMP motion features (STX Fix 3) ───────────────────────
        # 3 channels: SMP velocity (Δ over ~3 steps), N-S gradient, E-W gradient.
        # Encodes WHERE drought is expanding/contracting — direct signal for
        # lead=2/3 new-onset pixels which persistence can't capture.
        if self.motion_features:
            mf = _compute_motion_features(x_out)             # (3, sl, H, W)
            x_out = np.concatenate([x_out, mf], axis=0)

        # ── 12e. Append per-timestep spatial context (Tier 1) ─────────────────
        # 10 channels varying across all T=6 timesteps: 9 multi-scale drought pools
        # (7/15/31×7/15/31 × SEV/MOD/ND) + SMP velocity at each t. Unlike Fix B
        # (last-timestep broadcast), these feed the Mamba sequences that DIFFER
        # across timesteps so the Mamba can learn drought spread over time.
        if self.per_timestep_context:
            ptc = _compute_per_timestep_context(x_out)       # (10, sl, H, W)
            x_out = np.concatenate([x_out, ptc], axis=0)

        # ── Physics prior channel (ENSO/IOD/PDO → P(SEV)) ───────────────────
        if self._physics_prior is not None:
            prior_map = self._physics_prior[t]                       # (H, W)
            prior_ch  = np.broadcast_to(
                prior_map[np.newaxis, np.newaxis], (1, sl, H, W)
            ).copy()                                                  # (1, sl, H, W)
            x_out = np.concatenate([x_out, prior_ch], axis=0)

        # ── Backlog 2.1(b): SMP linear-trend forecast for the TARGET month ──
        if self._smp_trend is not None:
            trend_map = self._smp_trend[t + self.lead]               # (H, W)
            trend_ch  = np.broadcast_to(
                trend_map[np.newaxis, np.newaxis], (1, sl, H, W)
            ).copy()                                                  # (1, sl, H, W)
            x_out = np.concatenate([x_out, trend_ch], axis=0)

        # ── Backlog 2.3: multi-timescale SPI/SPEI channels (time-varying) ──
        if self._multiscale is not None:
            ms_seq = self._multiscale[:, t - sl + 1 : t + 1]        # (6, sl, H, W)
            x_out  = np.concatenate([x_out, ms_seq], axis=0)

        x_tensor = torch.from_numpy(x_out)
        y_tensor = torch.from_numpy(y_cls_grid)

        if self._cascade_preds is not None:
            casc = torch.from_numpy(self._cascade_preds[i].copy())  # (3, H, W)
            return x_tensor, y_tensor, casc
        return x_tensor, y_tensor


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

    train_split = "trainval" if getattr(cfg, "train_plus_val", False) else "train"
    train_ds = DroughtDataset(npz_path, cfg, train_split)
    val_ds   = DroughtDataset(npz_path, cfg, "val")
    test_ds  = DroughtDataset(npz_path, cfg, "test")

    print(f"[Data] {train_split}={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}")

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


# ---------------------------------------------------------------------------
# Physics-feature dataset (extended TC lookback + derived scalar channels)
# ---------------------------------------------------------------------------

class PhysicsDroughtDataset(DroughtDataset):
    """
    Extends DroughtDataset with 18 physics-engineered scalar channels:

    Extended TC lookback (12 channels):
      El-Niño and IOD at t−6, t−7, t−8, t−9, t−10, t−11
      These months are OUTSIDE the standard 6-month input window and carry
      ENSO/IOD precursor signal 6–12 months before the drought target.

    PDO extended lags (3 channels):
      PDO at t−9, t−10, t−11 (PDO modulates ENSO amplitude over India on decadal scale)

    Derived trend features (3 channels):
      iod_trend    : IOD[t] − IOD[t−5]  (monotonic IOD rise → positive phase onset)
      oni_3m_mean  : mean(ONI[t−2 : t+1])  (El Niño strength last 3 months)
      oni_accum_pos: sum(max(ONI, 0) for t−11:t+1) / 12  (El Niño duration, capped)

    All 18 scalars are z-scored using training-set statistics computed at construction
    time and broadcast as constant channels to the full spatial grid for all seq_len
    timesteps. Appended after the existing 31 channels → in_channels = 49.

    Usage: set cfg.in_channels = 49 before building DroughtMamba.
    """

    N_PHYSICS = 18   # must match the 18 channels described above

    def __init__(self, npz_path: str, cfg: CRISPConfig, split: str):
        super().__init__(npz_path, cfg, split)
        # Need t >= 12 so that t-11 is a valid non-negative index (t-12 is stop in reverse slice)
        self.valid_t = np.array([t for t in self.valid_t if t >= 12], dtype=np.int64)
        # Pre-compute normalisation stats from train split only (no leakage)
        self._fit_physics_stats(npz_path)

    def _fit_physics_stats(self, npz_path: str):
        """Compute mean/std of all 18 physics features over train timesteps."""
        data = np.load(npz_path, allow_pickle=False)
        train_idx = data["train_idx"]
        tc = data["X_telecon"].astype(np.float32)           # (492, 6) — already z-scored
        xs = data["X_spatial"].astype(np.float32)           # (492, 13, N_pix)
        xs[:, :9, :] = np.clip(xs[:, :9, :], -6.0, 6.0)

        feats = []
        for t in train_idx:
            if t < 12:
                continue
            feats.append(self._compute_physics(t, tc, xs))
        feats = np.stack(feats, axis=0)                     # (n_train, 18)
        self._phys_mean = feats.mean(axis=0).astype(np.float32)
        self._phys_std  = feats.std(axis=0).astype(np.float32)
        self._phys_std  = np.where(self._phys_std < 1e-6, 1.0, self._phys_std)

        # Cache the full TC and spatial arrays for __getitem__
        self._tc_full = tc
        self._xs_full = xs

    @staticmethod
    def _compute_physics(t: int, tc: np.ndarray, xs: np.ndarray) -> np.ndarray:
        """Compute the 18-d physics feature vector for timestep t."""
        # tc[:, 0] = El-Nino (ONI), tc[:, 1] = IOD, tc[:, 2] = PDO
        oni = tc[:, 0]; iod = tc[:, 1]; pdo = tc[:, 2]

        # Extended TC lags: El-Nino and IOD at t-6 to t-11 (12 values)
        # Slice t-6 : t-12 : -1 → indices [t-6, t-7, t-8, t-9, t-10, t-11] (6 each)
        ext_oni = tc[t - 6 : t - 12 : -1, 0]
        ext_iod = tc[t - 6 : t - 12 : -1, 1]
        # PDO at t-9, t-10, t-11 (3 values)
        ext_pdo = tc[[t - 9, t - 10, t - 11], 2]

        # Derived features (3)
        iod_trend     = float(iod[t] - iod[t - 5])
        oni_3m_mean   = float(oni[max(t - 2, 0) : t + 1].mean())
        oni_accum_pos = float(np.maximum(oni[t - 11 : t + 1], 0.0).sum() / 12.0)

        return np.concatenate([ext_oni, ext_iod, ext_pdo,
                               [iod_trend, oni_3m_mean, oni_accum_pos]]).astype(np.float32)

    def __getitem__(self, i: int):
        x_base, y = super().__getitem__(i)          # (31, T, H, W), (H, W)

        t = int(self.valid_t[i])
        phys = self._compute_physics(t, self._tc_full, self._xs_full)  # (18,)
        phys = (phys - self._phys_mean) / self._phys_std               # z-score

        # Broadcast to (18, T, H, W) and concatenate
        T, H, W = x_base.shape[1], x_base.shape[2], x_base.shape[3]
        phys_ch = torch.from_numpy(phys).float()                        # (18,)
        phys_ch = phys_ch[:, None, None, None].expand(18, T, H, W)     # (18, T, H, W)

        return torch.cat([x_base, phys_ch], dim=0), y                  # (49, T, H, W)


def load_physics_data(cfg: CRISPConfig) -> dict:
    """Load PhysicsDroughtDataset train/val/test loaders. cfg.in_channels must be 49."""
    npz_path = cfg.npz_path
    if not os.path.isabs(npz_path):
        base = os.path.dirname(os.path.abspath(__file__))
        npz_path = os.path.normpath(os.path.join(base, "..", npz_path))
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"NPZ not found: {npz_path}")

    train_ds = PhysicsDroughtDataset(npz_path, cfg, "train")
    val_ds   = PhysicsDroughtDataset(npz_path, cfg, "val")
    test_ds  = PhysicsDroughtDataset(npz_path, cfg, "test")
    print(f"[PhysicsData] train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}")

    data = np.load(npz_path, allow_pickle=False)
    mask = torch.from_numpy(data["mask_refined"].astype(bool))

    kw = dict(num_workers=cfg.num_workers, pin_memory=cfg.pin_memory, drop_last=False)

    if cfg.oversample_drought:
        smp_at_target = np.stack([
            train_ds.SMP[int(t) + cfg.lead] for t in train_ds.valid_t
        ], axis=0)
        sample_weights = compute_sample_weights(
            smp_at_target, factor=cfg.drought_oversample_factor, drought_threshold=0.3)
        sampler = WeightedRandomSampler(
            weights=torch.from_numpy(sample_weights).double(),
            num_samples=len(train_ds), replacement=True)
        train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, sampler=sampler, **kw)
        w = sample_weights
        print(f"[PhysicsData] WeightedRandomSampler  weight range: {w.min():.2f}–{w.max():.2f}")
    else:
        train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, **kw)

    val_loader  = DataLoader(val_ds,  batch_size=cfg.batch_size, shuffle=False, **kw)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, **kw)

    return {
        "train_loader": train_loader,
        "val_loader":   val_loader,
        "test_loader":  test_loader,
        "mask":         mask,
    }


# ---------------------------------------------------------------------------
# Multi-task dataset (leads 1/2/3 simultaneously)
# ---------------------------------------------------------------------------

class MultiTaskDroughtDataset(DroughtDataset):
    """
    Multi-task variant: returns (x, x_tc12, y_lead1, y_lead2, y_lead3).

    x uses lead=1 forecast-month encoding (channels 23-24) as the shared input.
    x_tc12: (6, 12) — 6 TC channels × 12 timesteps covering t-11 … t,
            used by the V5 climate memory stream to capture ENSO/IOD precursors.
    All three lead targets must fall within the current split — valid_t is
    therefore smaller than in the single-task case.
    """

    def __init__(self, npz_path: str, cfg: CRISPConfig, split: str):
        super().__init__(npz_path, cfg, split)
        # Always encode forecast-month for lead=1 in the shared x
        self.lead = 1
        # Tighten valid_t: t+3 must exist within split; t>=11 for 12-month TC window
        self.valid_t = np.array([
            int(t) for t in self._split_idx_all
            if t >= 11
            and t + 3 <= self.T - 1
            and t + 3 < self._split_end
        ], dtype=np.int64)

    def _target_grid(self, t: int, lead: int) -> torch.Tensor:
        y_land = self.y_class[t + lead]                         # (N_pix,) int8
        y_grid = np.full((self.H, self.W), -1, dtype=np.int64)
        y_grid[self.valid_r, self.valid_c] = y_land.astype(np.int64)
        return torch.from_numpy(y_grid)

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, torch.Tensor,
                                           torch.Tensor, torch.Tensor,
                                           torch.Tensor]:
        x, y1 = super().__getitem__(i)          # y1 = target at t+1
        t = int(self.valid_t[i])
        y2 = self._target_grid(t, 2)
        y3 = self._target_grid(t, 3)
        # 12-month TC context: X_telecon[t-11 … t] transposed to (6 channels, 12 steps)
        x_tc12 = torch.from_numpy(
            self.X_telecon[t - 11 : t + 1].T.copy()            # (6, 12) float32
        )
        return x, x_tc12, y1, y2, y3


# ---------------------------------------------------------------------------
# EXP-03: TC-stream dataset (TC channels extracted as separate sequence)
# ---------------------------------------------------------------------------

class TCStreamDroughtDataset(DroughtDataset):
    """
    EXP-03 variant: removes TC channels (17-22) from the per-pixel x tensor
    and returns them as a separate x_tc12 sequence.

    Returns: (x_no_tc, x_tc12, y)
      x_no_tc : (25, seq_len, H, W)  — channels 0-16 + 23-30 of full x
      x_tc12  : (6, tc_stream_len)   — X_telecon[t-tc_len+1 : t+1].T
      y       : (H, W) int64

    valid_t is tightened so that t >= tc_stream_len - 1 (12-month window
    never underflows to negative indices).
    """

    def __init__(self, npz_path: str, cfg: CRISPConfig, split: str):
        super().__init__(npz_path, cfg, split)
        self.tc_stream_len = cfg.tc_stream_len  # 12

        # Tighten valid_t: need t >= tc_stream_len - 1 for X_telecon slice
        self.valid_t = np.array(
            [t for t in self.valid_t if t >= self.tc_stream_len - 1],
            dtype=np.int64,
        )

    def __getitem__(self, i: int):
        # Get full 31-channel x from parent
        x_full, y = super().__getitem__(i)        # (31, T, H, W), (H, W)
        t = int(self.valid_t[i])

        # Strip TC channels 17-22; keep 0-16 and 23-30
        x_no_tc = torch.cat([x_full[:17], x_full[23:]], dim=0)  # (25, T, H, W)

        # TC stream: X_telecon[t - tc_len + 1 : t + 1] → (tc_len, 6) → (6, tc_len)
        tc_slice = self.X_telecon[t - self.tc_stream_len + 1 : t + 1]  # (12, 6)
        x_tc12 = torch.from_numpy(tc_slice.T.copy())                   # (6, 12)

        return x_no_tc, x_tc12, y


def load_tc_stream_data(cfg: CRISPConfig) -> Dict:
    """
    Load TCStreamDroughtDataset for train/val/test.
    Sets cfg.in_channels = 25 in-place (removes 6 TC channels from per-pixel x).
    """
    cfg.in_channels = 25   # 31 - 6 TC channels

    npz_path = cfg.npz_path
    if not os.path.isabs(npz_path):
        base = os.path.dirname(os.path.abspath(__file__))
        npz_path = os.path.normpath(os.path.join(base, "..", npz_path))
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"NPZ not found: {npz_path}")

    train_ds = TCStreamDroughtDataset(npz_path, cfg, "train")
    val_ds   = TCStreamDroughtDataset(npz_path, cfg, "val")
    test_ds  = TCStreamDroughtDataset(npz_path, cfg, "test")
    print(f"[TCStream Data] train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}")

    kw   = dict(num_workers=cfg.num_workers, pin_memory=cfg.pin_memory, drop_last=False)
    data = np.load(npz_path, allow_pickle=False)
    mask = torch.from_numpy(data["mask_refined"].astype(bool))

    if cfg.oversample_drought:
        smp_at_target = np.stack([
            train_ds.SMP[int(t) + cfg.lead] for t in train_ds.valid_t
        ], axis=0)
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
        train_loader = DataLoader(train_ds, batch_size=cfg.batch_size,
                                  sampler=sampler, **kw)
        wmin, wmax = sample_weights.min(), sample_weights.max()
        print(f"[TCStream Data] WeightedRandomSampler weight range: {wmin:.2f}–{wmax:.2f}")
    else:
        train_loader = DataLoader(train_ds, batch_size=cfg.batch_size,
                                  shuffle=True, **kw)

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


def load_multitask_data(cfg: CRISPConfig) -> Dict:
    """
    Load multi-task dataset returning targets for leads 1/2/3 simultaneously.
    Oversampling uses lead=1 target SMP (consistent with single-task baseline).
    """
    npz_path = cfg.npz_path
    if not os.path.isabs(npz_path):
        base = os.path.dirname(os.path.abspath(__file__))
        npz_path = os.path.normpath(os.path.join(base, "..", npz_path))

    if not os.path.exists(npz_path):
        raise FileNotFoundError(
            f"drought4cast NPZ not found at: {npz_path}\n"
            "Set cfg.npz_path to the correct absolute or relative path."
        )

    # Force lead=1 so shared x gets the lead=1 forecast-month encoding
    orig_lead, cfg.lead = cfg.lead, 1
    train_ds = MultiTaskDroughtDataset(npz_path, cfg, "train")
    val_ds   = MultiTaskDroughtDataset(npz_path, cfg, "val")
    test_ds  = MultiTaskDroughtDataset(npz_path, cfg, "test")
    cfg.lead = orig_lead

    print(f"[MultiTask Data] train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}")

    kw  = dict(num_workers=cfg.num_workers, pin_memory=cfg.pin_memory, drop_last=False)
    data = np.load(npz_path, allow_pickle=False)
    mask = torch.from_numpy(data["mask_refined"].astype(bool))

    if cfg.oversample_drought:
        smp_at_target = np.stack([
            train_ds.SMP[int(t) + 1]           # always lead=1 for sampler weights
            for t in train_ds.valid_t
        ], axis=0)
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
        train_loader = DataLoader(train_ds, batch_size=cfg.batch_size,
                                  sampler=sampler, **kw)
        wmin, wmax = sample_weights.min(), sample_weights.max()
        print(f"[MultiTask Data] WeightedRandomSampler weight range: {wmin:.2f}–{wmax:.2f}")
    else:
        train_loader = DataLoader(train_ds, batch_size=cfg.batch_size,
                                  shuffle=True, **kw)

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

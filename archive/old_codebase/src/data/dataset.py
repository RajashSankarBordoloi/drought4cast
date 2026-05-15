"""
dataset.py
PyTorch Dataset for spatio-temporal drought forecasting.
Wraps the preprocessed .npz file into sliding-window (X, y) pairs.

Each sample:
    x_spatial : (seq_len, 16, N_pix)  float32  — spatial channels (see layout below)
    x_telecon : (seq_len, 10)          float32  — teleconnection indices + cyclic encodings
    y_target  : (N_pix,)               int64    — 0=SEV | 1=MOD | 2=ND

The LAST timestep of x_spatial / x_telecon is t (the most recent observation).
y_target is the drought class at t + lead  (configurable forecast horizon).

x_spatial channel layout (16 total):
    [0:9]   z-scored spatial features: soilmoisture, rainfall, MaxTemp, MinTemp,
            PET, VPD, ndvi, WS10m, WS2m
    [9:13]  raw cyclic wind-direction channels: sin/cos WD10m, sin/cos WD2m
    [13]    one-hot SEV indicator  ─┐
    [14]    one-hot MOD indicator   ├─ drought-state history y(t-seq_len+1 .. t)
    [15]    one-hot ND  indicator  ─┘  masked pixels (y==-1) get zeros at that step

x_telecon channel layout (10 total):
    [0:6]  z-scored teleconnection indices: El-Nino, IOD, PDO, MJO80, MJO120, MJO140
    [6]    sin(2π · forecast_month / 12)   — cyclic encoding of TARGET month (t+lead)
    [7]    cos(2π · forecast_month / 12)   — broadcast identically across all seq_len steps
    [8]    sin(2π · input_month / 12)      — cyclic encoding of each INPUT timestep's month
    [9]    cos(2π · input_month / 12)      — varies across seq_len (one value per step)

Design notes
------------
Channels 6–7 (forecast month): broadcast constant pair encoding *what month is being
predicted*. Analogous to IceNet's initialization-month channel.

Channels 8–9 (input month): per-step encoding of the calendar month of each look-back
timestep. Gives TCN/Transformer models explicit seasonal context for the input window
without relying on implicit positional encoding through recurrence.

Channels 13–15 (drought history): one-hot encoding of the observed drought class at
each input timestep. Provides the persistence signal (current drought state) explicitly,
levelling the playing field with the Persistence baseline. Ocean/invalid pixels (y==-1)
contribute a zero vector so they neither attract nor repel class predictions.
"""

import math

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path


# ── DATASET ──────────────────────────────────────────────────────────────────

class DroughtDataset(Dataset):
    """
    Sliding-window drought forecast dataset.

    Parameters
    ----------
    npz_path : str | Path
        Path to the preprocessed .npz file.
    split    : "train" | "val" | "test"
    seq_len  : int   Input sequence length in months (default 6).
    lead     : int   Forecast horizon in months      (default 1).

    Indexing convention
    -------------------
    t  = index of the LAST input timestep (most recent observation).
    Input  window : X[t - seq_len + 1 : t + 1]   (seq_len steps, inclusive of t)
    Target        : y[t + lead]
    Valid range   : t >= seq_len - 1  AND  t + lead <= T - 1
    """

    def __init__(self, npz_path, split: str, seq_len: int = 6, lead: int = 1):
        assert split in ("train", "val", "test"), \
            f"split must be 'train', 'val', or 'test', got '{split}'"
        assert seq_len >= 1, "seq_len must be >= 1"
        assert lead    >= 1, "lead must be >= 1"

        data = np.load(npz_path, allow_pickle=False)

        # Load full time series into CPU tensors — ~145 MB, stays resident
        self.X_spatial  = torch.from_numpy(data["X_spatial"].astype(np.float32))
        # (T, 13, N_pix)
        self.X_telecon  = torch.from_numpy(data["X_telecon"].astype(np.float32))
        # (T, 6)
        self.y          = torch.from_numpy(data["y"].astype(np.int64))
        # (T, N_pix)
        self.times_int  = data["times_int"]   # (T,) YYYYMM integers

        self.seq_len = seq_len
        self.lead    = lead
        self.T       = self.X_spatial.shape[0]
        self.N_pix   = self.X_spatial.shape[2]
        self.split   = split

        # Build list of valid t values within this split.
        # Constraint: target t+lead must not fall into the NEXT split
        # (prevents training on samples whose label is in val/test territory).
        split_idx  = data[f"{split}_idx"]
        val_start  = int(data["val_idx"][0])
        test_start = int(data["test_idx"][0])
        split_end  = {"train": val_start, "val": test_start, "test": self.T}[split]

        self.valid_t = np.array([
            int(t) for t in split_idx
            if t >= seq_len - 1 and t + lead <= self.T - 1
            and t + lead < split_end          # target stays within this split
        ], dtype=np.int64)

    # ── standard Dataset interface ────────────────────────────

    def __len__(self) -> int:
        return len(self.valid_t)

    def __getitem__(self, i: int):
        t = int(self.valid_t[i])

        # Input: seq_len steps ending at t (inclusive)
        x_spat   = self.X_spatial[t - self.seq_len + 1 : t + 1]   # (seq_len, 13, N_pix)
        x_tele   = self.X_telecon[t - self.seq_len + 1 : t + 1]   # (seq_len, 6)
        y_target = self.y[t + self.lead]                            # (N_pix,)

        # ── Drought-state history (channels 13-15 of x_spatial) ──────────────
        # One-hot encode y[t-seq_len+1 : t+1] and append as 3 new spatial channels.
        # This gives the model the persistence signal directly, without requiring
        # it to infer the drought class from continuous z-scored soil moisture.
        # Masked pixels (y == -1) produce a zero vector — no class signal.
        y_hist  = self.y[t - self.seq_len + 1 : t + 1]            # (seq_len, N_pix)
        y_1hot  = torch.zeros(self.seq_len, 3, self.N_pix, dtype=torch.float32)
        for c in range(3):
            y_1hot[:, c, :] = (y_hist == c).float()
        x_spat  = torch.cat([x_spat, y_1hot], dim=1)              # (seq_len, 16, N_pix)

        # ── Forecast-month encoding (channels 6-7 of x_telecon) ──────────────
        # Broadcast the same sin/cos pair across all seq_len steps so the model
        # always knows which calendar month it is predicting, regardless of lead.
        forecast_month = float(self.times_int[t + self.lead] % 100)   # 1 .. 12
        sin_fc = math.sin(2.0 * math.pi * forecast_month / 12.0)
        cos_fc = math.cos(2.0 * math.pi * forecast_month / 12.0)
        fc_enc = torch.tensor(
            [[sin_fc, cos_fc]] * self.seq_len, dtype=torch.float32
        )                                                              # (seq_len, 2)
        x_tele = torch.cat([x_tele, fc_enc], dim=-1)                  # (seq_len, 8)

        # ── Input-month encoding (channels 8-9 of x_telecon) ─────────────────
        # Per-step sin/cos of each input timestep's calendar month.
        # Unlike the forecast-month encoding this varies across seq_len, giving
        # TCN / Transformer models explicit seasonality for the look-back window.
        in_months = []
        for k in range(self.seq_len):
            step_t = t - self.seq_len + 1 + k
            in_m   = float(self.times_int[step_t] % 100)             # 1 .. 12
            in_months.append([
                math.sin(2.0 * math.pi * in_m / 12.0),
                math.cos(2.0 * math.pi * in_m / 12.0),
            ])
        in_enc = torch.tensor(in_months, dtype=torch.float32)         # (seq_len, 2)
        x_tele = torch.cat([x_tele, in_enc], dim=-1)                  # (seq_len, 10)

        return x_spat, x_tele, y_target

    # ── convenience ──────────────────────────────────────────

    def __repr__(self) -> str:
        return (f"DroughtDataset(split={self.split}, n={len(self)}, "
                f"seq_len={self.seq_len}, lead={self.lead}, "
                f"N_pix={self.N_pix})")


# ── CLASS WEIGHTS ─────────────────────────────────────────────────────────────

def compute_class_weights(npz_path, device: str = "cpu") -> torch.Tensor:
    """
    Inverse-frequency class weights from the TRAINING set only.

    Masked pixels (y == -1, i.e. ocean / invalid land) are excluded before
    computing counts — they must not influence class weights.

    Returns
    -------
    torch.Tensor of shape (3,)  [weight_SEV, weight_MOD, weight_ND]
    Weights are normalised to sum to 1.
    Pass directly to focal loss or nn.CrossEntropyLoss(weight=...).
    """
    data    = np.load(npz_path, allow_pickle=False)
    y_train = data["y"][data["train_idx"]]   # (n_train, N_pix), values ∈ {-1, 0, 1, 2}

    # Exclude masked pixels (y == -1 for ocean / invalid pixels)
    valid   = y_train.flatten()
    valid   = valid[valid >= 0]              # keep only {0, 1, 2}
    counts  = np.bincount(valid, minlength=3).astype(np.float64)

    # Guard against zero counts (shouldn't happen on a well-formed dataset)
    counts  = np.maximum(counts, 1.0)
    weights = 1.0 / counts
    weights = weights / weights.sum()        # normalise → sum to 1

    print(f"  Class counts  [SEV, MOD, ND]: {counts.astype(int)}")
    print(f"  Class weights [SEV, MOD, ND]: {np.round(weights, 4)}")
    return torch.tensor(weights, dtype=torch.float32, device=device)


# ── DATALOADERS ───────────────────────────────────────────────────────────────

def build_dataloaders(
    npz_path,
    seq_len:     int  = 6,
    lead:        int  = 1,
    batch_size:  int  = 8,
    num_workers: int  = 0,
    pin_memory:  bool = True,
    device:      str  = "cpu",
):
    """
    Build train / val / test DataLoaders and compute class weights.

    Parameters
    ----------
    npz_path    : path to preprocessed .npz file
    seq_len     : input sequence length in months
    lead        : forecast horizon in months
    batch_size  : samples per batch
    num_workers : DataLoader worker processes (0 = main process)
    pin_memory  : pin CPU tensors for faster GPU transfer
    device      : device string for class weights tensor

    Returns
    -------
    train_loader, val_loader, test_loader, class_weights
    """
    train_ds = DroughtDataset(npz_path, "train", seq_len, lead)
    val_ds   = DroughtDataset(npz_path, "val",   seq_len, lead)
    test_ds  = DroughtDataset(npz_path, "test",  seq_len, lead)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory,
        drop_last=True,    # keep batch sizes uniform during training
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
    )

    print(f"\n  seq_len={seq_len}  lead={lead}  batch_size={batch_size}")
    print(f"  Train : {len(train_ds):>4} samples  {len(train_loader):>3} batches")
    print(f"  Val   : {len(val_ds):>4} samples  {len(val_loader):>3} batches")
    print(f"  Test  : {len(test_ds):>4} samples  {len(test_loader):>3} batches")
    print(f"\n  Class weights (training-period inverse frequency):")
    class_weights = compute_class_weights(npz_path, device=device)

    return train_loader, val_loader, test_loader, class_weights


# ── VERIFICATION ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")

    import os
    _PROJECT_ROOT = Path(__file__).resolve().parents[2]
    _DATA_DIR     = Path(os.environ.get("DROUGHT4CAST_DATA", _PROJECT_ROOT / "data"))
    NPZ = _DATA_DIR / "processed" / "preprocessed_data_seq_len_6.npz"

    # ── 1. Basic shape check ──────────────────────────────────
    print("=" * 55)
    print("1. Shape and dtype check  (seq_len=6, lead=1)")
    print("=" * 55)
    train_loader, val_loader, test_loader, cw = build_dataloaders(
        NPZ, seq_len=6, lead=1, batch_size=4, pin_memory=False
    )

    x_spat, x_tele, y = next(iter(train_loader))
    print(f"\n  x_spatial : {tuple(x_spat.shape)}   {x_spat.dtype}")
    print(f"  x_telecon : {tuple(x_tele.shape)}    {x_tele.dtype}   (expect (batch, seq, 10))")
    print(f"  y_target  : {tuple(y.shape)}   {y.dtype}")
    print(f"  y unique  : {y.unique().tolist()}   (expect [0, 1, 2])")

    # ── 2. Cyclic month encoding sanity ───────────────────────
    print("\n" + "=" * 55)
    print("2. Cyclic month encoding — forecast-month broadcast check")
    print("=" * 55)
    # All seq_len steps within one sample must have the same sin/cos values
    # (broadcast of forecast month)
    all_consistent = True
    for xs, xt, _ in train_loader:
        sin_vals = xt[:, :, 6]   # (B, seq_len)
        cos_vals = xt[:, :, 7]
        # Each row should be constant across seq_len
        if not (torch.allclose(sin_vals, sin_vals[:, :1].expand_as(sin_vals)) and
                torch.allclose(cos_vals, cos_vals[:, :1].expand_as(cos_vals))):
            all_consistent = False
            break
    print(f"  Forecast month broadcast consistent : {all_consistent}  (expect True)")
    print(f"  month sin/cos (ch 6-7) range        : "
          f"[{xt[:,:,6:].min():.3f}, {xt[:,:,6:].max():.3f}]  (expect [-1.0, 1.0])")

    # ── 3a. Input-month encoding sanity ──────────────────────
    print("\n" + "=" * 55)
    print("3a. Input-month encoding — varies across seq_len (not broadcast)")
    print("=" * 55)
    # Unlike forecast-month (ch 6-7), input-month (ch 8-9) must differ across steps
    # for windows that span multiple months (i.e. seq_len > 1).
    in_sin = xt[:, :, 8]   # (B, seq_len)
    in_cos = xt[:, :, 9]
    # At least one sample should show variation across seq_len
    all_constant = all(
        torch.allclose(in_sin[b], in_sin[b, :1].expand(in_sin.shape[1]))
        for b in range(in_sin.shape[0])
    )
    print(f"  Input-month varies across seq_len : {not all_constant}  (expect True for seq_len>1)")
    print(f"  Input-month sin/cos (ch 8-9) range: "
          f"[{xt[:,:,8:10].min():.3f}, {xt[:,:,8:10].max():.3f}]  (expect [-1.0, 1.0])")

    # ── 3b. Drought-history one-hot sanity ────────────────────
    print("\n" + "=" * 55)
    print("3b. Drought-history one-hot (x_spatial channels 13-15)")
    print("=" * 55)
    xs_sample, _, ys_sample = next(iter(train_loader))
    y_hist_ch = xs_sample[:, :, 13:16, :]   # (B, seq_len, 3, N_pix)
    # For valid pixels: each timestep's 3 one-hot channels must sum to exactly 1
    # For masked pixels (ocean): all three channels are 0 (sum = 0)
    ch_sum = y_hist_ch.sum(dim=2)           # (B, seq_len, N_pix) — should be 0 or 1
    valid_sums = ((ch_sum == 0) | (ch_sum == 1)).all()
    print(f"  One-hot channel sums are 0 or 1 : {valid_sums.item()}  (expect True)")
    print(f"  One-hot value range             : "
          f"[{y_hist_ch.min():.1f}, {y_hist_ch.max():.1f}]  (expect [0.0, 1.0])")

    # ── 3. Normalisation sanity ───────────────────────────────
    print("\n" + "=" * 55)
    print("3. Normalisation sanity (training loader, full pass)")
    print("=" * 55)
    all_xspat, all_xtele_tc = [], []
    for xs, xt, _ in train_loader:
        all_xspat.append(xs[:, :, :9, :])   # z-scored channels only (first 9)
        all_xtele_tc.append(xt[:, :, :6])   # teleconnection channels (z-scored)
    all_xspat    = torch.cat(all_xspat)
    all_xtele_tc = torch.cat(all_xtele_tc)
    print(f"  x_spatial (z-scored ch) mean : {all_xspat.mean():.4f}   (expect ~0.00)")
    print(f"  x_spatial (z-scored ch) std  : {all_xspat.std():.4f}    (expect ~0.93-1.00)")
    print(f"  x_telecon (ch 0-5) mean      : {all_xtele_tc.mean():.4f}   (expect ~0.00)")
    print(f"  x_telecon (ch 0-5) std       : {all_xtele_tc.std():.4f}    (expect ~1.00)")

    wd_ch = x_spat[:, :, 9:13, :]   # raw WD sin/cos channels
    print(f"  WD sin/cos (ch 9-12) range   : [{wd_ch.min():.3f}, {wd_ch.max():.3f}]"
          f"   (expect [-1.0, 1.0])")

    # ── 4. Multi-horizon check ────────────────────────────────
    print("\n" + "=" * 55)
    print("4. Multi-horizon sample counts")
    print("=" * 55)
    print(f"  {'split':<6}  {'lead=1':>8}  {'lead=3':>8}  {'lead=6':>8}")
    print("  " + "-" * 34)
    for split in ("train", "val", "test"):
        counts = [len(DroughtDataset(NPZ, split, seq_len=6, lead=l))
                  for l in (1, 3, 6)]
        print(f"  {split:<6}  {counts[0]:>8}  {counts[1]:>8}  {counts[2]:>8}")

    # ── 5. No data leakage check ──────────────────────────────
    print("\n" + "=" * 55)
    print("5. Leakage check — target indices never cross split boundary")
    print("=" * 55)
    ds   = DroughtDataset(NPZ, "train", seq_len=6, lead=1)
    data = np.load(NPZ, allow_pickle=False)
    val_set = set(data["val_idx"].tolist())
    leaks = sum(
        1 for i in range(len(ds))
        if int(ds.valid_t[i]) + ds.lead in val_set
    )
    print(f"  Training samples whose TARGET falls in val set: {leaks}  (expect 0)")

    # ── 6. Class weights check ────────────────────────────────
    print("\n" + "=" * 55)
    print("6. Class weights (masked-pixel-safe)")
    print("=" * 55)
    # Already printed inside build_dataloaders above; verify no crash = success
    print(f"  class_weights sum : {cw.sum():.6f}  (expect 1.000000)")
    print(f"  all weights > 0   : {(cw > 0).all().item()}  (expect True)")

    print("\n  Dataset ready.")

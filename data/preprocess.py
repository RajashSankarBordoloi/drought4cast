# =============================================================
# preprocess.py
# Production preprocessing for drought forecasting model
# India 0.25° gridded, 1981-06-30 to 2022-05-31
#
# Decisions derived from raw-data analysis (scripts/analyse_raw_data.py).
# Key changes from original EDA-derived version (2026-06-03):
#   FIX A — NaN imputation: spatial IDW interpolation (k=7 nearest land
#            neighbours) instead of z=0. Affects PET (34 px), VPD (64 px),
#            NDVI (182 px, 44 of which are structurally always-NaN).
#   FIX B — NDVI floor raised from -0.1 → 0.0. Values below 0 on land are
#            water/cloud/snow artefacts; 0 is the correct lower bound for
#            vegetated land pixels.
#   NOTE  — NAO excluded despite r(SM)=-0.112 (similar to kept MJO vars)
#            because the physical pathway North-Atlantic → India is indirect
#            and non-stationary. MJO100 excluded: r(MJO120)=0.974.
# =============================================================

import numpy as np
import pandas as pd
import xarray as xr
from pathlib import Path
from scipy.io import loadmat
from scipy.spatial import cKDTree

# ── CONFIG ────────────────────────────────────────────────────
# Resolve paths relative to the project root (drought4cast/)
# Override DATA_DIR env-var to point at a different data location
import os
_PROJECT_ROOT = Path(__file__).resolve().parents[2]          # drought4cast/
_DATA_DIR     = Path(os.environ.get(
    "DROUGHT4CAST_DATA",
    _PROJECT_ROOT / "data"
))

RAW_DIR   = _DATA_DIR / "raw"
PROC_DIR  = _DATA_DIR / "processed"
DATA_PATH = RAW_DIR  / "Data_Predictors_025_1981_2022_GLEAM_SM_MJO_daily_sum_rainfall.nc"
MASK_PATH = RAW_DIR  / "IMD_Rainfall_Grid_Index.mat"

# backlog 2.2 — SMP label denoising via ±N-month percentile pooling (robustness check).
# LABEL_POOL_MONTHS=0 (default) reproduces the v1 target EXACTLY. When >0, the per-month
# percentile reference CDF pools TRAIN samples from months {m-N .. m+N} (mod 12), tripling
# the ~29-sample reference at N=1. Reference stays train-only → leakage-safe. Pooled output
# goes to a DISTINCT name so the v1 NPZ is never overwritten (target redefined → v2, not
# delta-vs-bar comparable).
LABEL_POOL_MONTHS = int(os.environ.get("LABEL_POOL_MONTHS", "0"))
if LABEL_POOL_MONTHS > 0:
    OUT_PATH = PROC_DIR / f"preprocessed_data_seq_len_6_pool{LABEL_POOL_MONTHS}.npz"
else:
    OUT_PATH = PROC_DIR / "preprocessed_data_seq_len_6.npz"

DATA_START = "1981-06-30"
DATA_END   = "2022-05-31"
TRAIN_END  = "2010-05-31"
VAL_END    = "2016-05-31"

# EDA-derived constants
RAIN_CAP_MM = 1414.0      # mm/month (p99.9 of training rainfall)
RAIN_VAR    = "rainfall"
SM_VAR      = "soilmoisture"

# FIX 1: per-variable std floors (calibrated to each variable's scale)
# Prevents z-score blow-up for desert/constant pixels without crushing dynamic range
STD_FLOOR_PER_VAR = {
    "soilmoisture": 0.01,   # m³/m³  (from EDA 9b audit)
    "rainfall":     0.30,   # log1p scale — prevents z > ~25 for dry pixels
    "MaxTemp":      0.50,   # °C
    "MinTemp":      0.50,   # °C
    "PET":          0.05,   # mm/day equivalent
    "VPD":          0.05,   # kPa  (raised from 0.03 — prevents z > ~33)
    "ndvi":         0.05,   # dimensionless (raised from 0.02 — prevents z > ~40)
    "WS10m":        0.10,   # m/s
    "WS2m":         0.10,   # m/s
}
STD_FLOOR_DEFAULT = 0.01   # fallback for any unlisted variable

# ── SPATIAL NaN INTERPOLATION (FIX A) ────────────────────────
# Applied to PET, VPD, NDVI before z-scoring.
# IDW: w_i = 1/d_i^2, values from k nearest non-NaN land neighbours.
NAN_INTERP_K = 7        # number of nearest non-NaN neighbours
NAN_INTERP_VARS = {"PET", "VPD", "ndvi"}   # variables with structural NaNs

# Channel lists
SPATIAL_VARS_RAW = [        # 9 variables → z-scored after transforms
    "soilmoisture",
    "rainfall",             # → log1p(cap) then z-score
    "MaxTemp",
    "MinTemp",
    "PET",
    "VPD",
    "ndvi",
    "WS10m",
    "WS2m",
]
WD_VARS      = ["WD10m", "WD2m"]   # FIX 2: raw sin/cos, NO z-score
TELECON_VARS = ["El-Nino", "IOD", "PDO", "MJO80", "MJO120", "MJO140"]

# Final 13 spatial channel names — ORDER MUST MATCH X_spatial assignment in Step 6.
# Step 6 processes SPATIAL_VARS_RAW (all 9, including WS10m/WS2m) first (ch 0–8),
# then WD sin/cos (ch 9–12). WS10m and WS2m are z-scored; WD sin/cos are raw.
CHANNEL_NAMES = (
    ["soilmoisture", "rainfall", "MaxTemp", "MinTemp", "PET", "VPD", "ndvi",
     "WS10m", "WS2m"]                          # ch 0–8  (z-scored)
    + ["sin_WD10m", "cos_WD10m",
       "sin_WD2m",  "cos_WD2m"]                # ch 9–12 (raw, not z-scored)
)   # 13 channels total

# 3-class target: 0=SEV (<10%), 1=MOD (10–30%), 2=ND (>=30%)
CLASS_NAMES = {0: "SEV", 1: "MOD", 2: "ND"}

# ── STEP 1: LOAD DATA ─────────────────────────────────────────
print("[1/8] Loading raw dataset...")
ds_full = xr.open_dataset(DATA_PATH)
ds = ds_full.sel(time=slice(DATA_START, DATA_END)).transpose("time", "latitude", "longitude")

times      = pd.DatetimeIndex(ds.time.values)
months_all = np.array(times.month)
lats       = ds.latitude.values
lons       = ds.longitude.values
T          = len(times)

print(f"  Time steps : {T}  ({times[0].strftime('%Y-%m')} -> {times[-1].strftime('%Y-%m')})")
print(f"  Grid       : {len(lats)} x {len(lons)}")

# ── STEP 2: BUILD REFINED MASK ────────────────────────────────
print("[2/8] Building refined land mask...")
mat      = loadmat(str(MASK_PATH))
mask_key = [k for k in mat.keys() if not k.startswith("_")][0]
mask_raw = mat[mask_key].astype(bool)

if mask_raw.shape != (len(lats), len(lons)):
    mask_raw = mask_raw.T
assert mask_raw.shape == (len(lats), len(lons)), \
    f"Mask shape mismatch: {mask_raw.shape} vs ({len(lats)}, {len(lons)})"

sm_full      = ds[SM_VAR].values   # (T, H, W)
valid_r, valid_c = np.where(mask_raw)
artifact_idx = []
for i, (r, c) in enumerate(zip(valid_r, valid_c)):
    px           = sm_full[:, r, c]
    nan_frac     = np.isnan(px).mean()
    valid_vals   = px[~np.isnan(px)]
    const_frac   = (valid_vals == valid_vals[0]).mean() if len(valid_vals) > 0 else 1.0
    # EDA finding: Rann of Kutch coastal pixels have SM < 0 for 52–97% of timesteps
    negative_frac = (valid_vals < 0).mean() if len(valid_vals) > 0 else 0.0
    if nan_frac > 0.10 or const_frac > 0.90 or negative_frac > 0.10:
        artifact_idx.append(i)

mask_refined = mask_raw.copy()
for i in artifact_idx:
    mask_refined[valid_r[i], valid_c[i]] = False

N_pix = mask_refined.sum()
print(f"  Original mask    : {mask_raw.sum()} pixels")
print(f"  Artifacts removed: {len(artifact_idx)}")
print(f"  Refined mask     : {N_pix} pixels")

# ── STEP 2b: BUILD PIXEL POSITION TREE FOR NaN INTERPOLATION ──
# Approximate (lat, lon) → km using equirectangular projection
# Accurate enough for IDW within India's 30° lat span.
vr, vc   = np.where(mask_refined)
mean_lat = np.radians(lats[vr].mean())
px_y     = lats[vr] * 111.0                        # km northing
px_x     = lons[vc] * 111.0 * np.cos(mean_lat)     # km easting
px_pos   = np.column_stack([px_y, px_x])            # (N_pix, 2)

def _spatial_idw_nans(data_TN, positions, k=NAN_INTERP_K):
    """
    Fill NaN entries in data_TN using IDW from k nearest non-NaN land pixels.
    data_TN : (T, N_pix) float32 — modified in-place and returned.
    positions: (N_pix, 2) km-space coordinates.
    """
    out = data_TN.copy()
    for t in range(data_TN.shape[0]):
        nan_m = np.isnan(data_TN[t])
        if not nan_m.any():
            continue
        ok_m   = ~nan_m
        n_ok   = ok_m.sum()
        if n_ok == 0:
            continue
        tree = cKDTree(positions[ok_m])
        k_   = min(k, n_ok)
        dists, idxs = tree.query(positions[nan_m], k=k_)  # (n_nan, k)
        if k_ == 1:
            dists = dists[:, np.newaxis]
            idxs  = idxs[:, np.newaxis]
        dists  = np.maximum(dists, 1e-6)        # avoid div-by-zero
        w      = 1.0 / (dists ** 2)
        w     /= w.sum(axis=1, keepdims=True)
        ok_vals = data_TN[t, ok_m]              # (n_ok,)
        out[t, nan_m] = (w * ok_vals[idxs]).sum(axis=1)
    return out

# ── STEP 3: SPLIT INDICES ─────────────────────────────────────
print("[3/8] Computing split indices...")
train_mask = times <= pd.Timestamp(TRAIN_END)
val_mask   = (times > pd.Timestamp(TRAIN_END)) & (times <= pd.Timestamp(VAL_END))
test_mask  = times > pd.Timestamp(VAL_END)

train_idx = np.where(train_mask)[0]
val_idx   = np.where(val_mask)[0]
test_idx  = np.where(test_mask)[0]

print(f"  Train: {len(train_idx)} steps  "
      f"({times[train_idx[0]].strftime('%Y-%m')} -> {times[train_idx[-1]].strftime('%Y-%m')})")
print(f"  Val  : {len(val_idx)} steps  "
      f"({times[val_idx[0]].strftime('%Y-%m')} -> {times[val_idx[-1]].strftime('%Y-%m')})")
print(f"  Test : {len(test_idx)} steps  "
      f"({times[test_idx[0]].strftime('%Y-%m')} -> {times[test_idx[-1]].strftime('%Y-%m')})")

# ── STEP 4: COMPUTE SMP TARGET ────────────────────────────────
print(f"[4/8] Computing SMP and 3-class target...  (label pooling ±{LABEL_POOL_MONTHS} month)")
sm_r = sm_full[:, mask_refined]   # (T, N_pix)

SMP = np.full_like(sm_r, np.nan, dtype=np.float32)
for m in range(1, 13):
    # Query times are always exactly month m; only the TRAIN reference distribution is pooled.
    if LABEL_POOL_MONTHS > 0:
        ref_months  = [((m - 1 + d) % 12) + 1
                       for d in range(-LABEL_POOL_MONTHS, LABEL_POOL_MONTHS + 1)]
        train_m_idx = np.where(train_mask & np.isin(months_all, ref_months))[0]
    else:
        train_m_idx = np.where(train_mask & (months_all == m))[0]
    all_m_idx   = np.where(months_all == m)[0]
    sm_train_m  = sm_r[train_m_idx, :]
    n_train_m   = len(train_m_idx)
    for t in all_m_idx:
        smp_t    = np.sum(sm_train_m <= sm_r[t, :][np.newaxis, :], axis=0) / n_train_m
        SMP[t, :] = smp_t.astype(np.float32)

y = np.full(SMP.shape, -1, dtype=np.int8)
y[SMP >= 0.30] = 2
y[(SMP >= 0.10) & (SMP < 0.30)] = 1
y[SMP < 0.10]  = 0
y[np.isnan(SMP)] = -1

for split_name, s_idx in [("Train", train_idx), ("Val", val_idx), ("Test", test_idx)]:
    valid_px = y[s_idx][y[s_idx] >= 0]
    counts   = np.bincount(valid_px, minlength=3)
    fracs    = counts / counts.sum()
    print(f"  {split_name}: ND={fracs[2]:.1%}  MOD={fracs[1]:.1%}  "
          f"SEV={fracs[0]:.1%}  (ND:SEV={fracs[2]/fracs[0]:.1f}:1)")

# ── STEP 5: COMPUTE NORMALIZATION STATS (TRAIN ONLY) ──────────
print("[5/8] Computing training-period normalization statistics...")

clim_stats = {}

def compute_monthly_clim(data_TN, train_mask_t, months_all):
    """Per-month mean/std on training period. data_TN: (T, N)."""
    clim_mean = np.zeros((12, data_TN.shape[1]), dtype=np.float32)
    clim_std  = np.zeros((12, data_TN.shape[1]), dtype=np.float32)
    for m in range(1, 13):
        idx = np.where(train_mask_t & (months_all == m))[0]
        if len(idx) == 0:
            continue
        clim_mean[m - 1] = np.nanmean(data_TN[idx, :], axis=0)
        clim_std[m - 1]  = np.nanstd( data_TN[idx, :], axis=0)
    return clim_mean, clim_std

# EDA-derived physical bound corrections applied before clim computation
# MaxTemp: some pixels have MaxTemp < MinTemp — correct by flooring to MinTemp
maxtemp_full = ds["MaxTemp"].values[:, mask_refined].astype(np.float32)
mintemp_full = ds["MinTemp"].values[:, mask_refined].astype(np.float32)
maxtemp_full = np.maximum(maxtemp_full, mintemp_full)   # MaxTemp >= MinTemp always

# Stats for SPATIAL_VARS_RAW only — WD sin/cos are NOT z-scored, no stats needed
for var in SPATIAL_VARS_RAW:
    raw = ds[var].values[:, mask_refined].astype(np.float32)
    if var == RAIN_VAR:
        raw = np.log1p(np.minimum(raw, RAIN_CAP_MM))
    elif var == "MaxTemp":
        raw = maxtemp_full                              # use corrected array
    elif var == "VPD":
        raw = np.maximum(raw, 0.0)                     # VPD < 0 is numerical noise (19 values)
    elif var == "ndvi":
        # FIX B: floor raised from -0.1 → 0.0 (raw analysis shows -0.1 still below vegetation)
        raw = np.maximum(raw, 0.0)
    # FIX A: spatially interpolate NaN pixels before computing climatology
    if var in NAN_INTERP_VARS:
        n_nan_before = int(np.isnan(raw).sum())
        raw = _spatial_idw_nans(raw, px_pos)
        n_nan_after  = int(np.isnan(raw).sum())
        print(f"  [{var}] NaN interpolation: {n_nan_before} → {n_nan_after}")
    mean_m, std_m = compute_monthly_clim(raw, train_mask, months_all)
    clim_stats[var] = {"mean": mean_m, "std": std_m}
    pos_std = std_m[std_m > 0]
    print(f"  {var:<14}  clim_std [p05={np.nanpercentile(pos_std, 5):.4f}, "
          f"p50={np.nanpercentile(pos_std, 50):.4f}, "
          f"max={np.nanmax(std_m):.4f}]")

# Teleconnection stats
for var in TELECON_VARS:
    tc       = ds[var].values[:, 0, 0].astype(np.float32)
    tc_train = tc[train_mask]
    clim_stats[f"tc_{var}"] = {
        "mean": float(np.nanmean(tc_train)),
        "std":  float(np.nanstd(tc_train)),
    }
    print(f"  [TC] {var:<10}  mean={clim_stats[f'tc_{var}']['mean']:+.3f}, "
          f"std={clim_stats[f'tc_{var}']['std']:.3f}")

# ── STEP 6: BUILD X_SPATIAL ───────────────────────────────────
print("[6/8] Building normalised spatial tensor X_spatial (T, 13, N_pix)...")

X_spatial = np.zeros((T, len(CHANNEL_NAMES), N_pix), dtype=np.float32)
ch = 0

# FIX 1+3 combined: NaN-safe z-score with per-variable floor
def apply_zscore(data_TN, clim_stats_entry, months_all, std_floor):
    """Monthly z-score normalization, NaN-safe. Returns (T, N) float32."""
    # NaN climatology → treat pixel as always at mean (z=0)
    mean_m = np.nan_to_num(clim_stats_entry["mean"], nan=0.0).astype(np.float32)
    std_m  = clim_stats_entry["std"].copy().astype(np.float32)
    # NaN or zero std → use floor so the pixel gets z=0 after mean removal
    std_m  = np.where(np.isnan(std_m) | (std_m == 0), std_floor, std_m)
    std_m  = np.maximum(std_m, std_floor)

    z = np.zeros_like(data_TN, dtype=np.float32)
    for m in range(1, 13):
        idx = np.where(months_all == m)[0]
        z[idx] = (data_TN[idx] - mean_m[m - 1]) / std_m[m - 1]

    # Residual NaN (should be zero after FIX A interpolation; safety fallback → z=0)
    return np.where(np.isnan(z), 0.0, z)

# Z-score the 9 spatial variables
for var in SPATIAL_VARS_RAW:
    raw   = ds[var].values[:, mask_refined].astype(np.float32)
    if var == RAIN_VAR:
        raw = np.log1p(np.minimum(raw, RAIN_CAP_MM))
    elif var == "MaxTemp":
        raw = np.maximum(raw, ds["MinTemp"].values[:, mask_refined].astype(np.float32))
    elif var == "VPD":
        raw = np.maximum(raw, 0.0)
    elif var == "ndvi":
        raw = np.maximum(raw, 0.0)          # FIX B: 0.0 floor (was -0.1)
    # FIX A: spatially interpolate NaN pixels before z-scoring
    if var in NAN_INTERP_VARS:
        raw = _spatial_idw_nans(raw, px_pos)
    floor = STD_FLOOR_PER_VAR.get(var, STD_FLOOR_DEFAULT)
    X_spatial[:, ch, :] = apply_zscore(raw, clim_stats[var], months_all, floor)
    print(f"  [{ch:02d}] {var:<14}  z-range [{X_spatial[:,ch,:].min():.2f}, "
          f"{X_spatial[:,ch,:].max():.2f}]  std={X_spatial[:,ch,:].std():.3f}")
    ch += 1

# FIX 2: WD sin/cos — raw values, NO z-score (already bounded in [-1, +1])
for wd_var in WD_VARS:
    raw_rad = np.deg2rad(ds[wd_var].values[:, mask_refined].astype(np.float32))
    for suffix, fn in [("sin", np.sin), ("cos", np.cos)]:
        enc = fn(raw_rad)
        X_spatial[:, ch, :] = enc
        print(f"  [{ch:02d}] {suffix}_{wd_var:<11}  "
              f"range [{enc.min():.3f}, {enc.max():.3f}]  "
              f"mean={enc.mean():.3f}  (raw, not z-scored)")
        ch += 1

assert ch == len(CHANNEL_NAMES), f"Channel count mismatch: {ch} vs {len(CHANNEL_NAMES)}"
print(f"  X_spatial shape : {X_spatial.shape}  dtype={X_spatial.dtype}")
print(f"  NaN count       : {np.isnan(X_spatial).sum()}")

# ── STEP 7: BUILD X_TELECON ───────────────────────────────────
print("[7/8] Building normalised telecon tensor X_telecon (T, 6)...")

X_telecon = np.zeros((T, len(TELECON_VARS)), dtype=np.float32)
for i, var in enumerate(TELECON_VARS):
    tc     = ds[var].values[:, 0, 0].astype(np.float32)
    stats  = clim_stats[f"tc_{var}"]
    tc_std = max(stats["std"], 1e-6)
    X_telecon[:, i] = (tc - stats["mean"]) / tc_std
    print(f"  [{i}] {var:<10}  z-range [{X_telecon[:,i].min():.2f}, "
          f"{X_telecon[:,i].max():.2f}]  std={X_telecon[:,i].std():.3f}")

print(f"  X_telecon shape : {X_telecon.shape}  dtype={X_telecon.dtype}")

# ── STEP 8: SAVE ──────────────────────────────────────────────
print("[8/8] Saving preprocessed dataset...")
PROC_DIR.mkdir(parents=True, exist_ok=True)

times_int = np.array([t.year * 100 + t.month for t in times], dtype=np.int32)

# clim stats cover SPATIAL_VARS_RAW (9 z-scored channels) only
# WD sin/cos channels (indices 9–12) are raw — no stats needed at inference
clim_mean_arr = np.stack([clim_stats[v]["mean"] for v in SPATIAL_VARS_RAW], axis=0)
clim_std_arr  = np.stack([clim_stats[v]["std"]  for v in SPATIAL_VARS_RAW], axis=0)
# shape: (9, 12, N_pix)

tc_mean_arr = np.array([clim_stats[f"tc_{v}"]["mean"] for v in TELECON_VARS], dtype=np.float32)
tc_std_arr  = np.array([clim_stats[f"tc_{v}"]["std"]  for v in TELECON_VARS], dtype=np.float32)

std_floors_arr = np.array(
    [STD_FLOOR_PER_VAR.get(v, STD_FLOOR_DEFAULT) for v in SPATIAL_VARS_RAW],
    dtype=np.float32
)   # (9,) — one floor per z-scored channel, in SPATIAL_VARS_RAW order

np.savez_compressed(
    OUT_PATH,
    # ── Inputs ──
    X_spatial        = X_spatial,        # (492, 13, N_pix)  float32
    X_telecon        = X_telecon,        # (492, 6)           float32
    # ── Target ──
    y                = y,                # (492, N_pix)       int8
    SMP              = SMP,              # (492, N_pix)       float32  (diagnostics)
    # ── Metadata ──
    times_int        = times_int,        # (492,)  YYYYMM
    mask_refined     = mask_refined,     # (129, 135)  bool
    lats             = lats,             # (129,)
    lons             = lons,             # (135,)
    train_idx        = train_idx,        # (348,)
    val_idx          = val_idx,          # (72,)
    test_idx         = test_idx,         # (72,)
    # ── Normalization params (inference / inverse-transform) ──
    clim_mean        = clim_mean_arr,    # (9, 12, N_pix)  SPATIAL_VARS_RAW order
    clim_std         = clim_std_arr,     # (9, 12, N_pix)
    std_floors       = std_floors_arr,   # (9,)
    tc_mean          = tc_mean_arr,      # (6,)
    tc_std           = tc_std_arr,       # (6,)
    rain_cap         = np.float32(RAIN_CAP_MM),
    # ── Channel labels ──
    channel_names    = np.array(CHANNEL_NAMES,    dtype="S20"),  # (13,)
    normed_var_names = np.array(SPATIAL_VARS_RAW, dtype="S20"),  # (9,)  z-scored vars
    telecon_names    = np.array(TELECON_VARS,      dtype="S20"), # (6,)
)

# ── VERIFICATION ──────────────────────────────────────────────
f = np.load(OUT_PATH, allow_pickle=False)
print("\n  Output file contents:")
for k, v in sorted(f.items()):
    print(f"    {k:<22} {str(v.shape):<28} {v.dtype}")
print(f"\n  File size: {OUT_PATH.stat().st_size / 1e6:.1f} MB")

xs_tr = f["X_spatial"][f["train_idx"]]
print("\n  Quick sanity checks:")
print(f"    X_spatial NaN          : {np.isnan(f['X_spatial']).sum()}")
print(f"    X_telecon NaN          : {np.isnan(f['X_telecon']).sum()}")
print(f"    y unique classes       : {np.unique(f['y'])}")
print(f"    SMP train mean         : {f['SMP'][f['train_idx']].mean():.4f}  (expect ~0.50)")
print(f"    X_spatial[train] mu    : {xs_tr[:, :9, :].mean():.4f}  (expect ~0.00, z-scored ch)")
print(f"    X_spatial[train] sigma : {xs_tr[:, :9, :].std():.4f}   (expect ~0.93-1.00)")
print(f"    WD sin/cos range       : [{f['X_spatial'][:, 9:13, :].min():.3f}, "
      f"{f['X_spatial'][:, 9:13, :].max():.3f}]  (expect [-1.0, 1.0])")
print(f"    X_telecon[train] mu    : {f['X_telecon'][f['train_idx']].mean():.4f}  (expect ~0.00)")
print(f"    X_telecon[train] sigma : {f['X_telecon'][f['train_idx']].std():.4f}   (expect ~1.00)")

print("\n  Preprocessing complete. Load with:")
print("    data = np.load('processed/preprocessed_data_seq_len_6.npz')")
print("    X_spatial = data['X_spatial']   # (492, 13, N_pix)")
print("    X_telecon = data['X_telecon']   # (492, 6)")
print("    y         = data['y']           # (492, N_pix)")

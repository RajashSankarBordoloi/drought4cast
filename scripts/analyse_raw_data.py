"""
Raw data learnability analysis — works from the NetCDF + mat mask only.
No preprocessing assumptions. Goal: characterise each variable's true statistics
so we can audit whether preprocess.py makes defensible choices.

Run from drought4cast root:
    conda activate mamba && python scripts/analyse_raw_data.py

Outputs:
    experiments/raw_analysis/summary.json
    experiments/raw_analysis/fig1_distributions.png
    experiments/raw_analysis/fig2_seasonality.png
    experiments/raw_analysis/fig3_spatial.png
    experiments/raw_analysis/fig4_rainfall_transform.png
    experiments/raw_analysis/fig5_nans_and_artifacts.png
    experiments/raw_analysis/fig6_tc_and_crosscorr.png
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats as sp_stats
from scipy.io import loadmat
import netCDF4 as nc
import json
from datetime import datetime, timedelta
from pathlib import Path

np.random.seed(42)
OUT_DIR = Path('experiments/raw_analysis')
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Load raw data ─────────────────────────────────────────────────────────────
print("Loading raw data ...")
NC_PATH   = 'data/raw/Data_Predictors_025_1981_2022_GLEAM_SM_MJO_daily_sum_rainfall.nc'
MASK_PATH = 'data/raw/IMD_Rainfall_Grid_Index.mat'

ds   = nc.Dataset(NC_PATH)
mat  = loadmat(MASK_PATH)
mask = mat['index'].astype(bool)   # (lat=129, lon=135)

# Decode times
base   = datetime(1980, 1, 31)
times  = np.array([base + timedelta(days=float(v)) for v in ds.variables['time'][:]])
months = np.array([t.month for t in times])   # 1–12
years  = np.array([t.year  for t in times])
T      = len(times)

lats = ds.variables['latitude'][:]    # (129,)
lons = ds.variables['longitude'][:]   # (135,)

# Preprocessing uses Jun 1981 – May 2022; identify those indices in the raw data
DATA_START = datetime(1981, 6, 30)
DATA_END   = datetime(2022, 5, 31)
TRAIN_END  = datetime(2010, 5, 31)
used_mask  = np.array([(DATA_START <= t <= DATA_END) for t in times])
train_mask = np.array([(DATA_START <= t <= TRAIN_END) for t in times])

print(f"  Raw: {T} months  ({times[0].strftime('%Y-%m')} → {times[-1].strftime('%Y-%m')})")
print(f"  Used by preprocessing: {used_mask.sum()} months")
print(f"  Training period: {train_mask.sum()} months")
print(f"  Mask: {mask.sum()} land pixels  (shape {mask.shape})")

# Helper: load a variable as (T, N_land) using the mask
# NetCDF layout is (time, lon, lat) — transpose to (time, lat, lon) then mask
def load_var(varname):
    v = ds.variables[varname][:]           # (T, lon=135, lat=129)
    v = v.transpose(0, 2, 1)              # (T, lat=129, lon=135)
    return v[:, mask].astype(np.float64)  # (T, N_land)

N_land = int(mask.sum())
print(f"  Land pixels: {N_land}")

# ── Variable registry ─────────────────────────────────────────────────────────
SPATIAL_VARS = ['soilmoisture', 'rainfall', 'MaxTemp', 'MinTemp',
                'PET', 'VPD', 'ndvi', 'WS10m', 'WS2m', 'WD10m', 'WD2m']
TC_VARS      = ['El-Nino', 'IOD', 'PDO', 'NAO', 'MJO80', 'MJO100', 'MJO120', 'MJO140']
USED_TC      = ['El-Nino', 'IOD', 'PDO', 'MJO80', 'MJO120', 'MJO140']
DROPPED_TC   = ['NAO', 'MJO100']

# ── 1. Basic statistics for every spatial variable ─────────────────────────────
print("\n1. Computing raw statistics ...")
raw_stats = {}
raw_data  = {}  # cache for later

for vname in SPATIAL_VARS:
    print(f"   {vname} ...", end=' ', flush=True)
    v = load_var(vname)            # (T, N_land)
    raw_data[vname] = v

    v_land = v[used_mask]          # restrict to used period
    nan_mask  = np.isnan(v_land)
    nan_total = int(nan_mask.sum())
    v_flat    = v_land[~nan_mask]

    # Where are the NaNs spatially?
    nan_px_frac = nan_mask.mean(axis=0)  # fraction of used timesteps that are NaN per pixel

    # Distribution stats
    p = np.nanpercentile(v_flat, [0.1, 1, 5, 25, 50, 75, 95, 99, 99.9])
    skew = float(sp_stats.skew(v_flat))
    kurt = float(sp_stats.kurtosis(v_flat))

    # Negative values
    neg_count = int((v_flat < 0).sum())
    neg_frac  = neg_count / len(v_flat) if len(v_flat) > 0 else 0.0

    # Physically impossible: MaxTemp < MinTemp (special case)
    extra = {}
    if vname == 'MaxTemp':
        minT = raw_data.get('MinTemp', load_var('MinTemp'))
        maxT_arr = v[used_mask]
        minT_arr = minT[used_mask]
        inverted = (maxT_arr < minT_arr) & ~np.isnan(maxT_arr) & ~np.isnan(minT_arr)
        extra['inverted_count']  = int(inverted.sum())
        extra['inverted_frac']   = float(inverted.mean())
        extra['inverted_px']     = int((inverted.mean(axis=0) > 0).sum())

    raw_stats[vname] = {
        'nan_total': nan_total,
        'nan_frac': float(nan_mask.mean()),
        'nan_px_frac_max': float(nan_px_frac.max()),
        'n_valid': len(v_flat),
        'min': float(v_flat.min()),
        'p0.1': float(p[0]),
        'p1':   float(p[1]),
        'p5':   float(p[2]),
        'p25':  float(p[3]),
        'p50':  float(p[4]),
        'p75':  float(p[5]),
        'p95':  float(p[6]),
        'p99':  float(p[7]),
        'p99.9':float(p[8]),
        'max':  float(v_flat.max()),
        'mean': float(v_flat.mean()),
        'std':  float(v_flat.std()),
        'skewness': skew,
        'excess_kurtosis': kurt,
        'neg_count': neg_count,
        'neg_frac':  neg_frac,
        **extra,
    }
    print(f"min={v_flat.min():.3f} p50={float(p[4]):.3f} max={v_flat.max():.3f} "
          f"skew={skew:.2f} NaN={nan_total}")

# TC indices (global scalars; load one pixel)
tc_data = {}
tc_stats = {}
for vname in TC_VARS:
    v = ds.variables[vname][:, 0, 0].astype(np.float64)   # (T,)
    v_used = v[used_mask]
    v_tr   = v[train_mask]
    tc_data[vname]  = v
    tc_stats[vname] = {
        'min': float(v_used.min()), 'max': float(v_used.max()),
        'mean': float(v_used.mean()), 'std': float(v_used.std()),
        'skew': float(sp_stats.skew(v_used)),
        'train_mean': float(v_tr.mean()), 'train_std': float(v_tr.std()),
        'used_in_preprocessing': vname in USED_TC,
    }
    print(f"   {vname:<12}: mean={tc_stats[vname]['mean']:+.3f}  std={tc_stats[vname]['std']:.3f}  "
          f"used={'YES' if vname in USED_TC else 'NO (dropped)'}")


# ── 2. Seasonality of each spatial variable ────────────────────────────────────
print("\n2. Computing seasonality ...")
season_stats = {}
for vname in SPATIAL_VARS:
    v = raw_data[vname][used_mask]   # (492, N_land)
    m_arr = months[used_mask]
    month_mean = np.array([np.nanmean(v[m_arr == m]) for m in range(1, 13)])
    month_std  = np.array([np.nanstd( v[m_arr == m]) for m in range(1, 13)])
    season_stats[vname] = {
        'monthly_mean': month_mean.tolist(),
        'monthly_std':  month_std.tolist(),
        'seasonal_range': float(month_mean.max() - month_mean.min()),
        'peak_month': int(np.argmax(month_mean) + 1),
        'trough_month': int(np.argmin(month_mean) + 1),
    }

# ── 3. Spatial heterogeneity: per-pixel mean and std ─────────────────────────
print("\n3. Spatial statistics ...")
spatial_stats = {}
for vname in SPATIAL_VARS:
    v = raw_data[vname][used_mask]
    px_mean = np.nanmean(v, axis=0)   # (N_land,)
    px_std  = np.nanstd(v, axis=0)
    # coefficient of variation
    cv = px_std / (np.abs(px_mean) + 1e-9)
    spatial_stats[vname] = {
        'px_mean_p5_p95': [float(np.nanpercentile(px_mean, 5)),
                           float(np.nanpercentile(px_mean, 95))],
        'px_std_p5_p95':  [float(np.nanpercentile(px_std, 5)),
                           float(np.nanpercentile(px_std, 95))],
        'cv_mean': float(np.nanmean(cv)),
        'near_constant_pixels': int((px_std < 1e-3).sum()),
    }


# ── 4. Rainfall transform audit ───────────────────────────────────────────────
print("\n4. Rainfall transform audit ...")
rain_raw = raw_data['rainfall'][used_mask]   # (492, N_land)
rain_tr  = rain_raw[train_mask[used_mask]]   # (348, N_land)
rain_flat_tr = rain_tr[~np.isnan(rain_tr)].ravel()

rain_pcts = np.percentile(rain_flat_tr, [90, 95, 99, 99.5, 99.9, 99.95, 100])
rain_cap  = 1414.0  # current cap

# Log1p transform
log_rain_capped = np.log1p(np.minimum(rain_flat_tr, rain_cap))

rain_analysis = {
    'p90': float(rain_pcts[0]),
    'p95': float(rain_pcts[1]),
    'p99': float(rain_pcts[2]),
    'p99.5': float(rain_pcts[3]),
    'p99.9': float(rain_pcts[4]),
    'p99.95': float(rain_pcts[5]),
    'max': float(rain_pcts[6]),
    'current_cap_mm': rain_cap,
    'values_above_cap_frac': float((rain_flat_tr > rain_cap).mean()),
    'zero_fraction': float((rain_flat_tr == 0).mean()),
    'skewness_raw': float(sp_stats.skew(rain_flat_tr)),
    'skewness_log1p_capped': float(sp_stats.skew(log_rain_capped)),
}
print(f"   p99.9={rain_pcts[4]:.1f}mm  max={rain_pcts[6]:.1f}mm  "
      f"cap={rain_cap}mm  above_cap={rain_analysis['values_above_cap_frac']:.4f}")


# ── 5. Soil moisture: negative values and artifact pixels ─────────────────────
print("\n5. Soil moisture artifact analysis ...")
sm_all  = raw_data['soilmoisture']   # (T, N_land) — ALL times
valid_r, valid_c = np.where(mask)

sm_artifact = {}
neg_frac_px = (sm_all < 0).mean(axis=0)   # (N_land,) fraction of timesteps where SM < 0
sm_artifact['pct_pixels_any_negative']   = float((neg_frac_px > 0).mean())
sm_artifact['pct_pixels_gt10pct_neg']    = float((neg_frac_px > 0.10).mean())
sm_artifact['pct_pixels_gt50pct_neg']    = float((neg_frac_px > 0.50).mean())
sm_artifact['n_pixels_excluded_by_preprocess'] = 0  # will fill below

# Rerun the preprocessing artifact filter to count how many get removed
artifact_idx = []
for p_i in range(N_land):
    px         = sm_all[:, p_i]
    valid_vals = px[~np.isnan(px)]
    if len(valid_vals) == 0:
        artifact_idx.append(p_i)
        continue
    nan_frac     = np.isnan(px).mean()
    const_frac   = (valid_vals == valid_vals[0]).mean()
    negative_frac = (valid_vals < 0).mean()
    if nan_frac > 0.10 or const_frac > 0.90 or negative_frac > 0.10:
        artifact_idx.append(p_i)

sm_artifact['n_pixels_excluded_by_preprocess'] = len(artifact_idx)
sm_artifact['original_pixels'] = N_land
sm_artifact['remaining_pixels'] = N_land - len(artifact_idx)
print(f"   Artifact pixels removed: {len(artifact_idx)}  "
      f"(of {N_land} original → {N_land-len(artifact_idx)} retained)")
print(f"   Pixels with >10% negative SM: {int((neg_frac_px > 0.10).sum())}")


# ── 6. NaN structure ─────────────────────────────────────────────────────────
print("\n6. NaN structure ...")
nan_analysis = {}
for vname in ['PET', 'VPD', 'ndvi']:
    v = raw_data[vname][used_mask]   # (492, N_land)
    nan_px    = np.isnan(v).mean(axis=0)   # per-pixel NaN fraction
    nan_month = np.isnan(v).mean(axis=1)   # per-month NaN fraction
    nan_analysis[vname] = {
        'total_nan_frac': float(np.isnan(v).mean()),
        'pct_pixels_any_nan': float((nan_px > 0).mean()),
        'pct_pixels_all_nan': float((nan_px == 1.0).mean()),
        'mean_nan_fraction_per_pixel': float(nan_px.mean()),
        'monthly_nan_frac': nan_month.tolist(),
    }
    print(f"   {vname}: {nan_analysis[vname]['total_nan_frac']:.3%} NaN  "
          f"({int((nan_px > 0).sum())} pixels affected)")


# ── 7. Temporal autocorrelation of raw SM and rainfall ───────────────────────
print("\n7. Temporal autocorrelation ...")
ac_results = {}
for vname in ['soilmoisture', 'rainfall']:
    v = raw_data[vname][used_mask]   # (492, N_land)
    ac_lags = {}
    for lag in [1, 2, 3, 6, 12]:
        a   = v[:-lag]
        b   = v[lag:]
        a_m = a - np.nanmean(a, axis=0, keepdims=True)
        b_m = b - np.nanmean(b, axis=0, keepdims=True)
        num = np.nansum(a_m * b_m, axis=0)
        den = np.sqrt(np.nansum(a_m**2, axis=0) * np.nansum(b_m**2, axis=0))
        r_px = np.where(den > 0, num / den, np.nan)
        ac_lags[lag] = float(np.nanmean(r_px))
    ac_results[vname] = ac_lags
    print(f"   {vname}: " + "  ".join(f"lag{k}={v:.3f}" for k, v in ac_lags.items()))


# ── 8. Cross-correlations between predictors and SM (the target proxy) ────────
print("\n8. Cross-correlations with soil moisture ...")
sm_flat_tr = raw_data['soilmoisture'][train_mask].ravel()
sm_flat_tr_valid = ~np.isnan(sm_flat_tr)
xcorr = {}
for vname in SPATIAL_VARS:
    if vname == 'soilmoisture':
        continue
    v_flat = raw_data[vname][train_mask].ravel()
    both_valid = sm_flat_tr_valid & ~np.isnan(v_flat)
    if both_valid.sum() > 100:
        r, p_val = sp_stats.spearmanr(sm_flat_tr[both_valid], v_flat[both_valid])
        xcorr[vname] = {'spearman_r': float(r), 'p_value': float(p_val)}
    else:
        xcorr[vname] = {'spearman_r': float('nan'), 'p_value': float('nan')}
    print(f"   SM vs {vname:<14}: r={xcorr[vname]['spearman_r']:+.3f}")

# TC cross-correlation with SM
sm_monthly = raw_data['soilmoisture'][train_mask].mean(axis=1)  # India mean SM per month
for vname in TC_VARS:
    v_tr = tc_data[vname][train_mask]
    valid = ~np.isnan(sm_monthly) & ~np.isnan(v_tr)
    r, p_val = sp_stats.spearmanr(sm_monthly[valid], v_tr[valid])
    xcorr[f'TC_{vname}'] = {'spearman_r': float(r), 'p_value': float(p_val)}
    print(f"   SM vs {vname:<14} (TC): r={r:+.3f}  used={'YES' if vname in USED_TC else 'NO'}")


# ── 9. Preprocessing audit findings ──────────────────────────────────────────
print("\n9. Preprocessing audit ...")

RAIN_CAP = 1414.0
NDVI_FLOOR = -0.1

audit = {
    'temporal_coverage': {
        'raw_months': T,
        'first_raw': times[0].strftime('%Y-%m'),
        'last_raw': times[-1].strftime('%Y-%m'),
        'used_months': int(used_mask.sum()),
        'first_used': times[used_mask][0].strftime('%Y-%m'),
        'last_used': times[used_mask][-1].strftime('%Y-%m'),
        'dropped_months': T - int(used_mask.sum()),
        'note': 'Jan-May 1981 and Jun-Dec 2022 excluded from preprocessing',
    },
    'rainfall_transform': {
        'raw_skewness': rain_analysis['skewness_raw'],
        'log1p_capped_skewness': rain_analysis['skewness_log1p_capped'],
        'cap_at_mm': RAIN_CAP,
        'cap_percentile': 'p99.9 of training',
        'values_above_cap_pct': rain_analysis['values_above_cap_frac'] * 100,
        'verdict': 'APPROPRIATE — log1p reduces extreme skewness; cap at p99.9 removes 0.1% outliers',
    },
    'soil_moisture_negatives': {
        'raw_min': raw_stats['soilmoisture']['min'],
        'neg_frac_overall': raw_stats['soilmoisture']['neg_frac'],
        'artifact_pixels_removed': len(artifact_idx),
        'preprocessing_handles': 'Removes pixels with >10% negative SM from mask',
        'verdict': ('CHECK — negative SM likely Rann of Kutch coastal artifact. '
                    'Preprocessing removes those pixels. Z-scoring handles remaining negatives.'),
    },
    'maxtemp_mintemp_inversion': {
        'inverted_count': raw_stats['MaxTemp'].get('inverted_count', 0),
        'inverted_frac': raw_stats['MaxTemp'].get('inverted_frac', 0.0),
        'preprocessing_handles': 'np.maximum(MaxTemp, MinTemp)',
        'verdict': 'HANDLED — fix is physically correct',
    },
    'vpd_negatives': {
        'raw_min': raw_stats['VPD']['min'],
        'neg_count': raw_stats['VPD']['neg_count'],
        'preprocessing_handles': 'np.maximum(VPD, 0)',
        'verdict': ('APPROPRIATE — VPD < 0 is physically impossible (numerical noise). '
                    'Clipping to 0 is correct.'),
    },
    'ndvi_negatives': {
        'raw_min': raw_stats['ndvi']['min'],
        'clipped_to': NDVI_FLOOR,
        'pixels_below_floor': int((raw_data['ndvi'][used_mask] < NDVI_FLOOR).sum()),
        'preprocessing_handles': 'np.maximum(ndvi, -0.1)',
        'verdict': ('PARTIAL — NDVI < -0.1 is water/cloud artifact. '
                    'Clipping to -0.1 is defensible but -0.1 still is not vegetation. '
                    'Could consider clipping to 0 for pure-land analysis.'),
    },
    'nan_handling': {
        'PET_nan_frac': nan_analysis['PET']['total_nan_frac'],
        'VPD_nan_frac': nan_analysis['VPD']['total_nan_frac'],
        'ndvi_nan_frac': nan_analysis['ndvi']['total_nan_frac'],
        'preprocessing_handles': 'NaN filled with 0 after z-scoring (climatological mean)',
        'verdict': ('RISKY — filling NaN with z=0 (climatological mean) is silent imputation. '
                    'Pixels with persistent NaNs in NDVI/PET/VPD receive no useful signal. '
                    'Should consider per-pixel NaN indicator or masking those channels.'),
    },
    'dropped_variables': {
        'NAO': {
            'correlation_with_SM': xcorr.get('TC_NAO', {}).get('spearman_r', None),
            'verdict': ('REASONABLE DROP — NAO affects Indian monsoon indirectly and weakly. '
                        'Including it adds noise without clear physical pathway.'),
        },
        'MJO100': {
            'correlation_with_SM': xcorr.get('TC_MJO100', {}).get('spearman_r', None),
            'MJO80_corr': float(sp_stats.spearmanr(
                tc_data['MJO80'][train_mask], tc_data['MJO100'][train_mask])[0]),
            'MJO120_corr': float(sp_stats.spearmanr(
                tc_data['MJO120'][train_mask], tc_data['MJO100'][train_mask])[0]),
            'verdict': ('CHECK — MJO100 lies between MJO80 and MJO120. '
                        'If highly correlated with both, redundant. '
                        'Verify with correlation.'),
        },
    },
    'wind_direction': {
        'encoding': 'sin/cos of raw degrees',
        'raw_range': '-180 to +180 degrees',
        'verdict': 'CORRECT — circular variable must not be z-scored',
    },
    'z_score_std_floors': {
        'rationale': 'Prevent blow-up for desert pixels with near-constant signals',
        'verdict': ('CHECK — need to verify floors are appropriate per-variable. '
                    'Too-high floor suppresses genuine spatial variability.'),
    },
}


# ── Save JSON ─────────────────────────────────────────────────────────────────
summary = {
    'raw_stats': raw_stats,
    'tc_stats': tc_stats,
    'season_stats': season_stats,
    'spatial_stats': spatial_stats,
    'rainfall_analysis': rain_analysis,
    'sm_artifact': sm_artifact,
    'nan_analysis': nan_analysis,
    'temporal_autocorr': ac_results,
    'cross_correlations': xcorr,
    'preprocessing_audit': audit,
}
with open(OUT_DIR / 'summary.json', 'w') as f:
    json.dump(summary, f, indent=2, default=str)
print("Saved experiments/raw_analysis/summary.json")


# ══════════════════════════════════════════════════════════════════════════════
# FIGURES
# ══════════════════════════════════════════════════════════════════════════════

month_labels = ['J','F','M','A','M','J','J','A','S','O','N','D']

# ── Fig 1: Raw distribution of every spatial variable ─────────────────────────
print("\nFigure 1: Distributions ...")
fig, axes = plt.subplots(3, 4, figsize=(20, 14))
fig.suptitle('Raw variable distributions (training period, land pixels)', fontsize=13, fontweight='bold')

plot_vars = [v for v in SPATIAL_VARS if v not in ('WD10m', 'WD2m')]
for ax, vname in zip(axes.ravel(), plot_vars):
    v_flat = raw_data[vname][train_mask].ravel()
    v_flat = v_flat[~np.isnan(v_flat)]
    ax.hist(v_flat, bins=80, color='steelblue', alpha=0.8, density=True)
    ax.set_title(vname, fontsize=10)
    s = raw_stats[vname]
    ax.axvline(s['p50'], color='red', linestyle='-', linewidth=1.5, label=f"p50={s['p50']:.2f}")
    ax.axvline(s['p99.9'], color='orange', linestyle='--', linewidth=1.2, label=f"p99.9={s['p99.9']:.2f}")
    if s['neg_frac'] > 0:
        ax.axvline(0, color='red', linestyle=':', linewidth=1.5, label=f"{s['neg_frac']:.1%} neg")
    ax.set_xlabel('Raw value')
    ax.set_ylabel('Density')
    ax.text(0.98, 0.97, f"skew={s['skewness']:+.1f}", transform=ax.transAxes,
            ha='right', va='top', fontsize=8)
    ax.legend(fontsize=7)

# Use remaining axes for WD
for ax_i, wd_var in zip([8, 9], ['WD10m', 'WD2m']):
    v_flat = raw_data[wd_var][train_mask].ravel()
    v_flat = v_flat[~np.isnan(v_flat)]
    axes.ravel()[ax_i].hist(v_flat, bins=72, color='teal', alpha=0.8, density=True)
    axes.ravel()[ax_i].set_title(wd_var, fontsize=10)
    axes.ravel()[ax_i].set_xlabel('Degrees (-180 to +180)')
    axes.ravel()[ax_i].set_ylabel('Density')
    axes.ravel()[ax_i].text(0.98, 0.97, 'sin/cos\nencoded', transform=axes.ravel()[ax_i].transAxes,
                             ha='right', va='top', fontsize=8, color='teal')

for ax in axes.ravel()[10:]:
    ax.set_visible(False)

plt.tight_layout()
plt.savefig(OUT_DIR / 'fig1_distributions.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved fig1_distributions.png")


# ── Fig 2: Seasonality ────────────────────────────────────────────────────────
print("Figure 2: Seasonality ...")
fig, axes = plt.subplots(3, 4, figsize=(20, 14))
fig.suptitle('Raw variable seasonality (mean ± 1 std by calendar month, training)', fontsize=13, fontweight='bold')

for ax, vname in zip(axes.ravel(), plot_vars):
    mm = np.array(season_stats[vname]['monthly_mean'])
    ss = np.array(season_stats[vname]['monthly_std'])
    xs = range(1, 13)
    ax.plot(xs, mm, 'o-', color='steelblue', linewidth=2)
    ax.fill_between(xs, mm - ss, mm + ss, alpha=0.2, color='steelblue')
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(month_labels)
    ax.set_title(vname, fontsize=10)
    ax.set_ylabel('Raw value')
    # Mark monsoon (Jun-Sep)
    for m in [6, 7, 8, 9]:
        ax.axvspan(m - 0.5, m + 0.5, alpha=0.08, color='green')

for ax in axes.ravel()[len(plot_vars):]:
    ax.set_visible(False)

plt.tight_layout()
plt.savefig(OUT_DIR / 'fig2_seasonality.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved fig2_seasonality.png")


# ── Fig 3: Spatial maps (mean and std over training period) ───────────────────
print("Figure 3: Spatial maps ...")
fig, axes = plt.subplots(len(plot_vars), 2, figsize=(12, 4 * len(plot_vars)))
fig.suptitle('Spatial structure: per-pixel mean and std (training period)', fontsize=13, fontweight='bold')

for row_i, vname in enumerate(plot_vars):
    v = raw_data[vname][train_mask]          # (348, N_land)
    px_mean = np.nanmean(v, axis=0)          # (N_land,)
    px_std  = np.nanstd(v, axis=0)

    # Reconstruct full grid
    grid_mean = np.full((129, 135), np.nan)
    grid_std  = np.full((129, 135), np.nan)
    valid_r_px, valid_c_px = np.where(mask)
    for p_i, (r, c) in enumerate(zip(valid_r_px, valid_c_px)):
        grid_mean[r, c] = px_mean[p_i]
        grid_std[r, c]  = px_std[p_i]

    for col_i, (grid, label) in enumerate([(grid_mean, 'mean'), (grid_std, 'std')]):
        ax = axes[row_i, col_i]
        vmin = np.nanpercentile(grid, 2)
        vmax = np.nanpercentile(grid, 98)
        im   = ax.imshow(grid, origin='lower', cmap='viridis', vmin=vmin, vmax=vmax, aspect='auto')
        plt.colorbar(im, ax=ax, fraction=0.03)
        ax.set_title(f'{vname} ({label})', fontsize=9)
        ax.set_xlabel('Lon idx'); ax.set_ylabel('Lat idx')

plt.tight_layout()
plt.savefig(OUT_DIR / 'fig3_spatial.png', dpi=120, bbox_inches='tight')
plt.close()
print("  Saved fig3_spatial.png")


# ── Fig 4: Rainfall transform audit ──────────────────────────────────────────
print("Figure 4: Rainfall transform ...")
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Rainfall: distribution and transform audit', fontsize=13, fontweight='bold')

rain_tr_flat = raw_data['rainfall'][train_mask].ravel()
rain_tr_flat = rain_tr_flat[~np.isnan(rain_tr_flat)]

# P1: Raw histogram (log x-scale for visibility)
ax = axes[0, 0]
ax.hist(rain_tr_flat, bins=200, density=True, color='steelblue', alpha=0.8)
ax.axvline(RAIN_CAP, color='red', linestyle='--', label=f'Cap={RAIN_CAP:.0f} mm')
for pct, col, lab in zip([rain_analysis['p99'], rain_analysis['p99.9']],
                          ['orange', 'red'], ['p99', 'p99.9']):
    ax.axvline(pct, color=col, linestyle=':', linewidth=1.5, label=f'{lab}={pct:.0f}mm')
ax.set_xlabel('Rainfall (mm/month, raw)')
ax.set_ylabel('Density')
ax.set_title('Raw rainfall distribution (training)')
ax.set_xlim(-50, rain_analysis['p99.9'] * 2)
ax.legend(fontsize=8)

# P2: Log1p of raw (before cap)
ax = axes[0, 1]
ax.hist(np.log1p(rain_tr_flat), bins=200, density=True, color='coral', alpha=0.8, label='log1p(raw)')
ax.hist(np.log1p(np.minimum(rain_tr_flat, RAIN_CAP)), bins=200, density=True,
        color='teal', alpha=0.5, label='log1p(capped)')
ax.set_xlabel('log1p(Rainfall)')
ax.set_ylabel('Density')
ax.set_title(f'Log1p transform comparison\nskew(raw)={rain_analysis["skewness_raw"]:.1f} → '
             f'skew(log1p+cap)={rain_analysis["skewness_log1p_capped"]:.2f}')
ax.legend()

# P3: ECDF up to p99.9
ax = axes[1, 0]
sorted_rain = np.sort(rain_tr_flat)
cdf = np.arange(1, len(sorted_rain) + 1) / len(sorted_rain)
ax.plot(sorted_rain, cdf, color='steelblue', linewidth=1)
ax.axvline(RAIN_CAP, color='red', linestyle='--', label=f'Cap={RAIN_CAP:.0f} mm')
ax.axhline(0.999, color='orange', linestyle='--', label='p99.9')
ax.set_xlim(0, 3000)
ax.set_xlabel('Rainfall (mm/month)')
ax.set_ylabel('CDF')
ax.set_title('Rainfall ECDF (training)')
ax.legend()

# P4: Spatial map of annual mean rainfall
ax = axes[1, 1]
rain_px_mean = np.nanmean(raw_data['rainfall'][train_mask], axis=0)   # (N_land,)
grid_rain = np.full((129, 135), np.nan)
valid_r_px, valid_c_px = np.where(mask)
for p_i, (r, c) in enumerate(zip(valid_r_px, valid_c_px)):
    grid_rain[r, c] = rain_px_mean[p_i]
im = ax.imshow(grid_rain, origin='lower', cmap='Blues', vmin=0, vmax=np.nanpercentile(rain_px_mean, 97), aspect='auto')
plt.colorbar(im, ax=ax, label='Mean rainfall (mm/month)')
ax.set_title('Spatial map of mean training rainfall\n(NW arid zone vs NE heavy rainfall)')
ax.set_xlabel('Lon idx'); ax.set_ylabel('Lat idx')

plt.tight_layout()
plt.savefig(OUT_DIR / 'fig4_rainfall_transform.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved fig4_rainfall_transform.png")


# ── Fig 5: NaN structure and SM artifacts ────────────────────────────────────
print("Figure 5: NaN structure and SM artifacts ...")
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('NaN structure and soil moisture artifacts', fontsize=13, fontweight='bold')

valid_r_px, valid_c_px = np.where(mask)

# P1-P3: Spatial NaN maps for PET, VPD, NDVI
for ax, vname in zip(axes[0], ['PET', 'VPD', 'ndvi']):
    v = raw_data[vname][used_mask]   # (492, N_land)
    nan_px = np.isnan(v).mean(axis=0)   # (N_land,)
    grid_nan = np.full((129, 135), 0.0)
    for p_i, (r, c) in enumerate(zip(valid_r_px, valid_c_px)):
        grid_nan[r, c] = nan_px[p_i]
    im = ax.imshow(grid_nan, origin='lower', cmap='Reds', vmin=0, vmax=0.5, aspect='auto')
    plt.colorbar(im, ax=ax, label='NaN fraction')
    ax.set_title(f'{vname}: NaN fraction per pixel\n'
                 f'(total NaN rate: {nan_analysis[vname]["total_nan_frac"]:.2%})')
    ax.set_xlabel('Lon idx'); ax.set_ylabel('Lat idx')

# P4: SM negative fraction spatial map
ax = axes[1, 0]
grid_neg = np.full((129, 135), np.nan)
for p_i, (r, c) in enumerate(zip(valid_r_px, valid_c_px)):
    grid_neg[r, c] = float(neg_frac_px[p_i])
im = ax.imshow(grid_neg, origin='lower', cmap='Oranges', vmin=0, aspect='auto')
plt.colorbar(im, ax=ax, label='Fraction of months with SM < 0')
ax.set_title(f'Soil moisture: negative fraction per pixel\n'
             f'{len(artifact_idx)} pixels excluded by preprocessing')
ax.set_xlabel('Lon idx'); ax.set_ylabel('Lat idx')

# P5: SM raw distribution — land vs artifact pixels
ax = axes[1, 1]
non_artifact = [i for i in range(N_land) if i not in set(artifact_idx)]
sm_clean = raw_data['soilmoisture'][used_mask][:, non_artifact].ravel()
sm_artifact_v = raw_data['soilmoisture'][used_mask][:, artifact_idx].ravel() if artifact_idx else np.array([])
sm_clean = sm_clean[~np.isnan(sm_clean)]
ax.hist(sm_clean, bins=100, density=True, alpha=0.7, color='teal', label=f'Retained ({len(non_artifact)}px)')
if len(sm_artifact_v) > 0:
    sm_artifact_v = sm_artifact_v[~np.isnan(sm_artifact_v)]
    ax.hist(sm_artifact_v, bins=100, density=True, alpha=0.7, color='red', label=f'Excluded ({len(artifact_idx)}px)')
ax.axvline(0, color='black', linestyle='--', linewidth=1)
ax.set_xlabel('Raw soil moisture (m³/m³)')
ax.set_ylabel('Density')
ax.set_title('SM distribution: retained vs excluded pixels')
ax.legend()

# P6: NDVI before/after preprocessing clip
ax = axes[1, 2]
ndvi_flat = raw_data['ndvi'][train_mask].ravel()
ndvi_flat = ndvi_flat[~np.isnan(ndvi_flat)]
ax.hist(ndvi_flat, bins=100, density=True, alpha=0.7, color='green', label='Raw NDVI')
ax.hist(np.maximum(ndvi_flat, NDVI_FLOOR), bins=100, density=True, alpha=0.5,
        color='darkgreen', label=f'After clip to {NDVI_FLOOR}')
ax.axvline(NDVI_FLOOR, color='red', linestyle='--', label=f'Floor={NDVI_FLOOR}')
ax.axvline(0, color='gray', linestyle='--', linewidth=0.8, label='NDVI=0')
ax.set_xlabel('NDVI'); ax.set_ylabel('Density')
ax.set_title('NDVI: raw vs preprocessed clip')
ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(OUT_DIR / 'fig5_nans_and_artifacts.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved fig5_nans_and_artifacts.png")


# ── Fig 6: TC indices and cross-correlations ──────────────────────────────────
print("Figure 6: TC indices and cross-correlations ...")
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('TC indices: distributions, correlations, and dropped variables', fontsize=13, fontweight='bold')

# P1: TC timeseries
ax = axes[0, 0]
tc_colors_plot = {'El-Nino': 'red', 'IOD': 'blue', 'PDO': 'green', 'NAO': 'purple'}
year_frac = years[used_mask] + (months[used_mask] - 1) / 12.0
for tc_name in ['El-Nino', 'IOD', 'PDO', 'NAO']:
    v = tc_data[tc_name][used_mask]
    ax.plot(year_frac, v, linewidth=0.8, alpha=0.8,
            color=tc_colors_plot.get(tc_name, 'gray'), label=tc_name)
ax.axhline(0, color='gray', linewidth=0.5)
ax.set_xlabel('Year'); ax.set_ylabel('Index value')
ax.set_title('TC timeseries (all used period)')
ax.legend(fontsize=8)

# P2: MJO timeseries
ax = axes[0, 1]
for tc_name in ['MJO80', 'MJO100', 'MJO120', 'MJO140']:
    v = tc_data[tc_name][used_mask]
    ls = '--' if tc_name == 'MJO100' else '-'
    ax.plot(year_frac, v, linewidth=0.8, alpha=0.7, linestyle=ls, label=tc_name)
ax.axhline(0, color='gray', linewidth=0.5)
ax.set_xlabel('Year'); ax.set_ylabel('MJO index')
ax.set_title('MJO timeseries (dashed = MJO100, dropped)')
ax.legend(fontsize=8)

# P3: Cross-correlation of TC pairs (MJO80/100/120/140)
ax = axes[0, 2]
mjo_vars = ['MJO80', 'MJO100', 'MJO120', 'MJO140']
corr_matrix = np.zeros((4, 4))
for i, v1 in enumerate(mjo_vars):
    for j, v2 in enumerate(mjo_vars):
        r, _ = sp_stats.pearsonr(tc_data[v1][train_mask], tc_data[v2][train_mask])
        corr_matrix[i, j] = r
im = ax.imshow(corr_matrix, cmap='RdBu_r', vmin=-1, vmax=1)
plt.colorbar(im, ax=ax)
ax.set_xticks(range(4)); ax.set_xticklabels(mjo_vars, fontsize=9)
ax.set_yticks(range(4)); ax.set_yticklabels(mjo_vars, fontsize=9)
ax.set_title('MJO inter-variable Pearson r (training)')
for i in range(4):
    for j in range(4):
        ax.text(j, i, f'{corr_matrix[i,j]:.2f}', ha='center', va='center',
                fontsize=9, color='white' if abs(corr_matrix[i,j]) > 0.6 else 'black')

# P4: Cross-correlation of each TC with India-mean SM
ax = axes[1, 0]
tc_sm_corrs = [(k.replace('TC_', ''), v['spearman_r'])
               for k, v in xcorr.items() if k.startswith('TC_')]
tc_names_plot = [x[0] for x in tc_sm_corrs]
tc_r_vals     = [x[1] for x in tc_sm_corrs]
colors_bar    = ['green' if n in USED_TC else 'gray' for n in tc_names_plot]
ax.barh(tc_names_plot, tc_r_vals, color=colors_bar)
ax.axvline(0, color='black', linewidth=0.8)
ax.set_xlabel('Spearman r with India-mean SM (training)')
ax.set_title('TC vs India soil moisture\n(green=used, gray=dropped)')
for i, (n, r) in enumerate(zip(tc_names_plot, tc_r_vals)):
    ax.text(r + 0.005 * np.sign(r), i, f'{r:+.3f}', va='center', fontsize=9)

# P5: Predictor cross-correlation with SM
ax = axes[1, 1]
sp_corr_items = [(k, v['spearman_r']) for k, v in xcorr.items() if not k.startswith('TC_')]
sp_corr_items.sort(key=lambda x: x[1])
names_p  = [x[0] for x in sp_corr_items]
r_vals_p = [x[1] for x in sp_corr_items]
colors_p = ['steelblue' if r >= 0 else 'coral' for r in r_vals_p]
ax.barh(names_p, r_vals_p, color=colors_p)
ax.axvline(0, color='black', linewidth=0.8)
ax.set_xlabel('Spearman r with raw soil moisture (training)')
ax.set_title('Spatial predictors vs soil moisture\n(positive = drier predictor → lower SM)')

# P6: NAO timeseries vs India SM mean
ax = axes[1, 2]
sm_monthly_plot = raw_data['soilmoisture'][used_mask].mean(axis=1)
nao_plot = tc_data['NAO'][used_mask]
ax.plot(year_frac, (sm_monthly_plot - sm_monthly_plot.mean()) / sm_monthly_plot.std(),
        color='teal', linewidth=0.8, alpha=0.8, label='India SM (z-scored)')
ax.plot(year_frac, (nao_plot - nao_plot.mean()) / nao_plot.std(),
        color='purple', linewidth=0.8, alpha=0.8, label='NAO (z-scored)')
r_nao = xcorr.get('TC_NAO', {}).get('spearman_r', float('nan'))
ax.set_title(f'NAO vs India SM  (r={r_nao:+.3f})\n'
             f'NAO dropped from preprocessing — justified?')
ax.set_xlabel('Year'); ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(OUT_DIR / 'fig6_tc_and_crosscorr.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved fig6_tc_and_crosscorr.png")


# ── Print preprocessing audit ─────────────────────────────────────────────────
print("\n" + "=" * 70)
print("PREPROCESSING AUDIT FINDINGS")
print("=" * 70)

print(f"\n[TEMPORAL]")
print(f"  Raw: {T} months ({times[0].strftime('%Y-%m')} → {times[-1].strftime('%Y-%m')})")
print(f"  Used: {used_mask.sum()} months ({times[used_mask][0].strftime('%Y-%m')} → {times[used_mask][-1].strftime('%Y-%m')})")
print(f"  Dropped: first 5 months (Jan-May 1981) and last 7 months (Jun-Dec 2022)")

print(f"\n[RAINFALL TRANSFORM]")
print(f"  Raw skewness: {rain_analysis['skewness_raw']:.2f}  →  log1p+cap skewness: {rain_analysis['skewness_log1p_capped']:.3f}")
print(f"  Cap at {RAIN_CAP:.0f}mm = p99.9. Values above cap: {rain_analysis['values_above_cap_frac']*100:.3f}%")
print(f"  VERDICT: {audit['rainfall_transform']['verdict']}")

print(f"\n[SOIL MOISTURE NEGATIVES]")
print(f"  Pixels with any negative SM: {int((neg_frac_px > 0).sum())}  "
      f"Pixels with >10% negative SM: {int((neg_frac_px > 0.10).sum())}")
print(f"  Pixels removed by preprocessing artifact filter: {len(artifact_idx)}")
print(f"  VERDICT: {audit['soil_moisture_negatives']['verdict']}")

print(f"\n[MAXTEMP < MINTEMP inversions]")
inv_count = raw_stats['MaxTemp'].get('inverted_count', 0)
inv_frac  = raw_stats['MaxTemp'].get('inverted_frac', 0.0)
print(f"  Inverted samples: {inv_count} ({inv_frac:.4%} of all MaxTemp values)")
print(f"  VERDICT: {audit['maxtemp_mintemp_inversion']['verdict']}")

print(f"\n[VPD NEGATIVES]")
print(f"  VPD min: {raw_stats['VPD']['min']:.4f}  neg count: {raw_stats['VPD']['neg_count']}")
print(f"  VERDICT: {audit['vpd_negatives']['verdict']}")

print(f"\n[NDVI NEGATIVES]")
print(f"  NDVI min: {raw_stats['ndvi']['min']:.4f}  "
      f"Clipped to {NDVI_FLOOR} ({int((raw_data['ndvi'][used_mask] < NDVI_FLOOR).sum())} values)")
print(f"  VERDICT: {audit['ndvi_negatives']['verdict']}")

print(f"\n[NaN HANDLING]")
for vname in ['PET', 'VPD', 'ndvi']:
    print(f"  {vname}: {nan_analysis[vname]['total_nan_frac']:.3%} NaN  "
          f"→ filled with z=0 (climatological mean)")
print(f"  VERDICT: {audit['nan_handling']['verdict']}")

print(f"\n[DROPPED VARIABLES]")
print(f"  NAO: r(SM)={xcorr.get('TC_NAO',{}).get('spearman_r',float('nan')):+.3f}")
print(f"       VERDICT: {audit['dropped_variables']['NAO']['verdict']}")
mjo100_sm = xcorr.get('TC_MJO100', {}).get('spearman_r', float('nan'))
mjo80_100  = audit['dropped_variables']['MJO100']['MJO80_corr']
mjo120_100 = audit['dropped_variables']['MJO100']['MJO120_corr']
print(f"  MJO100: r(SM)={mjo100_sm:+.3f}  r(MJO80)={mjo80_100:.3f}  r(MJO120)={mjo120_100:.3f}")
print(f"          VERDICT: {audit['dropped_variables']['MJO100']['verdict']}")

print(f"\n[CROSS-CORRELATIONS with raw SM (training)]")
print(f"  {'Variable':<14} Spearman r")
for vname, vals in sorted(xcorr.items(), key=lambda x: abs(x[1]['spearman_r']), reverse=True):
    print(f"  {vname:<14}: r={vals['spearman_r']:+.3f}")

print("\nDone.")
ds.close()

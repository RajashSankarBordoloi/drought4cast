"""
Comprehensive raw-data learnability analysis.

Run from drought4cast root:
    conda activate mamba && python scripts/analyse_data.py

Outputs:
    experiments/data_analysis.json       -- all numerical results
    experiments/data_analysis.png        -- 6-panel summary figure
    experiments/data_analysis_extra.png  -- extra diagnostic panels
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr
import json, warnings
from pathlib import Path

warnings.filterwarnings('ignore')
np.random.seed(42)

# ── Load ──────────────────────────────────────────────────────────────────────
DATA_PATH = 'data/processed/preprocessed_data_seq_len_6.npz'
d = np.load(DATA_PATH, allow_pickle=True)

X        = d['X_spatial']    # (492, 13, 4949) z-scored spatial features
TC       = d['X_telecon']    # (492, 6)  z-scored TC indices
y        = d['y']            # (492, 4949) int8: 0=SEV,1=MOD,2=ND
SMP      = d['SMP']          # (492, 4949) soil moisture percentile [0,1]
mask     = d['mask_refined'] # (129, 135) bool
lats     = d['lats']         # (129,)
lons     = d['lons']         # (135,)
times    = d['times_int']    # (492,) YYYYMM
tr_idx   = d['train_idx']    # (348,)
va_idx   = d['val_idx']      # (72,)
te_idx   = d['test_idx']     # (72,)
ch_names = [b.decode() for b in d['channel_names']]   # 13 names
tc_names = [b.decode() for b in d['telecon_names']]   # 6 names

months_arr = (times % 100).astype(int)   # 1-12 for each sample
years_arr  = (times // 100).astype(int)

tr = slice(int(tr_idx[0]), int(tr_idx[-1]) + 1)   # training time slice
va = slice(int(va_idx[0]), int(va_idx[-1]) + 1)
te = slice(int(te_idx[0]), int(te_idx[-1]) + 1)

valid_r, valid_c = np.where(mask)   # row/col of 4949 land pixels
N_pix = int(mask.sum())

sev = (y == 0).astype(np.float32)   # (492, 4949) binary SEV indicator


# ── 1. Class distribution ─────────────────────────────────────────────────────
print("1. Class distribution ...")
y_tr = y[tr]
class_freq = {c: float((y_tr == c).mean()) for c in [0, 1, 2]}
sev_freq_px = sev[tr].mean(axis=0)   # (N_pix,) per-pixel SEV rate

sev_by_month = np.array([
    sev[tr][months_arr[tr] == m].mean() if (months_arr[tr] == m).any() else np.nan
    for m in range(1, 13)
])
train_years  = sorted(set(years_arr[tr]))
sev_by_year  = np.array([sev[years_arr == yr].mean() for yr in train_years])


# ── 2. Temporal autocorrelation of SMP ───────────────────────────────────────
print("2. Temporal autocorrelation ...")
smp_tr = SMP[tr]   # (348, N_pix)
lags_ac = [1, 2, 3, 4, 6, 9, 12]
ac_by_lag = {}
for lag in lags_ac:
    # vectorized: flatten time axis, compute per-pixel then average
    a = smp_tr[:-lag]   # (T-lag, N)
    b = smp_tr[lag:]
    # subtract means
    a_m = a - a.mean(axis=0, keepdims=True)
    b_m = b - b.mean(axis=0, keepdims=True)
    num = (a_m * b_m).sum(axis=0)
    den = np.sqrt((a_m**2).sum(axis=0) * (b_m**2).sum(axis=0))
    r_px = np.where(den > 0, num / den, np.nan)
    ac_by_lag[lag] = float(np.nanmean(r_px))

rho1 = ac_by_lag[1]
N_eff_temporal = int(len(tr_idx) * (1 - rho1) / (1 + rho1))


# ── 3. Drought event statistics ───────────────────────────────────────────────
print("3. Event statistics ...")

trans_mat = np.zeros((3, 3))
for c_from in range(3):
    mask_from = y_tr[:-1] == c_from
    total = mask_from.sum()
    for c_to in range(3):
        trans_mat[c_from, c_to] = (y_tr[1:][mask_from] == c_to).sum() / total if total > 0 else 0.0

not_sev_mask = y_tr[:-1] != 0
onset_rate   = float((y_tr[1:][not_sev_mask] == 0).mean())
sev_mask_tr  = y_tr[:-1] == 0
persist_rate = float((y_tr[1:][sev_mask_tr] == 0).mean())

durations = []
for p in range(N_pix):
    seq = (y_tr[:, p] == 0).astype(int)
    in_run, length = False, 0
    for v in seq:
        if v == 1:
            in_run = True
            length += 1
        elif in_run:
            durations.append(length)
            in_run, length = False, 0
    if in_run and length > 0:
        durations.append(length)
durations = np.array(durations)

india_sev_ext = sev[tr].mean(axis=1)   # (348,) fraction of pixels in SEV
in_event, n_events = False, 0
for v in india_sev_ext:
    if v > 0.05:
        if not in_event:
            n_events += 1
        in_event = True
    else:
        in_event = False


# ── 4. Predictor-target Spearman correlation ──────────────────────────────────
print("4. Predictor-target correlations ...")
corrs = {}
T_tr = len(tr_idx)
for ch_i, ch_name in enumerate(ch_names):
    ch_corrs = []
    for lead in range(4):
        T_avail = T_tr - lead
        feat = X[tr.start : tr.start + T_avail, ch_i, :]
        tgt  = SMP[tr.start + lead : tr.start + T_avail + lead, :]
        r, _ = spearmanr(feat.ravel(), (-tgt).ravel())
        ch_corrs.append(float(r))
    corrs[ch_name] = ch_corrs

smp_mean_ts = SMP[tr].mean(axis=1)
for tc_i, tc_name in enumerate(tc_names):
    tc_corrs = []
    for lead in range(4):
        T_avail = T_tr - lead
        feat = TC[tr.start : tr.start + T_avail, tc_i]
        tgt  = smp_mean_ts[lead : T_avail + lead]
        r, _ = spearmanr(feat, -tgt)
        tc_corrs.append(float(r))
    corrs[tc_name] = tc_corrs


# ── 5. TC lag cross-correlation with India SEV extent ────────────────────────
print("5. TC lag cross-correlation ...")
sev_ext_all = sev.mean(axis=1)   # (492,)
lag_range   = list(range(-12, 13))
tc_lag_corr = {}
for tc_i, tc_name in enumerate(tc_names):
    tc_sig = TC[:, tc_i]
    lag_rs = []
    for lag in lag_range:
        if lag == 0:
            r, _ = pearsonr(tc_sig, sev_ext_all)
        elif lag > 0:
            r, _ = pearsonr(tc_sig[:-lag], sev_ext_all[lag:])
        else:
            l = -lag
            r, _ = pearsonr(tc_sig[l:], sev_ext_all[:-l])
        lag_rs.append(float(r))
    tc_lag_corr[tc_name] = lag_rs


# ── 6. Spatial autocorrelation of SMP ────────────────────────────────────────
print("6. Spatial autocorrelation (sampled) ...")

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2)**2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2)**2
    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

n_sample   = 400
sample_pix = np.random.choice(N_pix, n_sample, replace=False)
lat_px     = lats[valid_r[sample_pix]]
lon_px     = lons[valid_c[sample_pix]]
smp_sample = SMP[tr][:, sample_pix]   # (348, n_sample)

dist_mat = np.zeros((n_sample, n_sample))
corr_mat = np.zeros((n_sample, n_sample))
for i in range(n_sample):
    for j in range(i + 1, n_sample):
        d_km = float(haversine_km(lat_px[i], lon_px[i], lat_px[j], lon_px[j]))
        a = smp_sample[:, i]
        b = smp_sample[:, j]
        r = float(np.corrcoef(a, b)[0, 1])
        dist_mat[i, j] = dist_mat[j, i] = d_km
        corr_mat[i, j] = corr_mat[j, i] = r

bin_edges  = np.arange(0, 3500, 100)
bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
bin_corrs  = []
for b0, b1 in zip(bin_edges[:-1], bin_edges[1:]):
    m = (dist_mat > b0) & (dist_mat <= b1) & (dist_mat > 0)
    bin_corrs.append(float(corr_mat[m].mean()) if m.sum() > 0 else float('nan'))
bin_corrs_arr = np.array(bin_corrs)

decorr_idx = np.where(np.isfinite(bin_corrs_arr) & (bin_corrs_arr < 1 / np.e))[0]
decorr_length_km = float(bin_centers[decorr_idx[0]]) if len(decorr_idx) > 0 else None

grid_cell_km = 0.25 * 111.0   # km per grid cell
india_area_km2   = N_pix * grid_cell_km ** 2
decorr_area_km2  = np.pi * (decorr_length_km ** 2) if decorr_length_km else None
n_spatial_indep  = int(india_area_km2 / decorr_area_km2) if decorr_area_km2 else None


# ── 7. Train vs test distribution shift ──────────────────────────────────────
print("7. Train vs test distribution ...")
sev_freq_tr = float(sev[tr].mean())
sev_freq_va = float(sev[va].mean())
sev_freq_te = float(sev[te].mean())
smp_mean_tr = float(SMP[tr].mean())
smp_mean_va = float(SMP[va].mean())
smp_mean_te = float(SMP[te].mean())
tc_mean_tr  = TC[tr].mean(axis=0)
tc_mean_te  = TC[te].mean(axis=0)

sev_ext_by_year = {}
for yr in sorted(set(years_arr)):
    idx = np.where(years_arr == yr)[0]
    sev_ext_by_year[yr] = float(sev[idx].mean())

smp_annual = np.array([SMP[years_arr == yr].mean() for yr in sorted(set(years_arr))])
all_years  = sorted(set(years_arr))


# ── 8. Persistence upper bound ────────────────────────────────────────────────
print("8. Persistence upper bound ...")

def hss_multiclass(y_true, y_pred):
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    N = len(y_true)
    n_obs = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            n_obs[i, j] = ((y_true == i) & (y_pred == j)).sum()
    correct  = n_obs.diagonal().sum()
    expected = (n_obs.sum(axis=1) * n_obs.sum(axis=0)).sum() / N
    return float((correct - expected) / (N - expected))

hss_persist_tr = hss_multiclass(y_tr[1:], y_tr[:-1])
y_te           = y[te]
hss_persist_te = hss_multiclass(y_te[1:], y_te[:-1])

sev_true_te = (y_te[1:] == 0).ravel()
sev_pred_te = (y_te[:-1] == 0).ravel()
tp = float((sev_true_te & sev_pred_te).sum())
fp = float((~sev_true_te & sev_pred_te).sum())
fn = float((sev_true_te & ~sev_pred_te).sum())
persist_recall_sev = tp / (tp + fn) if (tp + fn) > 0 else 0.0
persist_prec_sev   = tp / (tp + fp) if (tp + fp) > 0 else 0.0
persist_f1_sev     = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0


# ── 9. Per-pixel persistence HSS ─────────────────────────────────────────────
print("9. Per-pixel persistence HSS ...")
persist_hss_px = np.array([
    hss_multiclass(y_te[1:, p], y_te[:-1, p])
    for p in range(N_pix)
])


# ── Compile results ───────────────────────────────────────────────────────────
results = {
    'n_pixels': N_pix,
    'n_months': {'train': len(tr_idx), 'val': len(va_idx), 'test': len(te_idx)},
    'class_freq_train': class_freq,
    'sev_freq': {'train': sev_freq_tr, 'val': sev_freq_va, 'test': sev_freq_te},
    'smp_mean': {'train': smp_mean_tr, 'val': smp_mean_va, 'test': smp_mean_te},
    'sev_by_month': dict(zip(range(1, 13), [float(v) for v in sev_by_month])),
    'temporal_autocorr_SMP': ac_by_lag,
    'N_eff_temporal': N_eff_temporal,
    'transition_matrix': {
        'row_from_col_to_classes': ['SEV', 'MOD', 'ND'],
        'values': trans_mat.tolist(),
    },
    'onset_rate':   onset_rate,
    'persist_rate': persist_rate,
    'duration_stats': {
        'mean_months': float(durations.mean()),
        'median_months': float(np.median(durations)),
        'p90_months': float(np.percentile(durations, 90)),
        'max_months': int(durations.max()),
        'n_events_total': len(durations),
        'n_india_events': n_events,
    },
    'predictor_spearman_vs_neg_SMP': corrs,
    'tc_lag_cross_corr_with_sev_extent': {
        'lag_months': lag_range,
        'note': 'positive lag = TC leads drought',
        **tc_lag_corr,
    },
    'spatial_autocorr': {
        'bin_centers_km': bin_centers.tolist(),
        'mean_corr': bin_corrs,
        'decorr_length_km': decorr_length_km,
        'n_spatial_independent': n_spatial_indep,
    },
    'train_vs_test': {
        'tc_mean_train': dict(zip(tc_names, tc_mean_tr.tolist())),
        'tc_mean_test':  dict(zip(tc_names, tc_mean_te.tolist())),
        'sev_by_year': {str(yr): v for yr, v in sev_ext_by_year.items()},
    },
    'persistence_upper_bound': {
        'hss_train': float(hss_persist_tr),
        'hss_test':  float(hss_persist_te),
        'f1_sev_test': float(persist_f1_sev),
        'recall_sev_test': float(persist_recall_sev),
        'prec_sev_test': float(persist_prec_sev),
    },
}

Path('experiments').mkdir(exist_ok=True)
with open('experiments/data_analysis.json', 'w') as f:
    json.dump(results, f, indent=2)
print("Saved experiments/data_analysis.json")


# ── Figure 1: 6-panel summary ─────────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('Drought4cast — Raw Data Learnability Analysis', fontsize=14, fontweight='bold')

# P1: SEV frequency map
ax = axes[0, 0]
sev_map = np.full((129, 135), np.nan)
for p, (r, c) in enumerate(zip(valid_r, valid_c)):
    sev_map[r, c] = sev_freq_px[p]
im = ax.imshow(sev_map, origin='lower', cmap='OrRd', vmin=0, vmax=0.25)
plt.colorbar(im, ax=ax, label='SEV rate')
ax.set_title('Training SEV frequency per pixel')
ax.set_xlabel('Longitude index'); ax.set_ylabel('Latitude index')

# P2: Temporal autocorrelation
ax = axes[0, 1]
ax.bar(list(ac_by_lag.keys()), list(ac_by_lag.values()), color='steelblue', width=0.6)
ax.axhline(1 / np.e, color='red', linestyle='--', label='1/e ≈ 0.37')
ax.set_xlabel('Lag (months)'); ax.set_ylabel('Mean Pearson r (SMP)')
ax.set_title(f'SMP temporal autocorrelation\nN_eff ≈ {N_eff_temporal} (of {len(tr_idx)} months)')
ax.legend()

# P3: Spatial autocorrelation
ax = axes[0, 2]
valid_b = np.isfinite(bin_corrs_arr)
ax.plot(bin_centers[valid_b], bin_corrs_arr[valid_b], 'o-', color='teal', markersize=4)
ax.axhline(1 / np.e, color='red', linestyle='--', label='1/e')
if decorr_length_km:
    ax.axvline(decorr_length_km, color='orange', linestyle='--',
               label=f'Decorr ≈ {decorr_length_km:.0f} km')
ax.set_xlabel('Distance (km)'); ax.set_ylabel('Mean Pearson r (SMP)')
ax.set_title(f'SMP spatial autocorrelation\n~{n_spatial_indep} independent regions over India')
ax.legend()

# P4: Feature-target Spearman heatmap
ax = axes[1, 0]
feat_names_plot = ch_names + tc_names
corr_arr = np.array([corrs[f] for f in feat_names_plot])
im = ax.imshow(corr_arr, aspect='auto', cmap='RdBu_r', vmin=-0.6, vmax=0.6)
ax.set_xticks(range(4)); ax.set_xticklabels(['Lead 0', 'Lead 1', 'Lead 2', 'Lead 3'])
ax.set_yticks(range(len(feat_names_plot))); ax.set_yticklabels(feat_names_plot, fontsize=8)
plt.colorbar(im, ax=ax, label='Spearman r with −SMP')
ax.set_title('Predictor → drought correlation\n(positive = high feature → drier)')
for i, name in enumerate(feat_names_plot):
    for j in range(4):
        val = corrs[name][j]
        ax.text(j, i, f'{val:.2f}', ha='center', va='center', fontsize=6,
                color='white' if abs(val) > 0.3 else 'black')

# P5: SEV by month
ax = axes[1, 1]
ax.bar(range(1, 13), sev_by_month, color='coral', edgecolor='darkred', linewidth=0.5)
ax.set_xticks(range(1, 13))
ax.set_xticklabels(['J','F','M','A','M','J','J','A','S','O','N','D'])
ax.set_ylabel('Fraction of pixels in SEV')
ax.set_title('SEV prevalence by calendar month (training)')

# P6: TC lag cross-correlation
ax = axes[1, 2]
tc_colors = {'El-Nino': 'red', 'IOD': 'blue', 'PDO': 'green',
             'MJO80': 'purple', 'MJO120': 'orange', 'MJO140': 'brown'}
for tc_name in tc_names:
    ax.plot(lag_range, tc_lag_corr[tc_name], 'o-', markersize=3,
            label=tc_name, color=tc_colors.get(tc_name, 'gray'))
ax.axhline(0, color='gray', linewidth=0.8)
ax.axvline(0, color='gray', linestyle='--', linewidth=0.8)
ax.set_xlabel('Lag (months, positive = TC leads drought)')
ax.set_ylabel('Pearson r with India SEV extent')
ax.set_title('TC index lag cross-correlation\nwith India-wide SEV extent')
ax.legend(fontsize=7)

plt.tight_layout()
plt.savefig('experiments/data_analysis.png', dpi=150, bbox_inches='tight')
print("Saved experiments/data_analysis.png")
plt.close()


# ── Figure 2: Extra panels ────────────────────────────────────────────────────
fig2, axes2 = plt.subplots(2, 3, figsize=(18, 10))
fig2.suptitle('Drought4cast — Extra Diagnostics', fontsize=14, fontweight='bold')

# P1: Duration histogram
ax = axes2[0, 0]
ax.hist(durations, bins=range(1, min(int(durations.max()) + 2, 30)),
        color='darkorange', edgecolor='black', linewidth=0.5, density=True)
ax.axvline(float(durations.mean()), color='red', linestyle='--',
           label=f'Mean={durations.mean():.1f}m')
ax.set_xlabel('Consecutive SEV months (per pixel-event)')
ax.set_ylabel('Density')
ax.set_title(f'Drought event duration distribution\n({len(durations)} events, {N_pix} pixels, {len(tr_idx)} months)')
ax.legend()

# P2: Transition matrix
ax = axes2[0, 1]
labels = ['SEV', 'MOD', 'ND']
im2 = ax.imshow(trans_mat, cmap='Blues', vmin=0, vmax=1)
plt.colorbar(im2, ax=ax, label='Probability')
ax.set_xticks([0, 1, 2]); ax.set_xticklabels(labels)
ax.set_yticks([0, 1, 2]); ax.set_yticklabels(labels)
ax.set_xlabel('Class at t+1'); ax.set_ylabel('Class at t')
ax.set_title(f'Transition matrix P(class_{{t+1}} | class_t)\n'
             f'persist_SEV={persist_rate:.3f}  onset_SEV={onset_rate:.4f}')
for i in range(3):
    for j in range(3):
        ax.text(j, i, f'{trans_mat[i, j]:.3f}', ha='center', va='center',
                fontsize=11, color='white' if trans_mat[i, j] > 0.5 else 'black')

# P3: SEV extent by year
ax = axes2[0, 2]
def yr_color(yr):
    if yr <= 2010: return 'steelblue'
    if yr <= 2016: return 'orange'
    return 'red'
all_yr_list  = sorted(sev_ext_by_year.keys())
sev_ext_vals = [sev_ext_by_year[yr] for yr in all_yr_list]
ax.bar(all_yr_list, sev_ext_vals, color=[yr_color(yr) for yr in all_yr_list], edgecolor='none')
ax.axvline(2010.5, color='black', linestyle='--', linewidth=1)
ax.axvline(2016.5, color='black', linestyle='--', linewidth=1)
ax.set_xlabel('Year'); ax.set_ylabel('Mean SEV extent')
ax.set_title('Annual mean SEV extent\n(blue=train, orange=val, red=test)')

# P4: SMP annual trend
ax = axes2[1, 0]
ax.plot(all_years, smp_annual, 'o-', color='teal', markersize=4)
ax.axvline(2010.5, color='black', linestyle='--', linewidth=1)
ax.axvline(2016.5, color='black', linestyle='--', linewidth=1)
z = np.polyfit(all_years, smp_annual, 1)
ax.plot(all_years, np.poly1d(z)(np.array(all_years)), 'r--',
        label=f'Trend: {z[0]*10:.4f}/decade')
ax.set_xlabel('Year'); ax.set_ylabel('Mean SMP')
ax.set_title('Annual mean SMP trend'); ax.legend()

# P5: Per-pixel persistence HSS vs SEV frequency
ax = axes2[1, 1]
ax.scatter(sev_freq_px, persist_hss_px, alpha=0.05, s=4, color='navy')
valid_px = np.isfinite(persist_hss_px)
z2 = np.polyfit(sev_freq_px[valid_px], persist_hss_px[valid_px], 1)
xr = np.linspace(0, float(sev_freq_px.max()), 100)
ax.plot(xr, np.poly1d(z2)(xr), 'r-', linewidth=1.5, label='Linear fit')
ax.set_xlabel('SEV frequency (training)')
ax.set_ylabel('Persistence HSS (test, per pixel)')
ax.set_title('Per-pixel persistence skill vs SEV prevalence\n(arid zones → low HSS)')
ax.legend()

# P6: El-Nino × IOD phase vs SEV extent
ax = axes2[1, 2]
el_nino = TC[:, 0]
iod     = TC[:, 1]
sc = ax.scatter(el_nino[tr], iod[tr], c=india_sev_ext, cmap='OrRd',
                alpha=0.7, s=20, vmin=0, vmax=0.15)
plt.colorbar(sc, ax=ax, label='India SEV extent')
ax.set_xlabel('El-Nino (z-scored)'); ax.set_ylabel('IOD (z-scored)')
ax.set_title('El-Nino × IOD vs India SEV extent (training)')
ax.axhline(0, color='gray', linewidth=0.5); ax.axvline(0, color='gray', linewidth=0.5)

plt.tight_layout()
plt.savefig('experiments/data_analysis_extra.png', dpi=150, bbox_inches='tight')
print("Saved experiments/data_analysis_extra.png")
plt.close()


# ── Print summary ─────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("KEY LEARNABILITY FINDINGS")
print("=" * 70)

print(f"\n[CLASS IMBALANCE]")
print(f"  Train:  SEV={class_freq[0]:.3f}  MOD={class_freq[1]:.3f}  ND={class_freq[2]:.3f}")
print(f"  Test SEV freq: {sev_freq_te:.4f}  (train: {sev_freq_tr:.4f})")

print(f"\n[TEMPORAL AUTOCORRELATION]")
print(f"  Lag-1 r = {ac_by_lag[1]:.3f}  =>  N_eff = {N_eff_temporal} (of {len(tr_idx)} months)")
for lag in lags_ac:
    print(f"  Lag-{lag:2d}: r = {ac_by_lag[lag]:.3f}")

print(f"\n[SPATIAL AUTOCORRELATION]")
print(f"  Decorrelation length: {decorr_length_km:.0f} km  "
      f"(grid cell = {grid_cell_km:.1f} km)")
if n_spatial_indep:
    print(f"  ~{n_spatial_indep} spatially independent regions over India")

print(f"\n[DROUGHT EVENT DYNAMICS]")
print(f"  Onset rate   P(SEV | not-SEV): {onset_rate:.4f}")
print(f"  Persist rate P(SEV | SEV):     {persist_rate:.4f}")
print(f"  Asymmetry: {persist_rate/onset_rate:.1f}x more likely to persist than onset")
print(f"  Duration: mean={durations.mean():.2f}m, p90={np.percentile(durations,90):.0f}m, max={durations.max()}m")
print(f"  Independent India drought events (>5% pixels): {n_events}")

print(f"\n[TRANSITION MATRIX (training)]")
print(f"  From\\To   SEV    MOD    ND")
for i, lf in enumerate(['SEV', 'MOD', 'ND']):
    row = '  '.join(f'{trans_mat[i, j]:.3f}' for j in range(3))
    print(f"  {lf}:    {row}")

print(f"\n[PREDICTOR-TARGET SPEARMAN (positive = drier)]")
print(f"  {'Feature':<20} L0     L1     L2     L3")
for k, v in sorted(corrs.items(), key=lambda x: abs(x[1][1]), reverse=True):
    print(f"  {k:<20} {v[0]:+.3f}  {v[1]:+.3f}  {v[2]:+.3f}  {v[3]:+.3f}")

print(f"\n[PERSISTENCE UPPER BOUND]")
print(f"  HSS (train): {hss_persist_tr:.4f}  HSS (test): {hss_persist_te:.4f}")
print(f"  SEV: recall={persist_recall_sev:.3f}  prec={persist_prec_sev:.3f}  F1={persist_f1_sev:.3f}")

print(f"\n[TC LAG CORRELATIONS WITH INDIA SEV EXTENT]")
for tc_name in tc_names:
    lrs = tc_lag_corr[tc_name]
    peak_idx = int(np.argmax(np.abs(lrs)))
    peak_lag  = lag_range[peak_idx]
    peak_r    = lrs[peak_idx]
    print(f"  {tc_name:<12}: peak r={peak_r:+.3f} at lag={peak_lag:+d} months")

print(f"\n[TRAIN vs TEST SHIFT]")
print(f"  SMP mean: train={smp_mean_tr:.4f}  val={smp_mean_va:.4f}  test={smp_mean_te:.4f}")
print(f"  SEV freq: train={sev_freq_tr:.4f}  val={sev_freq_va:.4f}  test={sev_freq_te:.4f}")
for tc_name, tr_v, te_v in zip(tc_names, tc_mean_tr.tolist(), tc_mean_te.tolist()):
    print(f"  {tc_name:<12}: train={tr_v:+.3f}  test={te_v:+.3f}")

print("\nDone.")

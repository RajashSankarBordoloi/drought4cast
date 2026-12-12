#!/usr/bin/env python3
"""
Comprehensive diagnostic for leads 2 and 3 performance ceiling.

Tests the following hypotheses:
  H1: Autocorrelation of drought labels decays fast → caps what's learnable
  H2: Model predictions at leads 2/3 are essentially persistence
       (high spatial correlation with current SMP vs actual lead-2/3 targets)
  H3: Model diversity at each lead — are lead=2/3 outputs nearly identical to lead=1?
  H4: Training convergence — reconstruct from logs what epoch wins at each lead
  H5: Onset/recovery composition of training targets at each lead
  H6: What fraction of the HSS gap vs persistence is closeable?

No GPUs required for most tests. Model-loading tests use seed=42 checkpoints.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from config import CRISPConfig
from data.dataset import DroughtDataset

# ── Paths ────────────────────────────────────────────────────────────────────
NPZ   = "data/processed/preprocessed_data_seq_len_6.npz"
CKPT  = {
    1: "checkpoints/best_model.pt",
    2: "checkpoints/mamba_dual_lead2_seed_42/best_model.pt",
    3: "checkpoints/mamba_dual_lead3_seed_42/best_model.pt",
}
OUT_DIR = Path("experiments")
OUT_DIR.mkdir(exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════
# 1. Load raw NPZ data
# ═══════════════════════════════════════════════════════════════════════════
print("=" * 70)
print("Loading NPZ ...")
data   = np.load(NPZ, allow_pickle=False)
y      = data["y"].astype(np.int8)          # (T, N_pix)  0=SEV,1=MOD,2=ND,-1=inv
smp    = data["SMP"].astype(np.float32)     # (T, N_pix)
T_tot  = y.shape[0]
times  = data["times_int"]                  # (T,) YYYYMM

tr_idx  = data["train_idx"]                 # (348,)
val_idx = data["val_idx"]                   # (72,)
tst_idx = data["test_idx"]                  # (72,)

mask     = data["mask_refined"].astype(bool)
valid_r, valid_c = np.where(mask)
N_pix    = int(mask.sum())

print(f"  T={T_tot}  N_pix={N_pix}  times {times[0]}..{times[-1]}")
print(f"  train={len(tr_idx)}  val={len(val_idx)}  test={len(tst_idx)}")


# ═══════════════════════════════════════════════════════════════════════════
# 2. H1: Autocorrelation of drought labels at lags 1, 2, 3
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("H1: Drought state autocorrelation at lags 1/2/3")

# Use binary SEV indicator for simplicity
sev_bin = (y == 0).astype(np.float32)  # (T, N_pix)  1=SEV, 0=other/invalid

# Compute over TRAINING indices only (avoid leakage)
tr_set = set(tr_idx.tolist())
valid_t_train = [t for t in tr_idx if t >= 3]  # need lag 3

sev_means = sev_bin.mean(axis=1)  # global SEV fraction per month

autocorr = {}
for lag in [1, 2, 3]:
    pairs = [(t, t + lag) for t in valid_t_train
             if (t + lag) in tr_set]
    if not pairs:
        autocorr[lag] = float("nan")
        continue
    # Per-pixel Pearson correlation averaged across land pixels
    t_vals  = np.array([p[0] for p in pairs])
    tl_vals = np.array([p[1] for p in pairs])

    # Focus on valid pixels with non-trivial variance
    x_mat  = sev_bin[t_vals]    # (n_pairs, N_pix)
    y_mat  = sev_bin[tl_vals]   # (n_pairs, N_pix)

    # Remove pixels with zero variance (always ND)
    pixel_var = x_mat.var(axis=0)
    keep = pixel_var > 0
    x_k = x_mat[:, keep]
    y_k = y_mat[:, keep]

    # Per-pixel correlation
    xm = x_k - x_k.mean(0)
    ym = y_k - y_k.mean(0)
    num = (xm * ym).mean(0)
    den = np.sqrt(xm.var(0) * ym.var(0))
    r   = np.where(den > 0, num / den, 0.0)
    autocorr[lag] = float(r.mean())
    print(f"  lag={lag}: mean per-pixel r = {autocorr[lag]:.4f}  "
          f"(n_pairs={len(pairs)}, n_pixels={keep.sum()})")

# Also compute SMP autocorrelation
print("\n  SMP (continuous) autocorrelation:")
smp_autocorr = {}
for lag in [1, 2, 3]:
    pairs = [(t, t + lag) for t in valid_t_train
             if (t + lag) in tr_set]
    t_vals  = np.array([p[0] for p in pairs])
    tl_vals = np.array([p[1] for p in pairs])
    x_mat = smp[t_vals];  y_mat = smp[tl_vals]
    xm = x_mat - x_mat.mean(0);  ym = y_mat - y_mat.mean(0)
    num = (xm * ym).mean(0);  den = np.sqrt(xm.var(0) * ym.var(0))
    r = np.where(den > 0, num / den, 0.0)
    smp_autocorr[lag] = float(r.mean())
    print(f"  lag={lag}: mean per-pixel r(SMP) = {smp_autocorr[lag]:.4f}")

# Theoretical ceiling: if model perfectly captures autocorrelation
# HSS_ceiling ≈ some function of autocorr — not exact but indicative
# The soft-persistence AUC at each lag sets the achievable ceiling
print(f"\n  => Autocorrelation ceiling: lag-1={autocorr[1]:.3f}, lag-2={autocorr[2]:.3f}, lag-3={autocorr[3]:.3f}")


# ═══════════════════════════════════════════════════════════════════════════
# 3. H5: Onset / Recovery / Persistence composition at each lead
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("H5: Onset/Recovery/Persistence pixel-level composition at each lead (train split)")

SEQ_LEN = 6
for lead in [1, 2, 3]:
    # valid_t: last input step
    valid_train_t = [t for t in tr_idx
                     if t >= SEQ_LEN - 1 and t + lead <= max(tr_idx)]

    n_sev_total   = 0
    n_onset       = 0   # current ND → target SEV
    n_persist_sev = 0   # current SEV → target SEV
    n_recovery    = 0   # current SEV → target ND
    n_total_land  = 0

    for t in valid_train_t:
        cur_y  = y[t]          # (N_pix,)  current drought state
        tgt_y  = y[t + lead]   # (N_pix,)  target drought state

        valid  = (cur_y >= 0) & (tgt_y >= 0)
        cur    = cur_y[valid]
        tgt    = tgt_y[valid]
        n_total_land  += valid.sum()

        n_sev_total   += (tgt == 0).sum()
        n_onset       += ((cur != 0) & (tgt == 0)).sum()   # not-SEV → SEV
        n_persist_sev += ((cur == 0) & (tgt == 0)).sum()   # SEV → SEV
        n_recovery    += ((cur == 0) & (tgt != 0)).sum()   # SEV → not-SEV

    if n_total_land > 0:
        sev_frac     = n_sev_total / n_total_land
        onset_frac   = n_onset / n_total_land
        persist_frac = n_persist_sev / n_total_land
        recov_frac   = n_recovery / n_total_land
        # Fraction of SEV in target that came from onset
        onset_of_sev = n_onset / n_sev_total if n_sev_total > 0 else 0

        print(f"\n  Lead={lead}:")
        print(f"    SEV freq in target   = {sev_frac:.4f}  ({n_sev_total:,}/{n_total_land:,} pixels)")
        print(f"    SEV→SEV (persist)    = {persist_frac:.4f}  ({n_persist_sev:,})")
        print(f"    notSEV→SEV (onset)   = {onset_frac:.4f}  ({n_onset:,})")
        print(f"    SEV→notSEV (recovery)= {recov_frac:.4f}  ({n_recovery:,})")
        print(f"    Onset fraction of all target SEV = {onset_of_sev:.3f}")
        print(f"    => {100*(1-onset_of_sev):.1f}% of target SEV is 'persistent' SEV (persistence would get these right)")


# ═══════════════════════════════════════════════════════════════════════════
# 4. H2 & H3: Model predictions vs persistence — load checkpoints
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("H2/H3: Model output analysis — loading checkpoints ...")

from models.drought_mamba import DroughtMamba
from data.calibration import apply_temperature

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"  Device: {device}")

results_by_lead = {}

for lead in [1, 2, 3]:
    ckpt_path = CKPT[lead]
    if not os.path.exists(ckpt_path):
        print(f"  [SKIP] lead={lead}: checkpoint not found at {ckpt_path}")
        continue

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    T_scale = ckpt.get("val_metrics", {}).get("temperature", None)

    cfg = CRISPConfig()
    cfg.lead        = lead
    cfg.patch_spatial = False
    cfg.dual_stream   = True
    cfg.spatial_mamba = False

    model = DroughtMamba(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # Load temperature from checkpoint metadata or use default
    # Try to recover temperature from the training log
    T_val = 1.0
    log_dir = os.path.dirname(ckpt_path) + "/../../logs"
    # Try to find from ckpt
    if "cfg" in ckpt and hasattr(ckpt["cfg"], "__dict__"):
        pass

    print(f"\n  lead={lead}  ckpt_epoch={ckpt.get('epoch','?')}  "
          f"val_HSS={ckpt.get('best_score',float('nan')):.4f}")

    # Build test dataset
    ds = DroughtDataset(NPZ, cfg, "test")

    # Collect predictions and targets
    all_probs   = []   # model P(SEV) per pixel
    all_targets = []   # true class
    all_smp_cur = []   # current SMP at t (for persistence baseline)
    all_t_vals  = []

    from torch.utils.data import DataLoader
    loader = DataLoader(ds, batch_size=4, shuffle=False, num_workers=0)

    with torch.no_grad():
        for batch_i, batch in enumerate(loader):
            x, y_batch = batch
            x = x.to(device, non_blocking=True)
            out = model(x)
            probs = F.softmax(out["logits"], dim=1)  # (B, 3, H, W)

            # P(SEV) for each pixel
            p_sev = probs[:, 0]  # (B, H, W)

            # Current SMP from input: channel 16, last timestep → (B, H, W)
            # ch 16 = continuous SMP [0,1], ocean = 0
            smp_now = x[:, 16, -1, :, :]  # (B, H, W) on device

            all_probs.append(p_sev.cpu().numpy())
            all_targets.append(y_batch.numpy())
            all_smp_cur.append(smp_now.cpu().numpy())

    all_probs   = np.concatenate(all_probs,   axis=0)   # (N, H, W)
    all_targets = np.concatenate(all_targets, axis=0)   # (N, H, W)
    all_smp_cur = np.concatenate(all_smp_cur, axis=0)   # (N, H, W)

    # Mask to valid land pixels
    mask_3d = mask[np.newaxis]  # (1, H, W)
    valid_3d = (all_targets >= 0) & mask_3d

    p_sev_land  = all_probs[valid_3d]           # (V,)
    tgt_land    = all_targets[valid_3d]          # (V,)
    smp_land    = all_smp_cur[valid_3d]          # (V,)

    # H2: correlation between P(SEV) and current SMP (≈persistence)
    # Low SMP → drought → high P(SEV) if model is using persistence
    # Correlation should be negative: SMP low ↔ P(SEV) high
    r_smp_psev = np.corrcoef(-smp_land, p_sev_land)[0, 1]

    # Also compute with true target (does P(SEV) actually predict drought?)
    tgt_sev_bin = (tgt_land == 0).astype(np.float32)
    r_tgt_psev  = np.corrcoef(tgt_sev_bin, p_sev_land)[0, 1]

    # H3: model output stats
    p_sev_mean = p_sev_land.mean()
    p_sev_std  = p_sev_land.std()
    frac_above_thr = (p_sev_land > 0.20).mean()

    # AUC-like computation: P(SEV) rank correlation with SEV indicator
    from sklearn.metrics import roc_auc_score
    try:
        auc = roc_auc_score(tgt_sev_bin.astype(int), p_sev_land)
    except Exception:
        auc = float("nan")

    print(f"    P(SEV) stats:  mean={p_sev_mean:.4f}  std={p_sev_std:.4f}")
    print(f"    Pixels above thr=0.20: {100*frac_above_thr:.1f}%  (SEV base rate={tgt_sev_bin.mean():.4f})")
    print(f"    Correlation  P(SEV) vs -SMP_current (persistence signal): r = {r_smp_psev:.4f}")
    print(f"    Correlation  P(SEV) vs true_SEV_target:                   r = {r_tgt_psev:.4f}")
    print(f"    AUC (P(SEV) vs true SEV):  {auc:.4f}")

    # Ratio: how much signal comes from persistence vs genuine prediction?
    # If r_smp_psev >> r_tgt_psev, model is mostly doing persistence
    if r_tgt_psev > 0:
        persistence_fraction = r_smp_psev / r_tgt_psev
        print(f"    Persistence fraction of model signal: {persistence_fraction:.3f}")

    results_by_lead[lead] = {
        "r_persistence": r_smp_psev,
        "r_target":      r_tgt_psev,
        "auc":           auc,
        "p_sev_mean":    p_sev_mean,
        "p_sev_std":     p_sev_std,
        "frac_above_020":frac_above_thr,
        "sev_base_rate": tgt_sev_bin.mean(),
    }

    del model, all_probs, all_targets, all_smp_cur


# ═══════════════════════════════════════════════════════════════════════════
# 5. H4: Training convergence — parse logs
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("H4: Training convergence from saved logs")

LOG_PATHS = {
    1: "logs/mamba_seed_42/train_log.jsonl",
    2: "logs/mamba_dual_lead2_seed_42/train_log.jsonl",
    3: "logs/mamba_dual_lead3_seed_42/train_log.jsonl",
}

for lead, lp in LOG_PATHS.items():
    if not os.path.exists(lp):
        # Try alternate paths
        alt = f"logs/mamba_dual_lead{lead}_seed_42/train_log.jsonl"
        if os.path.exists(alt):
            lp = alt
        else:
            print(f"  lead={lead}: log not found at {lp}")
            continue

    epochs, hss_vals, loss_vals = [], [], []
    with open(lp) as f:
        for line in f:
            try:
                rec = json.loads(line.strip())
                if "epoch" in rec and "val" in rec:
                    e   = rec["epoch"]
                    hss = rec["val"].get("hss", float("nan"))
                    loss = rec["val"].get("loss_total", float("nan"))
                    epochs.append(e)
                    hss_vals.append(hss)
                    loss_vals.append(loss)
            except Exception:
                continue

    if not epochs:
        print(f"  lead={lead}: no valid log entries in {lp}")
        continue

    best_ep   = int(np.argmax(hss_vals)) + 1
    best_hss  = max(hss_vals)
    final_hss = hss_vals[-1]
    # Rate of degradation after best epoch
    post_best = hss_vals[best_ep - 1:]
    degradation = post_best[0] - post_best[-1] if len(post_best) > 1 else 0.0

    print(f"\n  lead={lead}  ({len(epochs)} epochs):")
    print(f"    Best HSS={best_hss:.4f} at ep={best_ep}")
    print(f"    Final HSS={final_hss:.4f}")
    print(f"    Post-peak degradation: {degradation:.4f}")
    print(f"    HSS by epoch: ep1={hss_vals[0]:.4f}  ep2={hss_vals[1]:.4f}  "
          f"ep3={hss_vals[min(2,len(hss_vals)-1)]:.4f}  ep5={hss_vals[min(4,len(hss_vals)-1)]:.4f}"
          f"  ep10={hss_vals[min(9,len(hss_vals)-1)]:.4f}")


# ═══════════════════════════════════════════════════════════════════════════
# 6. Cross-lead output similarity: are lead=1/2/3 model outputs the same map?
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("H3 extended: Cross-lead spatial correlation of P(SEV) maps")

# Use the SAME test months that appear in all three leads
# Build test predictions from all three loaded checkpoints for overlapping t values

lead_psev_maps = {}  # lead → (N_test, N_pix) P(SEV)

for lead in [1, 2, 3]:
    ckpt_path = CKPT[lead]
    if not os.path.exists(ckpt_path):
        continue

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = CRISPConfig()
    cfg.lead = lead
    cfg.patch_spatial = False
    cfg.dual_stream   = True
    cfg.spatial_mamba = False

    model = DroughtMamba(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    ds = DroughtDataset(NPZ, cfg, "test")
    loader = DataLoader(ds, batch_size=4, shuffle=False, num_workers=0)

    t_vals_out = ds.valid_t.tolist()  # which t values included
    probs_list = []

    with torch.no_grad():
        for batch in loader:
            x, _ = batch
            x = x.to(device)
            out = model(x)
            probs = F.softmax(out["logits"], dim=1)[:, 0]  # P(SEV) (B, H, W)
            # Extract land pixels only
            p_land = probs[:, mask].cpu().numpy()  # (B, N_pix)
            probs_list.append(p_land)

    all_probs = np.concatenate(probs_list, axis=0)  # (N_test, N_pix)
    lead_psev_maps[lead] = (t_vals_out, all_probs)
    del model

# Find overlapping t values (same input time t, different target months)
if 1 in lead_psev_maps and 2 in lead_psev_maps:
    t1_set = {t: i for i, t in enumerate(lead_psev_maps[1][0])}
    t2_set = {t: i for i, t in enumerate(lead_psev_maps[2][0])}
    common_t = sorted(set(t1_set.keys()) & set(t2_set.keys()))

    if common_t:
        idx1 = [t1_set[t] for t in common_t]
        idx2 = [t2_set[t] for t in common_t]
        maps1 = lead_psev_maps[1][1][idx1]  # (N_common, N_pix)
        maps2 = lead_psev_maps[2][1][idx2]

        # Average spatial correlation per sample
        r_vals = []
        for i in range(len(common_t)):
            m1, m2 = maps1[i], maps2[i]
            # Pearson r across pixels
            if m1.std() > 0 and m2.std() > 0:
                r = np.corrcoef(m1, m2)[0, 1]
                r_vals.append(r)
        mean_r = np.mean(r_vals) if r_vals else float("nan")
        print(f"\n  Spatial correlation P(SEV) at lead=1 vs lead=2 (same t): r = {mean_r:.4f}")
        print(f"  (N_common_t = {len(common_t)})  r~1.0 → model outputs are nearly identical maps")

if 1 in lead_psev_maps and 3 in lead_psev_maps:
    t1_set = {t: i for i, t in enumerate(lead_psev_maps[1][0])}
    t3_set = {t: i for i, t in enumerate(lead_psev_maps[3][0])}
    common_t = sorted(set(t1_set.keys()) & set(t3_set.keys()))

    if common_t:
        idx1 = [t1_set[t] for t in common_t]
        idx3 = [t3_set[t] for t in common_t]
        maps1 = lead_psev_maps[1][1][idx1]
        maps3 = lead_psev_maps[3][1][idx3]

        r_vals = []
        for i in range(len(common_t)):
            m1, m3 = maps1[i], maps3[i]
            if m1.std() > 0 and m3.std() > 0:
                r = np.corrcoef(m1, m3)[0, 1]
                r_vals.append(r)
        mean_r = np.mean(r_vals) if r_vals else float("nan")
        print(f"  Spatial correlation P(SEV) at lead=1 vs lead=3 (same t): r = {mean_r:.4f}")


# ═══════════════════════════════════════════════════════════════════════════
# 7. Gradient attribution: how much signal flows through persist_branch
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("H_arch: Gradient flow through persist_branch vs temporal_mamba")

for lead in [1, 2, 3]:
    ckpt_path = CKPT[lead]
    if not os.path.exists(ckpt_path):
        continue

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = CRISPConfig()
    cfg.lead = lead
    cfg.patch_spatial = False
    cfg.dual_stream   = True
    cfg.spatial_mamba = False

    model = DroughtMamba(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.train()  # enable grad

    ds = DroughtDataset(NPZ, cfg, "test")
    x, y_b = ds[0]
    x = x.unsqueeze(0).to(device)

    model.zero_grad()
    out = model(x)
    out["logits"].sum().backward()

    # Gradient magnitude at persist_proj input (ch 13-16 last timestep)
    persist_input = x[:, 13:17, -1, :, :]
    persist_grad  = persist_input.grad
    if persist_grad is not None:
        g_persist = persist_grad.abs().mean().item()
    else:
        g_persist = float("nan")

    # Gradient magnitude at temporal_mamba's first param (selective scan)
    g_temporal = model.temporal_mamba.mamba.in_proj.weight.grad
    g_temporal_mag = g_temporal.abs().mean().item() if g_temporal is not None else float("nan")

    # Gradient magnitude at feat_proj (processes all T=6 timesteps)
    g_feat = model.feat_proj.pw.weight.grad
    g_feat_mag = g_feat.abs().mean().item() if g_feat is not None else float("nan")

    # Gradient at persist_proj weight
    g_pp = model.persist_proj[0].weight.grad
    g_pp_mag = g_pp.abs().mean().item() if g_pp is not None else float("nan")

    print(f"\n  lead={lead}:")
    print(f"    |∇| feat_proj.pw    = {g_feat_mag:.6f}  (processes all T=6 timesteps)")
    print(f"    |∇| temporal_mamba  = {g_temporal_mag:.6f}  (SSM weights)")
    print(f"    |∇| persist_proj[0] = {g_pp_mag:.6f}  (persist branch weights)")
    if g_feat_mag > 0 and g_pp_mag > 0:
        ratio = g_pp_mag / g_feat_mag
        print(f"    persist/feat ratio  = {ratio:.3f}  (>1 → persist dominates gradient)")

    model.zero_grad()
    del model


# ═══════════════════════════════════════════════════════════════════════════
# 8. Check if val loader unpacking bug exists in train_multiseed
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("H_bug: Checking val_loader unpacking in run_one_seed ...")
# This is a code review finding — flag if cascade is used with standard loader
print("  train_multiseed.py line 96: 'for x, y in data[val_loader]' — standard 2-tuple OK")
print("  DroughtDataset returns (x, y) always when cascade_file=None ✓")
print("  HOWEVER: temperature fit (fit_temperature) also uses same loop — check that file")

try:
    from data.calibration import fit_temperature
    import inspect
    src = inspect.getsource(fit_temperature)
    if "for x, y" in src:
        print("  ⚠  fit_temperature unpacks as (x, y) — OK for standard dataset")
    if "for batch in" in src:
        print("  fit_temperature uses generic batch iteration — need to check")
    print(src[:500])
except Exception as e:
    print(f"  Could not read calibration source: {e}")


# ═══════════════════════════════════════════════════════════════════════════
# 9. Summary
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("DIAGNOSTIC SUMMARY")
print("=" * 70)

print(f"\nAutocorrelation (SEV indicator, per-pixel avg, training pairs):")
for lag, r in autocorr.items():
    print(f"  lag={lag}: r={r:.4f}   SMP_r={smp_autocorr.get(lag, float('nan')):.4f}")

print(f"\nModel performance by lead (test set):")
for lead, res in sorted(results_by_lead.items()):
    print(f"  lead={lead}: AUC={res['auc']:.4f}  "
          f"r_persist={res['r_persistence']:.4f}  r_target={res['r_target']:.4f}")

# Save results
out = {
    "autocorr_sev":    autocorr,
    "autocorr_smp":    smp_autocorr,
    "model_stats":     {str(k): v for k, v in results_by_lead.items()},
}
with open(OUT_DIR / "diagnose_lead23.json", "w") as f:
    json.dump(out, f, indent=2)
print(f"\nResults → {OUT_DIR}/diagnose_lead23.json")

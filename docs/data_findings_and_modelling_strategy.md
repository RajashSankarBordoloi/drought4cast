# Data Findings and Modelling Strategy

> Derived from raw-data analysis (`scripts/analyse_raw_data.py`, 2026-06-03).
> All numbers are from the raw NetCDF + mat mask, not the preprocessed file.
> Reference this before designing any new model experiment.

---

## 1. Raw Data Characteristics

### Variables and coverage

| Variable | Type | Range | Notes |
|----------|------|-------|-------|
| soilmoisture | GLEAM SM (m³/m³) | −0.65 to +0.51 | Negative values = coastal artefacts (Rann of Kutch); 15 pixels removed |
| rainfall | Monthly total (mm) | 0 to 6881 | Extreme right skew (skew=4.1); log1p + cap at 1414mm (p99.9) reduces to −0.12 |
| MaxTemp/MinTemp | °C | −5.8 to 44.1 | MaxTemp < MinTemp in 0.13% of values; clamped in preprocessing |
| PET | mm/day | 0.1 to 9.8 | 0.69% NaN (34 pixels); spatially interpolated (FIX A) |
| VPD | kPa | −0.11 to 5.96 | 1.25% NaN (64 pixels); 19 values < 0 (numerical noise, clamped to 0); spatially interpolated |
| NDVI | dimensionless | −1.31 to 0.89 | 1.84% NaN (182 px, 44 always-NaN); spatially interpolated; floor raised to 0.0 (FIX B) |
| WS10m / WS2m | m/s | 0 to 9.5 | Positively skewed |
| WD10m / WD2m | degrees | −180 to +180 | Circular — sin/cos encoded, never z-scored |
| El-Nino/IOD/PDO/MJO | scalar (global) | varies | Spatially uniform — single value broadcast to all pixels |
| NAO | scalar | −3.18 to 2.63 | r(SM) = −0.112, excluded from preprocessing (physical pathway indirect) |
| MJO100 | scalar | −1.81 to 1.86 | r(MJO120) = 0.974 — redundant, excluded |

### Temporal coverage

- Raw NetCDF: Jan 1981 – Dec 2022 (504 months)
- Preprocessing uses: **Jun 1981 – May 2022 (492 months)**
- Train: Jun 1981 – May 2010 (348 months)
- Val: Jun 2010 – May 2016 (72 months)
- Test: Jun 2016 – May 2022 (72 months)

---

## 2. Preprocessing Decisions and Audit

### What was fixed (2026-06-03)

| Fix | Change | Rationale |
|-----|--------|-----------|
| FIX A — NaN imputation | z=0 → IDW from k=7 nearest land neighbours | z=0 is silent fake data; 44 NDVI pixels structurally always-NaN |
| FIX B — NDVI floor | −0.1 → **0.0** | NDVI < 0 on land is water/cloud artefact; 0 is the correct lower bound |

### What is justified

| Decision | Verdict |
|----------|---------|
| log1p + cap rainfall at 1414mm | Correct — skewness 4.1 → −0.1; cap removes 0.1% of extreme monsoon values |
| SMP = percentile-within-month vs training data | Correct — removes seasonal cycle, exposes drought anomaly. Raw SM lag-6 = −0.53 (seasonal); SMP lag-6 = +0.18 (anomaly) |
| MaxTemp ≥ MinTemp clamp | Correct — physical constraint violated in 0.13% of values |
| VPD ≥ 0 clamp | Correct — VPD < 0 is numerical noise (19 values) |
| SM artifact pixel removal (neg_frac > 10%) | Correct — 15 coastal pixels, Rann of Kutch retrieval failure |
| Sin/cos wind direction encoding | Correct — circular variable must not be z-scored |
| Per-variable std floors | Defensible — prevents z-score blow-up in near-constant arid pixels |
| NAO excluded | Defensible — r(SM)=−0.112; indirect and non-stationary North Atlantic → India pathway |
| MJO100 excluded | Justified — r(MJO120)=0.974; fully redundant |

---

## 3. Fundamental Data Limitations (Cannot Be Overcome by Modelling)

### L1 — Temporal sample scarcity: N_eff ≈ 68

De-seasonalized SMP lag-1 autocorrelation = **0.672**.

```
N_eff = 348 × (1 − 0.672) / (1 + 0.672) ≈ 68 independent training months
```

Minimum detectable effect at 5% significance with N=68: r > 0.24.  
**Any HSS improvement < ~0.008 is statistically indistinguishable from sampling noise.**  
5-seed variance (±0.003 at L1) is not model noise — it is irreducible sampling variance from N_eff=68.

### L2 — Spatial collapse: ~3 independent drought patterns over India

Decorrelation length = **650 km**.  
India land area (3.78M km²) / decorrelation area (π × 650² km²) ≈ **3 spatially independent regions**.

4949 pixels at any timestep carry approximately 3 independent bits of information:
- Is NW India dry?
- Is central/peninsular India dry?
- Is NE India dry?

Effective training dataset: ~68 months × 3 spatial regions = **~200 truly independent observations**.

### L3 — Train-test covariate shift

| Metric | Train (1981–2010) | Test (2016–2022) |
|--------|------------------|-----------------|
| Mean SMP | 0.518 | **0.694** (+0.176) |
| SEV frequency | 6.9% | **3.4%** (−half) |
| IOD (z-scored) | 0.000 | **+0.715** |
| El-Nino (z-scored) | 0.000 | **−0.255** |
| PDO (z-scored) | 0.000 | **−0.569** |

The test period was anomalously wet (positive IOD = warmer Indian Ocean = more Indian rainfall).  
SEV events in the test set are rare and spatially small — the model is evaluated on a regime
it was not trained on. **No architecture change fixes this.**

### L4 — Onset is unpredictable from this data

- P(SEV | not-SEV) = **3.7%** (onset)
- P(SEV | SEV) = **50.1%** (persistence)
- Asymmetry: **13.6×** — the training signal is overwhelmingly persistence

Only **39 India-level drought onset events** (>5% pixels in SEV) exist in training.
No predictor has |r| > 0.35 with SMP at lead-3.  
The model cannot learn onset from a handful of examples with N_eff=68.

### L5 — Predictability horizon is ~2 months for anomalies

| Lag | Raw SM autocorr | De-seasonalised SMP autocorr |
|-----|----------------|------------------------------|
| 1 | 0.782 | 0.672 |
| 3 | **0.008** (seasonal) | **0.334** |
| 6 | **−0.529** (seasonal) | 0.175 |
| 12 | 0.791 (seasonal) | 0.076 |

Raw SM at lag-3 is near zero — the seasonal cycle completely masks anomaly information.
The SMP computation correctly removes this. De-seasonalised SMP at lag-3 = 0.334 — weak but real.  
**Beyond 3 months, the atmosphere has forgotten the current drought state.** This is a physical limit.

### L6 — Persistence HSS ≈ model HSS at lead-1

Persistence (predict t+1 = t) achieves:
- HSS (test) = **0.444** vs mamba_dual HSS = **0.449**
- SEV F1 (test) = **0.485** vs mamba_dual cal_F1 = **0.488**

mamba_dual's genuine edge is at L2/L3 **AUC** (0.851/0.804 vs persistence 0.524/0.529)
and **CRPSS** (+0.181/+0.109) — not in argmax classification at L1.

---

## 4. Inductive Biases That Can Genuinely Help

Priority ranked: **[H]** = high, **[M]** = medium, **[L]** = low.

### IB-1 [H] — Spatial aggregation at the decorrelation scale (650 km)

**What:** Add the 650-km Gaussian-smoothed SMP anomaly as an explicit input channel.

**Why:** Drought is spatially coherent at 650 km — individual pixels don't enter drought independently.
The smoothed SMP tells the model "is the large-scale drought regime around you already established?"
This is the leading indicator for onset: neighbouring pixels are already in drought before the local pixel transitions.

**Why Fix B failed:** Fix B used 1–4 pixel pooling (28–112 km), far below the decorrelation length.
It captured local spatial noise, not the drought regime signal.

**Implementation:** Pre-compute `SMP_smooth = GaussianFilter(SMP, sigma=650km/28km = 23 cells)` as a new input channel. Add to preprocessing. One extra channel in X_spatial.

### IB-2 [H] — IOD at 12-month lag requires seq_len=12

**What:** IOD is the only TC index with genuine leading information — peak correlation at **lag+12 months**.
Current seq_len=6 means the model never sees more than 6 months of IOD history.

**Why:** A positive IOD event that develops Jan–Mar will suppress Indian rainfall in the following
Jun–Sep monsoon — a 6–12 month lead relationship. With seq_len=6, the model sees only the recent
(already-declining) phase of the IOD event, not its buildup.

**Implementation:** Ablation A5 (seq_len sweep). **Prioritise seq_len=12 specifically**, not just as a
hyperparameter search but as a targeted test of the IOD predictability window.

### IB-3 [M] — VPD × SMP interaction as explicit input

**What:** Add `VPD_z × SMP_anomaly` as an explicit input channel.

**Why:** VPD is the strongest raw predictor of drought (r=−0.566 with SM, stronger than rainfall).
It participates in a positive feedback loop: drought → hot surface → high VPD → more ET demand → deeper drought.
The model treats VPD as a standalone channel; it doesn't know the feedback structure.
An interaction term makes the feedback signal explicit without requiring the model to discover it.

**When it helps most:** Onset-adjacent months (when SMP is near the 0.10 threshold), not deep drought months where VPD is already extreme.

### IB-4 [M] — Calendar-conditioned transition dynamics as output prior

**What:** Use the empirically observed monthly transition matrix (12 × 3×3 matrices from training data)
as a regularisation signal or prior on model output.

**Why:** P(SEV→ND) is much higher in June (monsoon onset near-certain) than in February (no relief coming).
The model gets sin/cos month encoding but cannot learn season-specific transitions reliably with N_eff=68.

**Implementation option A:** Constrain the predicted transition probabilities toward the empirical matrix
using a KL-divergence term in the loss.  
**Implementation option B:** Use the empirical matrix as a post-hoc prior: P_final = α × P_model + (1−α) × P_transition.

### IB-5 [H for the paper] — NW India zone exclusion or index substitution

**What:** Report NW India (Rajasthan, western Haryana) separately and flag it as unreliable.
Consider replacing SMP-based drought with absolute SM threshold for that zone.

**Why:** AUC = 0.35 at L1 (worse than chance). SMP percentile-ranking in an arid zone produces
wild swings from small SM changes that don't correspond to agricultural drought.
The model failure in NW India is a target variable problem, not a model architecture problem.

---

## 5. Decision Support System Requirements

For the system to be a reliable decision support tool (not just a research model):

| Requirement | Current state | Gap |
|-------------|--------------|-----|
| Output calibrated P(SEV), not class labels | ✅ Temperature scaling done | Needs to be the default output interface |
| User-configurable threshold | thr=0.20 recommended | Document threshold vs recall/FAR trade-off table |
| Zone-specific reliability disclosure | Zone AUC computed | Must be shown alongside predictions, not buried in supplementary |
| Temporal consistency | Mamba provides some | 5-seed uncertainty maps needed to verify |
| Lead-time skill degradation communication | Known (AUC 0.893→0.804) | Must be visible in the output interface |
| NW India flagged as unreliable | AUC=0.35 known | Must be an explicit mask in any output map |

### Threshold guidance by use case

| Use case | Recommended threshold | Expected recall | FAR | Lift |
|----------|----------------------|-----------------|-----|------|
| Early warning (sensitive) | 0.10–0.15 | ~0.50 | higher | ~6× |
| Operational planning (balanced) | **0.20** | 0.34–0.35 | 0.04–0.06 | **6–9.5×** |
| High-confidence alert (specific) | 0.30–0.35 | ~0.20 | <0.02 | higher |

### Baseline comparison for communicating model value

The meaningful comparator is **persistence**, not climatology:
- At L1: model AUC = 0.893 vs persistence AUC = 0.543 (+0.35)
- At L3: model AUC = 0.804 vs persistence AUC = 0.529 (+0.275)

Calibrated probability output (CRPSS) is the primary value proposition at L2/L3,
not argmax HSS (where persistence ≈ model at L1).

---

## 6. What This Means for Next Modelling Steps

**Do not pursue:**
- Further temporal architecture experiments (STX, STS, etc.) — the ceiling is N_eff=68, not architecture
- More input channels beyond what is already used — El-Nino r=+0.004 with SM; most TC signals are noise
- Higher-capacity models (more parameters, deeper Mamba) — 44K params is not the bottleneck

**Do pursue, in priority order:**
1. **Ablation A1–A5 runs** (infrastructure ready) — validate existing architecture choices before anything else
2. **seq_len=12 experiment** (IB-2) — only test grounded in a specific physical mechanism (IOD 12-month lead)
3. **650-km smoothed SMP input** (IB-1) — most likely to help onset-adjacent prediction; one preprocessing line
4. **Ensemble uncertainty maps** (5-seed std) — needed for the paper's decision-support framing
5. **Temporal stratification** — HSS by calendar month and ENSO phase (needed for paper)
6. **NW India zone handling** (IB-5) — needed for the paper's limitations section

**For the paper's central claim:**
The model's value is not "better HSS than persistence at L1" — that's within noise.
The value is:
- Superior discrimination (AUC) at L2/L3 vs all baselines
- Calibrated probability output that persistence cannot provide (CRPSS +0.18/+0.11)
- Spatially coherent elevated-risk maps with 6–9.5× lift at thr=0.20

**Checkpoint-selection caveat (2026-06-08):** the deployed v1.0 model selects checkpoints by
argmax(`val_HSS`), which anti-correlates with test CRPSS at L2/L3 (corr −0.61/−0.66). SWA
weight-averaging (5-seed, `scripts/eval_swa_vs_bar.py`) was tested as an alternative selector. It
improves calibration at every lead (CRPSS L1 +0.009, L2 +0.061, L3 +0.045; L1 AUC +0.039; AUC
variance collapses) **but degrades discrimination** (HSS −0.005/−0.025/−0.028, f1_sev and L2/L3 AUC
down). This is a clean **calibration-vs-discrimination tradeoff** and reinforces the central claim:
the discrimination ceiling is structural (no selector lifts HSS/AUC past the bar), so the model's
genuine edge is its *calibrated probability output*, which SWA can push further if the paper leads on
CRPSS/elevated-risk rather than HSS. SWA is not merged (v1.0 stays deployed); it is retained on
branch `exp/swa-selection` as a paper ablation.

---

*Scripts: `scripts/analyse_raw_data.py`, `scripts/analyse_data.py`*  
*Outputs: `experiments/raw_analysis/`, `experiments/data_analysis.{json,png}`*  
*Preprocessing: `data/preprocess.py` (FIX A + FIX B applied 2026-06-03)*

# drought4cast — Improvement Backlog

> Living document of every untested improvement idea surviving the 2026-06-10 final review.
> Each entry: rationale → exact implementation hooks → cost → honest prior → pre-registered
> verdict criterion. Read this BEFORE designing any new experiment; update Status after each test.
> Full evidence trail: `docs/experiment_log.md` §Final review + §Post-processing.

## Ground rules for testing anything below

1. **The bar is ENS-cal, not BAR5.** As of 2026-06-10 the deployed forecast is the calibrated
   5-seed prob-mean ensemble. Any new training run must be 5-seeded, calibrated per seed
   (T on val NLL), prob-averaged, and compared against:
   | | L1 | L2 | L3 |
   |---|---|---|---|
   | CRPSS | 0.382 | 0.203 | 0.139 |
   | HSS | 0.455 | 0.279 | 0.181 |
   | AUC (full-test P(SEV)) | 0.934 | 0.841 | 0.798 |
   | f1_sev | 0.491 | 0.293 | 0.188 |
2. **Noise floor:** independently-trained comparisons need |Δ| > ~0.04 (L2 CRPSS seed-std ±0.044);
   paired/post-hoc transforms of the same models are exempt (deterministic deltas).
3. **The Pareto trap:** SWA, vector-T, spatial smoothing, and the transition-prior blend all
   bought CRPSS only by paying HSS/AUC. A "win" must improve CRPSS **without regressing any
   other primary metric at any lead** (strict merge criterion). If a result trades, it joins the
   frontier ablation, not the model.
4. Calibrate-then-average (raw-prob ensembling collapses CRPSS at L2/L3). Production checkpoints
   predate `cascade_head` → `strict=False` + assert only cascade_head keys missing.
5. One experiment per branch (`exp/<name>`), `--exp_tag` always, single-seed pilot before 5-seed.
6. **Combinations don't escape the frontier (3 negatives: ib13, STS-full, train+val×trend).** The
   one *motivated* combo — train+val (1.3, lead-consistent CRPSS / HSS pays) × trend channel
   (2.1b, HSS up / CRPSS sub-noise), chosen for complementary failure modes (branch
   `exp/trainval-trend-combo`, jobs 50568-70, eval 50571, 2026-06-13) — confirmed the rule: the
   complementarity is real but lead-dependent (L1 clean ΔHSS +0.011/ΔCRPSS +0.017; L2 CRPSS
   stacks to +0.102 with HSS only −0.011) and FAILS at L3 (ΔHSS −0.058, **ΔAUC −0.024**). The L3
   AUC loss is the tell: AUC is calibration-invariant, so it's genuine discrimination decay, and
   it ≈ stacks each lever's own small L3 AUC ding (trend −0.017 + train+val −0.009). Regressions
   compound exactly like the CRPSS gains. A lever cannot repair a failure mode the partner lever
   shares. Don't re-run combinations expecting a frontier break.

---

## Tier 1 — current framing, retraining required

### 1.1 val-CRPSS checkpoint selection  [CLOSED 2026-06-12: both arms FAIL gate — Pareto trade, joins frontier]
- **What/why:** training early-stops and checkpoints on argmax(val_HSS), which ANTI-correlates
  with test CRPSS at L2/L3 (corr −0.61/−0.66). The loss trains toward CRPS; selection picks
  against it. Only SWA was tried (→ tradeoff, see experiment_log §SWA).
- **How:** add `--ckpt_metric crpss` to `Trainer._checkpoint_score` (training/trainer.py:73);
  ideally select on CALIBRATED val CRPSS (fit T on the epoch's val logits before scoring — adds
  ~5 s/epoch). 15 jobs (3 leads × 5 seeds) + `eval_ensemble_5seed.py`-style comparison.
- **Cost:** ~1 cluster-day. **Verdict:** strict criterion vs ENS-cal (rule 3).
- **Result (branch `exp/ckpt-crpss-selection`, seed-42 pilots vs abl_bar, jobs 50425-27 raw arm /
  50535-37 cal arm, eval `scripts/eval_ckpt_metric_pilots.py`):** ΔCRPSS **+0.054/+0.105/+0.068**
  — the largest CRPSS deltas of any selection lever — but HSS down at every lead
  (−0.011/−0.044/−0.046) plus L3 AUC −0.011 → exactly the SWA/vector-T Pareto trade; strict gate
  FAILS both arms; not 5-seeded. Raw vs calibrated selection is nearly identical (same seed →
  same trajectory; both picked epoch 24 at L1/L3, epochs 7 vs 5 at L2) — the selection metric's
  calibration doesn't matter, the *metric family* does. CRPSS-selection = strongest known
  CRPSS-side point on the Pareto frontier (frontier figure material). Bug found en route: fp16
  CE overflow silently pinned the in-training T-fit to 1.0 (fixed in `245b4c0`); eval-time
  calibration was never affected (fp32 logits).

### 1.2 ordinal_lambda sweep  [CLOSED 2026-06-12: both pilots FAIL gate — λ=1.5 stands]
- **What/why:** loss = focal + λ·RPS with λ=1.5 never swept (A4 tested only 0 vs 1.5, and the
  A4 effect is the largest in the project: removing the term collapses CRPSS by 0.17–0.45).
- **Result (branch `exp/ordinal-lambda-sweep`, jobs 50413–50418, seed-42 pilots vs abl_bar,
  eval `scripts/eval_ordlam_pilots.py`):** λ=0.75 → ΔCRPSS L1 +0.011 / L2 −0.023 / L3 −0.049
  (small HSS gains, wrong metric). λ=3.0 → ΔCRPSS L1 +0.037 / L2 +0.055 BUT L3 collapses
  (CRPSS −0.048, AUC −0.059, HSS −0.031). Same lead-inconsistent pattern as ASPP/dw_temporal;
  λ–CRPSS direction even flips sign by lead, so no per-lead λ either (would be fitting noise
  at single seed). **λ=1.5 confirmed near-optimal; do not retry. 1.4 (per-lead loss configs)
  loses its vehicle and its prior drops further.**

### 1.3 train+val retraining  [CLOSED 2026-06-13: both T arms FAIL gate — same Pareto trade; more data moves ALONG the frontier, not past it]
- **What/why:** +72 months (+20%), temporally adjacent to test; the project's own ceiling story
  is data scarcity. BUT: T-calibration and selection currently need val.
- **How:** refit on train+val with hyperparams frozen; fixed epoch budget = each seed's original
  early-stop epoch (no selection needed); fit T on the last 12 months of train+val (or carry the
  original per-seed T — test both). Document as a protocol variant, not the primary model.
- **Result (branch `exp/trainval-retrain`, seed-42 pilots jobs 50552/53/54 — budgets = abl_bar
  best epochs L1=6/L2=2/L3=9 — eval job 50559, `scripts/eval_trainval_pilots.py`):** ΔCRPSS vs
  abl_bar is positive at EVERY lead in both arms (carryT **+0.049/+0.065/+0.050**, last12
  +0.050/+0.051/+0.040) — the only lever so far with lead-CONSISTENT CRPSS gains — but HSS down
  at every lead (−0.014/−0.025/−0.066) and L3 AUC −0.009 → strict gate FAILS both arms; not
  5-seeded. Confound to note: the trainval model has no val-HSS selection (fixed budget), so
  part of the HSS drop is the selection change, not the data — but that protocol is inseparable
  from train+val refitting, so the verdict stands. carryT ≥ last12 nearly everywhere → if ever
  used as a writeup protocol variant, carry the original per-seed T. Closure interpretation:
  +20% adjacent data lands on the SAME CRPSS-vs-HSS Pareto frontier as SWA/vector-T/CRPSS-
  selection (more data ≠ a frontier shift) — strengthens the data-ceiling story for the paper.
  Feature commit `796136f` (`--train_plus_val`/`--fixed_epochs`) cherry-picked to master;
  pilot scorer stays on the branch as the experiment record.

### 1.4 per-lead loss configs  [prior: within floor — lowest priority in tier]
- Same γ/weights at all leads despite different S/N. `--focal_*` flags exist. Only worth it
  bundled with 1.2's pilot grid.

## Tier 2 — preprocessing/dataset changes (v2; target or features redefined)

### 2.1 trend/non-stationarity handling  [variant (b) CLOSED 2026-06-13: FAIL gate — broadly positive but ALL within noise floor; (a) deprioritized]
- **What/why:** z-stats are 1981–2010; 2016–22 test is warming-shifted (VPD z=33 → clipped ±6).
  IceNet's answer: linear-trend forecast as input channel.
- **How (two variants):** (a) per-pixel-month linear detrend in preprocess.py Step 5/6 before
  z-scoring; (b) extra channel = per-pixel linear-trend extrapolation of SMP to target month.
  (b) is cheaper (no NPZ rebuild — precompute like `precompute_smp_smooth.py`, add via a
  `--*_file` channel hook in dataset.py).
- **Result (b) (branch `exp/trend-channel`, seed-42 pilots jobs 50562/63/64, eval job 50567,
  `scripts/eval_trend_pilots.py`):** the most broadly-positive pilot of any lever — **11 of 12
  metric-lead cells improve** (HSS +0.013/+0.026/+0.007, CRPSS +0.003/+0.013/+0.002, f1_sev
  +0.004/+0.013/+0.017, AUC +0.005/+0.017) — but no ΔCRPSS approaches the +0.04 gate and L3 AUC
  regresses −0.017 → FAIL; every delta is inside the ±0.04 single-seed noise floor, so the
  uniform sign pattern is suggestive but unresolvable on this test set (measurement-floor story
  again). Not 5-seeded per pre-registered gate. Channel itself verified meaningful: causal
  per-pixel per-calendar-month OLS extrapolation tracks the test-period wet drift (pred test
  mean 0.654 vs train 0.537; raw test SMP 0.694; `scripts/precompute_smp_trend.py`). Variant
  (a) (full detrend, NPZ rebuild + 15-job retrain) is NOT closed by this but its prior drops:
  the cheap form of the same fix produced sub-noise gains — don't spend a rebuild on it.
  Paper note: cite IceNet trend-channel as tried (closest analogue), gains within measurement
  floor. Feature (`--smp_trend_file` + precompute) cherry-picked to master.

### 2.2 SMP label denoising (±1-month percentile pooling)  [CLOSED 2026-06-13 — robustness check: CEILING HOLDS (confirms thesis); pooled-target = documented v2 lever, NO 5-seed; branch `exp/label-pooling`]
- **What/why:** percentiles ranked against ~29 train samples/month → resolution 0.034; SEV
  (<0.10) = bottom ~3 samples — label noise on the class that matters. Pooling months m−1..m+1
  triples the reference sample. (NB: realized train SEV 6.9% = exactly 2/29 — the quantization.)
- **How:** preprocess.py Step 4: `train_m_idx` from `months_all ∈ {m-1,m,m+1}` (mod 12). Rebuild
  NPZ under a NEW name; retrain bar + ENS-cal on the new labels. NOTE: changes the target —
  results not comparable to v1 numbers; this is a v2/revision decision.
- **Cost:** NPZ rebuild + full 15-job retrain. **Verdict:** internal consistency + reviewer
  defensibility, not delta-vs-bar.
- **STATUS (2026-06-13, branch `exp/label-pooling`):** reframed as a ROBUSTNESS CHECK of the
  data-ceiling thesis (does skill survive a defensibly-denoised label?). Pooling env-gated in
  preprocess.py (`LABEL_POOL_MONTHS`, default 0 = v1 target exactly; leakage-safe, train-only
  reference). Pooled NPZ `preprocessed_data_seq_len_6_pool1.npz` built — ±1mo pooling HALVES test
  SEV 3.4%→1.8% (denoise + prevalence shift, 7.7% test labels changed). Seed-42 pilots
  `pool1_lead{L}` (jobs 50580-82) + eval job 50676 (`scripts/eval_pool_pilots.py` — MUST run on a
  GPU node; mamba_ssm selective_scan is CUDA-only).
- **VERDICT (2026-06-13): CEILING HOLDS — confirms the data-ceiling thesis.** Cross-world climo-free
  orig→pooled: HSS L1 0.440→0.495 / L2 0.266→0.301 / **L3 0.184→0.178 (−0.006)**; AUC L1 0.929→0.962
  / L2 0.819→0.894 / **L3 0.803→0.815 (+0.012)**. The L1>L2>L3 degradation shape is preserved in both
  worlds; at L3 (the binding, weakest-signal lead) pooling buys essentially nothing → the long-lead
  floor is signal/data-limited, NOT label-noise-limited. The short-lead lift (L2 AUC +0.075, L1 HSS
  +0.055) shows label quantization is a MODEST *secondary* cap where signal exists, but it is partly
  mechanical (pooling halves the SEV rate → a rarer/cleaner positive class is inherently easier to
  discriminate; it is a redefined target, not apples-to-apples). CRPSS both refs (own-world train/
  test climo): orig L1 +0.359/+0.254, L2 +0.145/+0.007, L3 +0.162/+0.025; pool L1 +0.421/+0.308, L2
  +0.298/+0.164, L3 +0.203/+0.050.
- **DECISION: NO pooled 5-seed.** The diagnostic question is answered; pooling redefines the target
  so the result cannot merge to v1 (a 5-seed would burn ~15 jobs scoring a v2 target). Pooled-target
  stays a *documented v2 revision lever* (short-lead denoising helps; long-lead ceiling unchanged).
  Nothing merged from the branch except the toggle below; branch is the record.
- **Spun out (DONE, CHERRY-PICKED to master `7546238`): CRPSS climatology-reference toggle.** Verified
  hardcoded `CLIMO_PROBS` correct (=train rates, no published number affected). Train-vs-test reference
  flatters CRPSS — deployed ENS-cal under test-climo: L1 0.382→0.281, L2 0.203→0.074, L3 0.139→−0.002
  (methods sensitivity, not a bug). `metrics.crpss(...,climo=)` (backward-compatible default) +
  `empirical_class_probs()` + `scripts/ensemble_crpss_climo.py` (offline headline) — gives the paper's
  CRPS/CRPSS sensitivity row regardless of 2.2.

### 2.3 multi-timescale accumulation channels (SPI/SPEI-style 3/6/12-mo)  [prior: low-moderate]
- **What/why:** only untried route to >6-month memory (seq_len 9/12 within noise; raw lags are a
  weak encoding at N_eff≈68). IOD/ENSO precursor info lives at 6–12 months.
- **How:** precompute standardized 3/6/12-month accumulations of rainfall and P−PET (z-scored on
  train) → 3–6 channels via the `--*_file` dataset hook. 6 pilot jobs.
- **Cost:** 1 precompute + 6 pilots. **Verdict:** pilot gate then strict criterion.

## Tier 3 — problem-redefining (future work / next project)

### 3.1 hybrid DL + dynamical-forecast inputs  [prior: HIGHEST upside of anything in this file]
- **What/why:** Lesinger & Tian (Nat Comms 2025): beyond the persistence window, skill comes from
  dynamic-model forecast fields as input channels. Directly targets the L2/L3 onset failure
  (precursors outside the input window). The only idea here that adds INFORMATION about the
  future monsoon rather than reorganizing existing information.
- **How:** ECMWF SEAS5 / C3S seasonal hindcasts (monthly precip + T2m, init-month matched to
  forecast init, lead-matched to target month; hindcasts cover 1981→present; CDS API). Regrid to
  0.25° India, z-score on train, append as 2–4 channels. Changes the paper claim from
  "observations-only" to "hybrid" — frame as the v2 paper.
- **Cost:** data engineering days + full retrain. **Verdict:** strict criterion; expect the gain
  specifically at L2/L3 onset diagnostics (`eval_onset.py` pairs).

### 3.2 weekly/sub-monthly targets  [prior: unknown; 4× N_eff; full rebuild]
- Monthly aggregation destroys the flash-drought band and caps N_eff≈68. GLEAM is daily —
  weekly SMP percentiles are computable. Complete dataset + model redefinition; pairs naturally
  with 3.1. Next-project scope.

### 3.3 NW India target substitution (IB-5)  [prior: fixes a known target-definition failure]
- NW zone AUC 0.40 at L1 because SMP percentiles break in arid climates. Replace with absolute-SM
  threshold or soil-moisture-deficit index for that zone, or mask NW from training loss
  (`ignore_index` regional mask). Needed for the limitations section regardless.

### 3.4 ~~simulation pretraining~~  [CLOSED as low-value — cite, don't build]
- IceNet: +0.26% from 2,220 CMIP6 years; CGF needed ~52k years; CMIP6 monsoon biases over India
  are notorious. Revisit only if 3.1/3.2 exhaust.

## Closed by evidence — do NOT retry (see experiment_log for the receipts)

- Tversky/FSS spatial loss term (smoothing oracle showed pure tradeoff, 2026-06-10)
- Multi-lead consistency losses (V5 below bar at every lead)
- Soft-SMP / continuous targets (delta probe ≈ bar)
- Temporal Fourier/DFT stem (linear sub-case of dw_temporal, which failed; T=6 → 4 frequencies)
- Spatial smoothing or transition-prior blending as deployment post-processing (Pareto frontier)
- Everything in the results notes "Previously Tried and FAILED"

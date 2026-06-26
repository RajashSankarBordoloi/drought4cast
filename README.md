# DroughtMamba

Spatiotemporal deep learning for monthly agricultural drought severity forecasting over India.

Forecasts 3-class drought severity (ND / MOD / SEV) at 0.25° resolution using gridded
land-surface and atmospheric predictors (1981–2022), with calibrated probabilistic output.

## Model architecture

DroughtMamba ingests a 6-month window of 31 gridded channels, encodes each frame with a
depthwise-separable + squeeze-excitation stem, models temporal evolution with a dual-stream
selective state-space (Mamba) block, and decodes per-lead 3-class probability maps fused with
a persistence branch.

![DroughtMamba architecture](assets/results/architecture.png)

## Key results (deployed model: 5-seed calibrated ensemble, test set 2016–2022)

The deployed forecaster is the **calibrated 5-seed probability-mean ensemble** (calibrate
each seed by temperature scaling, then average). It beats the single-model 5-seed mean on
every metric at every lead.

| Lead | HSS | RPSS | onset AUC | recall @ 0.20 | lift @ 0.20 |
|------|-----|------|-----------|---------------|-------------|
| 1 mo | 0.455 | 0.382 | 0.899 | 0.646 | 13.4× |
| 2 mo | 0.279 | 0.203 | 0.870 | 0.396 | 6.3× |
| 3 mo | 0.181 | 0.139 | 0.843 | 0.299 | 7.8× |

`HSS` = Heidke skill score (argmax, vs chance); `RPSS` = ranked-probability skill score vs
training climatology (code/JSON key: `crpss`); `onset AUC` = onset-vs-control discrimination
of P(SEV). The primary output is a **calibrated elevated-risk P(SEV) map** read at thr=0.20 —
a 6–13× lift over the base severe-drought rate. The model is largely *learned persistence +
calibration*; its edge over baselines is long-lead discrimination and probabilistic skill.

### Elevated-risk skill — recall / false-alarm trade-off (calibrated ensemble)

![Elevated-risk skill](assets/results/eval_elevated_risk_ensemble.png)

### Baselines — DroughtMamba vs persistence / climatology / XGBoost / ConvLSTM

![Baselines comparison](assets/results/baselines_comparison_table.png)

### Calibration — reliability diagrams (leads 1 / 2 / 3)

![Reliability diagrams](assets/results/reliability_diagrams.png)

### Case study — 2018–19 drought, Oct 2018–Mar 2019 (onset → decay)

![2018–19 case study](assets/results/case_study_2018_paper.png)

### Where it works and fails — per-pixel skill maps

![Per-pixel skill maps](assets/results/spatial_skill_maps.png)

## Project structure

```
drought4cast/
├── config.py                  central hyperparameter config (CRISPConfig)
├── train.py                   single-seed training entry point
├── train_multiseed.py         5-seed sweep entry point
├── models/
│   ├── drought_mamba.py       DroughtMamba — final model (encoder + temporal Mamba + decoder)
│   ├── encoder.py             DepthwiseSeparableBlock, SqueezeExcitation
│   ├── mamba_block.py         TemporalMambaBlock, SpatialMambaLayer
│   ├── decoder.py             spatial decoder head
│   └── global_state.py        global hydrological state GRU
├── data/
│   ├── dataset.py             DroughtDataset, MultiTaskDroughtDataset
│   ├── calibration.py         post-hoc temperature scaling
│   └── threshold.py           operating threshold search
├── training/
│   ├── trainer.py             training loop (warmup + cosine LR, AMP, early stopping)
│   ├── metrics.py             HSS, macro-F1, f1_sev, recall_sev, CRPSS
│   ├── losses.py              asymmetric focal + ordinal/RPS loss
│   └── utils.py               seed fixing, misc
├── eval/
│   ├── eval_elevated_risk.py  5-seed × 3-lead AUC / elevated-risk evaluation
│   ├── eval_zone_risk.py      per-agroclimatic zone AUC breakdown
│   ├── threshold_sweep.py     threshold sweep diagnostic
│   └── eval_onset.py          V5-vs-mamba_dual onset diagnostic (V5 archived)
├── viz/
│   ├── utils.py               shared map plotting helpers
│   ├── lead_comparison.py     3-lead side-by-side maps
│   ├── drought_maps.py        per-month drought class maps
│   ├── all_months.py          all-months test visualization
│   ├── onset_maps.py          P(SEV) onset detection maps
│   ├── skill_maps.py          per-pixel HSS/recall_sev (stub)
│   ├── reliability.py         reliability diagrams (stub)
│   └── zone_risk.py           zone-level AUC breakdown (stub)
├── scripts/
│   ├── generate_predictions.py  single-seed inference → .npz
│   └── verify_data.py           dataset integrity checks
├── tests/                     unit tests
├── data/                      raw/ and processed/ — gitignored
├── checkpoints/               model weights — gitignored
├── experiments/               eval outputs (JSON + PNG) — gitignored
└── logs/                      training logs — gitignored
```

## Setup

```bash
conda activate mamba
export MKL_THREADING_LAYER=GNU
```

## Preprocessing

```bash
python data/preprocess.py
```

Reads `data/raw/*.nc` and writes `data/processed/preprocessed_data_seq_len_6.npz`.

## Training

Single seed:
```bash
python train.py --backbone mamba_dual --lead 1 --seed 42
```

5-seed sweep via SLURM:
```bash
./submit.sh python train_multiseed.py --lead 1
```

Available backbones: `mamba_dual` (final model), `mamba_single`, `mamba_patch`,
`mamba_spatial`, `mamba_full`, `mamba_aspp`.

## Evaluation

The deployed forecast is the calibrated 5-seed ensemble. Build its predictions, then score:
```bash
# 1. build the calibrated 5-seed ensemble predictions (.npz per lead)
./submit.sh python scripts/generate_predictions_ensemble.py
# 2. headline elevated-risk skill (onset AUC, recall/FAR, lift)
./submit.sh python scripts/eval_elevated_risk_ensemble.py
# 3. baselines comparison table (HSS / AUC / RPSS vs persistence, climatology, XGBoost, ConvLSTM)
python scripts/baselines_comparison_table.py
```

Per-seed elevated-risk AUC (single-model reference, 5-seed × 3-lead):
```bash
./submit.sh python eval/eval_elevated_risk.py
```

## Target variable

Soil Moisture Percentile (SMP) from GLEAM v3.x, mapped to 3 classes:

| Class | Label | SMP range |
|-------|-------|-----------|
| 0     | SEV   | < 10%     |
| 1     | MOD   | 10–30%    |
| 2     | ND    | ≥ 30%     |

## Data

Raw data is not included. Place files in `data/raw/`:
- `Data_Predictors_025_1981_2022_GLEAM_SM_MJO_daily_sum_rainfall.nc`
- `IMD_Rainfall_Grid_Index.mat`

Train ≤ 2010-05 | Val 2010-2016 | Test 2016-2022

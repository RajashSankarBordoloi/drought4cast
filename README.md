# drought4cast

Spatiotemporal deep learning for monthly agricultural drought severity forecasting over India.

Forecasts 3-class drought severity (ND / MOD / SEV) at 0.25° resolution using gridded
land-surface and atmospheric predictors (1981–2022), with calibrated probabilistic output.

## Key results (mamba_dual, 5-seed, test set 2016–2022)

| Lead | HSS | CRPSS (calibrated) | AUC P(SEV) | onset_recall @ thr=0.20 |
|------|-----|--------------------|------------|-------------------------|
| 1 mo | 0.4488 ± 0.003 | 0.3697 ± 0.013 | 0.893 ± 0.026 | 0.345 ± 0.109 |
| 2 mo | 0.2721 ± 0.006 | 0.1807 ± 0.044 | 0.851 ± 0.017 | 0.342 ± 0.046 |
| 3 mo | 0.1780 ± 0.008 | 0.1093 ± 0.037 | 0.804 ± 0.079 | 0.339 ± 0.092 |

Primary output is a **calibrated elevated-risk P(SEV) map** at thr=0.20 (9.5× lift over
climatology at lead=1). HSS (argmax) is reported for baseline comparability.

### Elevated-risk ROC curves (5-seed × 3-lead)

![Elevated-risk AUC](assets/results/eval_elevated_risk.png)

### Operating threshold sweep

![Threshold recalibration](assets/results/threshold_recalibration.png)

### Case study — Oct 2018 Maharashtra drought (leads 1 / 2 / 3)

![Oct 2018 lead comparison](assets/results/v3_lead_comparison_May_2018_to_Oct_2018.png)

### Onset forecasting — P(SEV) detection maps (6 onset events)

![Onset detection maps](assets/results/onset_detection_maps.png)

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
`mamba_spatial`, `mamba_full`.

## Evaluation

Elevated-risk AUC (5-seed × 3-lead):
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

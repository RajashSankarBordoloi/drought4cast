# drought4cast

Spatiotemporal deep learning for monthly agricultural drought severity forecasting over India.

Forecasts 3-class drought severity (ND / MOD / SEV) at 0.25° resolution using gridded
land-surface and atmospheric predictors (1981–2022), with calibrated probabilistic output.

## Key results (v3_temporal, 5-seed, test set 2016–2022)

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
├── multiseed_train.py         5-seed sweep entry point
├── evaluate.py                test-set evaluation
├── eval_elevated_risk.py      5-seed × 3-lead AUC / elevated-risk evaluation
├── eval_zone_risk.py          per-agroclimatic zone AUC breakdown
├── threshold_recalibration.py threshold sweep diagnostic
├── submit.sh                  SLURM job submission wrapper
├── models/
│   ├── v2_drought_net.py      DroughtNetV2 — final model (encoder + temporal Mamba + decoder)
│   ├── encoder.py             DepthwiseSeparableBlock, SqueezeExcitation
│   ├── temporal_mamba.py      two-stream Kalman-fusion Mamba SSM
│   ├── mamba_drought_net.py   SpatialMambaLayer
│   ├── decoder.py             spatial decoder head
│   └── global_state.py        global hydrological state GRU
├── training/
│   ├── trainer.py             training loop (warmup + cosine LR, AMP, early stopping)
│   └── metrics.py             HSS, macro-F1, f1_sev, recall_sev, CRPSS
├── losses/
│   └── drought_losses.py      asymmetric focal + ordinal/RPS loss
├── utils/
│   ├── dataset.py             DroughtDataset, TCStreamDroughtDataset
│   ├── temperature_scaling.py post-hoc calibration (per-seed temperature T)
│   ├── threshold_opt.py       operating threshold search
│   └── reproducibility.py     seed fixing
├── preprocessing/
│   └── preprocess.py          raw .nc → preprocessed_data_seq_len_6.npz
├── visualization/             plotting utilities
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
python preprocessing/preprocess.py
```

Reads `data/raw/*.nc` and writes `data/processed/preprocessed_data_seq_len_6.npz`.

## Training

Single seed:
```bash
python train.py --backbone v3_temporal --lead 1 --seed 42
```

5-seed sweep via SLURM:
```bash
./submit.sh python multiseed_train.py --lead 1
```

## Evaluation

Test-set metrics:
```bash
python evaluate.py --backbone v3_temporal --lead 1
```

Elevated-risk AUC (5-seed × 3-lead):
```bash
./submit.sh python eval_elevated_risk.py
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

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

## Results (test set 2016 to 2022)

The final forecaster is a calibrated ensemble of five seeds: each seed is temperature-scaled on
the validation set, then the class probabilities are averaged.

| Lead | HSS | RPSS | Onset AUC | Recall at P(SEV) > 0.20 | Lift at 0.20 |
|------|-----|------|-----------|-------------------------|--------------|
| 1 month | 0.455 | 0.382 | 0.899 | 0.646 | 13.4x |
| 2 months | 0.279 | 0.203 | 0.870 | 0.396 | 6.3x |
| 3 months | 0.181 | 0.139 | 0.843 | 0.299 | 7.8x |

HSS is the Heidke skill score of the argmax class against chance. RPSS is the ranked probability
skill score against training climatology (stored under the key `crpss` in code and JSON). Onset
AUC measures how well P(SEV) separates pixels that enter severe drought from matched controls.
The main product is a calibrated map of elevated severe-drought risk read at P(SEV) > 0.20.
Recall is the share of all severe-drought pixels in the test set that the map flags. Lift
compares how often the map flags pixels entering severe drought with how often it flags land
pixels in control months: onset pixels are flagged 6 to 13 times as often.

Much of the skill is learned persistence plus calibration. The model's edge over the baselines
is discrimination and probabilistic skill at two and three months.

### Elevated-risk skill (recall against false alarms, calibrated ensemble)

![Elevated-risk skill](assets/results/eval_elevated_risk_ensemble.png)

### Baselines

The baselines are single training runs, so the fair comparison is against the per-seed mean
of DroughtMamba (five seeds). The ensemble row is the final model.

| Model | HSS L1 | HSS L2 | HSS L3 | Onset AUC L1 | Onset AUC L2 | Onset AUC L3 | RPSS L1 | RPSS L2 | RPSS L3 |
|---|---|---|---|---|---|---|---|---|---|
| Climatology | 0.000 | 0.000 | 0.000 | 0.503 | 0.530 | 0.465 | -0.003 | -0.003 | -0.004 |
| Persistence | 0.444 | 0.277 | **0.199** | 0.543 | 0.524 | 0.529 | 0.152 | -0.160 | -0.323 |
| XGBoost | 0.297 | 0.124 | 0.060 | **0.903** | 0.811 | 0.709 | 0.328 | 0.157 | 0.096 |
| ConvLSTM (seed 42) | 0.414 | 0.235 | 0.136 | 0.897 | 0.711 | 0.591 | **0.388** | 0.200 | -0.156 |
| DroughtMamba, per-seed mean | 0.449 | 0.272 | 0.178 | 0.892 | 0.851 | 0.805 | 0.370 | 0.181 | 0.109 |
| DroughtMamba, calibrated ensemble | **0.455** | **0.279** | 0.181 | 0.899 | **0.870** | **0.843** | 0.382 | **0.203** | **0.139** |

Bold marks the best value in each column. Baselines win three cells: persistence on HSS at
three months, XGBoost on onset AUC and ConvLSTM on RPSS at one month. At one month the top
models sit within one seed standard deviation of each other (onset AUC 0.026, RPSS 0.013), so
those differences are not resolvable on this test set. At three months DroughtMamba keeps
positive RPSS while persistence and ConvLSTM fall below climatology, and its onset AUC stays
at 0.81 to 0.84 against 0.71 for XGBoost and 0.59 for ConvLSTM.

### Calibration: reliability diagrams at leads 1, 2 and 3

![Reliability diagrams](assets/results/reliability_diagrams.png)

### Case study: the 2018–19 drought, October 2018 to March 2019

![2018–19 case study](assets/results/case_study_2018_paper.png)

### Where it works and where it fails (per-pixel skill)

![Per-pixel skill maps](assets/results/spatial_skill_maps.png)

## Project structure

```
drought4cast/
├── config.py                  hyperparameters and channel layout
├── train.py                   single-seed training entry point
├── train_multiseed.py         5-seed sweep entry point
├── models/
│   ├── drought_mamba.py       final model (encoder, temporal Mamba, decoder)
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
│   └── threshold_sweep.py     threshold sweep diagnostic
├── viz/
│   ├── utils.py               shared map plotting helpers
│   ├── lead_comparison.py     3-lead side-by-side maps
│   ├── drought_maps.py        per-month drought class maps
│   ├── all_months.py          all-months test visualization
│   └── onset_maps.py          P(SEV) onset detection maps
├── scripts/
│   ├── generate_predictions_ensemble.py  calibrated 5-seed ensemble → .npz per lead
│   ├── eval_elevated_risk_ensemble.py    headline elevated-risk metrics
│   ├── baselines_comparison_table.py     baselines table
│   ├── reliability_diagrams.py, spatial_skill_maps.py, case_study_2018.py  figures
│   ├── audit_alignment.py, audit_recompute.py  recompute every cited number
│   └── exploratory/                      one-off diagnostics, not used for results
├── docs/alignment_audit/      registry of cited values and their source scripts
├── tests/                     unit tests
├── data/                      raw/ and processed/, not committed
├── checkpoints/               model weights, not committed
├── experiments/               eval outputs (JSON + PNG), not committed
└── logs/                      training logs, not committed
```

## Setup

```bash
conda env create -f environment.yml
conda activate mamba
export MKL_THREADING_LAYER=GNU
```

`mamba-ssm` and `causal-conv1d` need a CUDA GPU. Everything under `scripts/` that reads saved
predictions (the evaluation tables and figures) runs on CPU.

Training and long evaluations were run on a SLURM cluster through `submit.sh` and `gpu_run.sh`.
Set `PROJECT_DIR`, `CONDA_BASE`, `CONDA_ENV` and `PARTITION` in the environment to match your
cluster.

## Tests

```bash
pytest tests
```

Many tests need the preprocessed data, saved predictions or checkpoints, which are not in the
repo, so the full suite runs only on a machine that has them.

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

The final forecast is the calibrated 5-seed ensemble. Build its predictions, then score:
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

Train up to May 2010, validation 2010 to 2016, test 2016 to 2022. See `data/README.md` for the
predictors and preprocessing.

## Verifying the numbers

The [v1.1 release](https://github.com/RajashSankarBordoloi/drought4cast/releases/tag/v1.1-ensemble)
has the 15 trained models, the ensemble's test-set predictions and `verify_scores.py`, which
recomputes the results table above from the predictions with NumPy on a CPU. The prediction files
carry labels derived from GLEAM, so they follow GLEAM's terms (scientific, non-commercial use).

`docs/alignment_audit/cited_values.yaml` lists the DroughtMamba scores reported here (HSS, RPSS,
onset AUC, per seed and for the ensemble) with the script and input file that produce each one.
`python scripts/audit_alignment.py` recomputes those scores from the saved predictions and writes
a match report (tolerance 0.001) to `docs/alignment_audit/matrix.md`. The baseline scores come
from `scripts/run_statistical_baselines.py` (climatology, persistence, XGBoost) and
`train_convlstm.py`.

## License

MIT. See `LICENSE`.

# drought4cast

Spatio-temporal deep learning model for drought forecasting over India.

Predicts 3-class drought severity (ND / MOD / SEV) at monthly timescales
using gridded land-surface and atmospheric predictors (1981–2022, 0.25°).

## Project structure

```
drought4cast/
├── src/
│   ├── data/          preprocess.py, dataset.py
│   ├── models/        pixel_lstm.py, convlstm.py
│   ├── training/      trainer.py, losses.py, metrics.py
│   └── utils/         viz.py
├── configs/           base.yaml + per-experiment overrides
├── notebooks/         EDA and results analysis
├── scripts/           train.py, evaluate.py  (entry points)
├── data/              raw/ and processed/ — gitignored
└── experiments/       checkpoints, logs, metrics — gitignored
```

## Setup

```bash
pip install -r requirements.txt
```

Point the project at your data directory (default: `drought4cast/data/`):

```bash
export DROUGHT4CAST_DATA=/path/to/your/data
```

## Preprocessing

```bash
python -m src.data.preprocess
```

## Training

```bash
python scripts/train.py --config configs/experiments/pixel_lstm_lead1.yaml
```

## Target variable

Soil Moisture Percentile (SMP) computed from GLEAM v3.x using
training-period empirical CDF, mapped to 3 classes:

| Class | Label | SMP range     |
|-------|-------|---------------|
| 2     | ND    | ≥ 30%         |
| 1     | MOD   | 10% – 30%     |
| 0     | SEV   | < 10%         |

## Data

Raw data is not included in this repository.
Place files in `data/raw/`:
- `Data_Predictors_025_1981_2022_GLEAM_SM_MJO_daily_sum_rainfall.nc`
- `IMD_Rainfall_Grid_Index.mat`

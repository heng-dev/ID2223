# Real-Time Delay Forecasting for Stockholm Public Transit (SL)

ID2223 Scalable Machine Learning and Deep Learning, KTH, HT 2026: final project
(Chi Heng Liu, Luanjie Dong, Siew Yu Peh).

**Dashboard:** https://sl-delay.streamlit.app

The system forecasts the average arrival delay at every stop of SL's blue bus lines (inner-city
lines 1, 2, 3, 4, 6 and suburban trunk lines 172–179), 15 and 30 minutes ahead. Each forecast is a
median, an 80% range and the probability of a delay over 3 minutes, for 15-minute windows. The
data comes from Trafiklab (the KoDa archive of SL's real-time feed, and the live GTFS-Realtime
feed) and SMHI weather observations. Features and models live in Hopsworks, the pipelines run on
GitHub Actions, and a Streamlit dashboard shows the live forecasts on a map.

## Results

Test period 2026-11-25 to 2026-12-09 (14 days, 470,933 stop windows per lead time). Mean absolute
error on the 199,104 windows that every model forecasts (`pipelines/compare_models.py`):

| Model | MAE 15 min | MAE 30 min | ROC-AUC (> 3 min late) 15 / 30 | 80% range coverage |
|---|---|---|---|---|
| **LightGBM, last 180 days** (production) | **76.7 s** | **83.9 s** | **0.87 / 0.84** | 0.78 / 0.78 |
| LightGBM, full history | 77.9 s | 86.0 s | 0.86 / 0.83 | 0.79 / 0.79 |
| Temporal Fusion Transformer, last 180 days | 83.0 s | 84.8 s | 0.85 / 0.84 | 0.78 / 0.77 |
| Chronos-2, zero-shot, with weather and calendar covariates | 87.5 s | 87.0 s | 0.82 / 0.82 | 0.77 / 0.78 |
| Chronos-2, zero-shot | 90.4 s | 90.2 s | 0.81 / 0.81 | 0.78 / 0.78 |
| Historical average, last 180 days | 93.4 s | 93.5 s | 0.79 / 0.79 | – |
| SL's own prediction (historical average where SL has none) | 106.4 s | 108.1 s | 0.75 / 0.70 | – |

- **LightGBM is the most accurate model.** Paired bootstrap intervals (resampling whole days or
  whole stop series) exclude zero for every model's gap to it; the closest is the TFT 30 minutes
  ahead, 1.1 s behind (95% interval 0.4 to 1.7 s).
- **The ranking holds** on the 84% of windows that all models except Chronos-2 with covariates
  share, on all windows each model can forecast, and in every condition: rush hour vs. off-peak,
  dry, freezing or wet weather, and inner-city vs. trunk lines.
- **More history made the models worse.** LightGBM on the full three years scores 77.9 / 86.0 s,
  against 76.7 / 83.9 s on the last 180 days; the historical average improves from 100.1 to 93.4 s.
- **SL's prediction is poor on its own** (15 minutes ahead, 126 s where SL publishes one, against
  79 s for LightGBM) but is LightGBM's second most important input at that lead time.
- **Live service:** one cycle forecasts all 689 stop series at both lead times in 16 s, of which
  the model takes 0.1 s.

## Architecture

| Pipeline | Where it runs | What it does |
|---|---|---|
| Feature pipeline | `backfill.yml`, `daily.yml` (GitHub Actions) | Downloads KoDa archives, labels every stop arrival, builds 15-minute window features and weather, and writes them to Hopsworks feature groups. The daily job catches up on missed days and scores the previous day's live forecasts (monitoring). |
| Training pipeline | `pipelines/train.py` (laptop; Colab notebook for Chronos-2) | Trains the baselines, LightGBM and the TFT, evaluates them on the same test split and registers them in the Hopsworks Model Registry. The model with the lowest 15-minute MAE is used in production. |
| Inference pipeline | `live_service.yml` (GitHub Actions) | Polls SL's live feed every 5 minutes and forecasts every 15 minutes. One long job restarts itself every 5.6 hours, because GitHub's cron skips frequent runs. |
| Dashboard | `app/streamlit_app.py` (Streamlit Community Cloud) | Map and table of the latest forecasts, plus daily monitoring charts. |

Feature groups in Hopsworks: `sl_arrivals` (one row per trip and stop), `stop_window_delays`
(15-minute windows), `weather_hourly`, `stop_static` (stop attributes) and `monitoring`. The live
service keeps its 4-hour buffer of observations and its forecasts as small files in Hopsworks
storage, since every feature-group insert starts a server-side job.

## Data

- **History:** 2023-09-01 to 2026-12-09. About 150 of the 1,195 days are missing because KoDa has
  no archive or a truncated one (mostly July–October 2025 and October 2023); a line is also
  dropped for a day when the archive holds less than half of its scheduled arrivals. The
  remaining days give about 45,000 labelled arrivals a day and 79 million rows in the full
  feature grid.
- **Labels:** SL's feed keeps listing a stop for about 10 minutes after a bus has passed it, so
  the actual arrival is the arrival time in the latest snapshot in which that time is already in
  the past. Delay = actual minus scheduled arrival. The labels matched the feed's own delay field
  in every checked row, and 96% of scheduled arrivals get one. Clock changes are detected and
  corrected per day.
- **Windows:** 15 minutes (5-minute windows were 48% empty, 15-minute windows 3%), grouped by
  actual arrival time, so no input contains information from after the forecast time.
- **Weather:** SMHI Stockholm Observatoriekullen (temperature, precipitation, snow depth; gaps
  filled from nearby stations) and Bromma (wind).

## Models

- **Historical average:** mean delay per stop series, hour and day type (weekday, Saturday,
  Sunday or holiday).
- **SL's own prediction** at forecast time, with the historical average where SL has none.
- **LightGBM:** quantile regression (10/50/90%), one model per lead time and quantile, with the
  historical average as an input. Trains in about 11 minutes on 180 days.
- **Temporal Fusion Transformer** (pytorch-forecasting, 259k parameters): up to two hours of
  history (at least one), quantile loss, trained on the last 180 days for 16 epochs on a laptop
  GPU. Its dataset is held in memory (about 1.6 GB per month of history), which is why it uses
  180 days.
- **Chronos-2:** pretrained foundation model, zero-shot, one week of context, with and without
  weather and calendar covariates.

## Repository layout

| Path | Contents |
|---|---|
| `src/sl_delay/config.py` | Scope and settings: lines, dates, window size, lead times, holidays |
| `src/sl_delay/sources/` | Clients for KoDa, static GTFS, live GTFS-Realtime and SMHI |
| `src/sl_delay/processing/` | Labels, windows, trip-level features and model features |
| `src/sl_delay/models/` | Baselines, LightGBM, TFT, evaluation, registry and monitoring |
| `src/sl_delay/store/` | Hopsworks feature groups and file storage |
| `pipelines/` | Runnable scripts (backfill, daily ingest, training, evaluation, live service) |
| `.github/workflows/` | GitHub Actions: backfill, daily ingest, live service, reload |
| `app/` | Streamlit dashboard |
| `notebooks/colab_gpu.ipynb` | Chronos-2 evaluation on a Colab GPU |
| `tests/` | Unit tests (`pytest`) |

## Running it

Keys (in `.env` locally, as repository secrets on GitHub): `KODA_KEY`, `TRAFIKLAB_RT_KEY`,
`HOPSWORKS_API_KEY`, `HOPSWORKS_PROJECT`.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt -r requirements-ml.txt
cp .env.example .env                                   # fill in the keys
.venv/bin/python -m pytest -q

# Feature pipeline
.venv/bin/python pipelines/backfill_day.py --date 2026-11-18 --local   # one day, no upload
gh workflow run backfill.yml -f start=2023-09-01 -f end=2024-03-18 \
   -f chain_until=2026-12-09                                           # full history, in batches
.venv/bin/python pipelines/daily_ingest.py                             # catch up to yesterday

# Training pipeline (baselines and LightGBM on the last 180 days, then the TFT)
.venv/bin/python pipelines/train.py --cache data/cache --part lgbm --register
.venv/bin/python pipelines/train.py --cache data/cache --part tft --register
# Chronos-2 (needs requirements-fm.txt); the full comparison is described in compare_models.py
.venv/bin/python pipelines/foundation_eval.py --cache data/cache --every 1

# Inference pipeline and dashboard
gh workflow run live_service.yml
.venv/bin/streamlit run app/streamlit_app.py
```

## Timeline

| Date | Milestone |
|---|---|
| 2026-12-08 | One-day KoDa test; label rule validated; 15-minute windows chosen; feature groups created |
| 2026-12-08 | First backfill (inner-city lines, autumn 2026) |
| 2026-12-09 | Scope extended to the trunk lines and history back to 2023-09; first LightGBM and TFT results |
| 2026-12-10 | Full backfill on GitHub Actions in six chained batches of 200 days |
| 2026-12-11 | Final training runs, history-length test, Chronos-2 evaluation, model comparison with bootstrap intervals |
| 2026-12-12 | Live service started on GitHub Actions |
| 2026-12-13 | Dashboard deployed on Streamlit Community Cloud |

# Real-Time Delay Forecasting for Stockholm Public Transit (SL)

**Live dashboard:** https://sl-delay.streamlit.app

Final project in ID2223 Scalable Machine Learning and Deep Learning, KTH, HT 2026, by
Chi Heng Liu, Luanjie Dong and Siew Yu Peh.

The system forecasts how late SL's blue buses will be at each stop, 15 and 30 minutes ahead. It
covers the inner-city lines 1, 2, 3, 4 and 6 and the suburban trunk lines 172–179. Each forecast
covers a 15-minute window and gives the median delay, an 80% range and the probability of a delay
over 3 minutes.

## Architecture

| Part | Runs on | What it does |
|---|---|---|
| Feature pipeline | GitHub Actions, daily | Downloads the previous day's data, labels every stop arrival, builds the features and scores that day's live forecasts |
| Training pipeline | Laptop; Colab for Chronos-2 | Trains and evaluates the models and registers them; the one with the lowest 15-minute error goes to production |
| Inference pipeline | GitHub Actions, continuously | Polls SL's live feed every 5 minutes and forecasts every 15 minutes |
| Dashboard | Streamlit Community Cloud | Shows the latest forecasts on a map and the daily monitoring results |

Hopsworks holds the feature store, the model registry and the live forecasts.

## Data

- **Delays:** Trafiklab's KoDa archive of SL's real-time feed, from September 2023 onwards, about
  45,000 labelled arrivals a day. About 150 of the 1,195 days up to 9 December 2026 are missing
  because the archive has no usable data for them. The live service reads the same feed directly.
- **Weather:** SMHI observations of temperature, precipitation, snow depth and wind.
- **Features:** recent delays at the stop, at upstream stops and along the line; the delays of the
  buses on their way to the stop; timetable, calendar and weather; and SL's own prediction.

## Results

Mean absolute error (MAE) on a held-out test period, 25 November to 9 December 2026, on the
199,104 test cases (both lead times together) that every model forecasts:

| Model | MAE 15 min | MAE 30 min | ROC-AUC (> 3 min late), 15 / 30 min |
|---|---|---|---|
| **LightGBM, last 180 days (production)** | **76.7 s** | **83.9 s** | **0.87 / 0.84** |
| LightGBM, full history | 77.9 s | 86.0 s | 0.86 / 0.83 |
| Temporal Fusion Transformer, last 180 days | 83.0 s | 84.8 s | 0.85 / 0.84 |
| Chronos-2, zero-shot, with covariates | 87.5 s | 87.0 s | 0.82 / 0.82 |
| Chronos-2, zero-shot | 90.4 s | 90.2 s | 0.81 / 0.81 |
| Historical average, last 180 days | 93.4 s | 93.5 s | 0.79 / 0.79 |
| SL's own prediction (historical average where SL has none) | 106.4 s | 108.1 s | 0.75 / 0.70 |

- LightGBM is the most accurate model at both lead times, and the gap to every other model is
  statistically significant (paired bootstrap, 95% intervals).
- Recent data beats more data: training on the last 180 days gives a lower error than training on
  all three years.
- The live service has run since 12 December 2026. Over its first eight days (12–19 December) the
  daily error was 73–93 s at 15 minutes and 80–105 s at 30 minutes. The dashboard shows the
  current figures.

## Repository

| Path | Contents |
|---|---|
| `src/sl_delay/` | Library code: data sources, labels and features, models, Hopsworks storage |
| `pipelines/` | Scripts for backfill, daily ingest, training, evaluation and live inference |
| `app/` | Streamlit dashboard |
| `notebooks/` | Chronos-2 evaluation on a Colab GPU |
| `tests/` | Unit tests for the labels and trip features |
| `.github/workflows/` | Scheduled and manual GitHub Actions jobs |

# Real-Time Delay Forecasting for Stockholm Public Transit (SL)

ID2223 Scalable Machine Learning and Deep Learning — final project
(Chi Heng Liu, Luanjie Dong, Siew Yu Peh).

The system forecasts the average arrival delay at each stop of SL's inner-city blue bus lines
(1, 2, 3, 4, 6) in 15-minute windows, 15 and 30 minutes ahead. Data comes from Trafiklab
(KoDa historical archive and live GTFS-Realtime) and SMHI weather observations. Features live
in a Hopsworks feature store, and pipelines run on GitHub Actions.

> Work in progress. Full documentation follows as the pipelines are completed.

## Layout

| Path | Contents |
|---|---|
| `src/sl_delay/config.py` | Scope and settings: lines, dates, window size, horizons |
| `src/sl_delay/sources/` | KoDa, static GTFS, live GTFS-RT and SMHI clients |
| `src/sl_delay/processing/` | Label extraction, windowing and features |
| `src/sl_delay/store/` | Hopsworks feature store access |
| `pipelines/` | Runnable pipeline scripts |
| `.github/workflows/` | Scheduled and manual GitHub Actions workflows |
| `tests/` | Unit tests (`pytest`) |

## Labels

SL's realtime feed keeps each stop for about 10 minutes after the bus has passed it. The
observed arrival is the arrival time in the latest snapshot in which that time is already in
the past. Delay = observed arrival − scheduled arrival.

## Running locally

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env    # fill in the keys
.venv/bin/python -m pytest -q
.venv/bin/python pipelines/backfill_day.py --date 2026-11-18 --local
```

Secrets: `KODA_KEY`, `TRAFIKLAB_RT_KEY`, `TRAFIKLAB_STATIC_KEY`, `HOPSWORKS_API_KEY`,
`HOPSWORKS_PROJECT`, `HF_TOKEN`, `HF_USERNAME`. On GitHub they are repository secrets.

# Real-Time Delay Forecasting for Stockholm Public Transit (SL)

ID2223 Scalable Machine Learning and Deep Learning — final project
(Chi Heng Liu, Luanjie Dong, Siew Yu Peh).

The system forecasts the average arrival delay at each stop of SL's blue bus lines (inner-city
lines 1, 2, 3, 4, 6 and suburban trunk lines 172, 173, 175, 176, 177, 178, 179) in 15-minute windows, 15 and 30 minutes ahead. Data comes from Trafiklab
(KoDa historical archive and live GTFS-Realtime) and SMHI weather observations. Features live
in a Hopsworks feature store, and pipelines run on GitHub Actions.

> Work in progress. See [Progress log](#progress-log) at the end for the current status.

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

## Progress log

### Current status (2026-12-09)

**Results (checkpoint 2).** Test period 2026-11-25 to 2026-12-08, mean absolute error per
stop and 15-min window:

| Model | MAE 15 min | MAE 30 min | ROC-AUC (>3 min late) 15 / 30 | 80% interval coverage |
|---|---|---|---|---|
| Historical average | 90.5 s | 90.5 s | 0.81 / 0.81 | – |
| SL's own prediction (historical average where SL has none) | 104.8 s | 100.6 s | 0.74 / 0.74 | – |
| LightGBM | **77.2 s** | **85.4 s** | **0.87 / 0.84** | 0.78 |
| TFT (9 epochs, best = the 8th) | 86.3 s* | 90.1 s* | 0.85 / 0.84 | 0.80 |

\* The TFT forecasts 88% of the test windows (it needs at least an hour of history at the
stop). On those same windows LightGBM scores 78.3 / 86.9 s and the historical average
91.9 / 92.1 s. Where SL publishes a prediction, its error is 142 s (15 min) and 179 s (30 min)
against 85 / 108 s for LightGBM on the same windows. Rush hours are hardest for every model
(LightGBM 86 s, TFT 96 s, historical average 106 s at 15 min).

**In progress: larger dataset (decided 2026-12-09).** Backfilling every day from 2023-09-01 to
2026-12-08 for 12 lines (about 1,190 days, roughly 45,000 arrivals a day) on GitHub Actions in
batches of 200 days (`pipelines/backfill_batches.py`). The daily job is paused meanwhile so it
cannot cancel a waiting batch (one writer at a time).

**Next**
1. Refresh stop attributes once the backfill is done (`build_windows.py --stops-only`), then
   re-enable the daily job and ingest the days since 2026-12-09.
2. Trip-level features: the current delay of each bus heading to a stop.
3. Retrain baselines, LightGBM and the TFT on the larger dataset (full TFT training on a Colab
   GPU), and compare with a pretrained foundation model (Chronos-2, zero-shot and with covariates).
4. Live service and dashboard: not before the group decides (both are manual-only for now).
5. EDA notebook, error analysis, report draft (checkpoint 3).

### Done

| Date | Step |
|---|---|
| 2026-12-08 | Keys verified (Trafiklab realtime/static/KoDa, Hopsworks, Hugging Face); GitHub secrets set |
| 2026-12-08 | One-day KoDa test (2026-11-18): 65 MB download, 6,003 snapshots, 17 s to process, 96% of scheduled stop arrivals labelled, 226 series |
| 2026-12-08 | Label rule validated: computed delays match the feed's own delay field in 100% of rows |
| 2026-12-08 | Window size changed from 5 to 15 min (5-min windows were 48% empty, 15-min only 3%) |
| 2026-12-08 | Feature groups created: `sl_arrivals`, `weather_hourly` (backfilled from 2026-07-31), `stop_window_delays`, `stop_static` |
| 2026-12-08 | Backfill restructured: parallel jobs save artifacts, one job writes (Hopsworks offline feature groups reject concurrent writers) |
| 2026-12-08 | Live poller, daily ingest, monitoring, model, training, inference and dashboard code written |
| 2026-12-08 | Full backfill loaded into Hopsworks: 100 of 105 days, 2,274,106 arrivals, 1,520,357 windows, 281 stop series |
| 2026-12-08 | Excluded 2026-09-27, 2026-09-28 and 2026-11-06: KoDa's archives for those days are incomplete (no 7z end header), an outage on Trafiklab's side |
| 2026-12-08 | Fixed: KoDa has no timetable for 2026-11-11 and 2026-11-24; the pipeline now falls back to the most recent earlier timetable |
| 2026-12-08 | Fixed: on 2026-10-25 (clocks went back) every delay was off by exactly 1 hour, so most arrivals were dropped. Labels now measure SL's schedule-clock offset from the feed and apply it (also covers the March change) |
| 2026-12-09 | Feature groups `sl_arrivals` and `stop_window_delays` moved to version 2, partitioned by day: version 1 was one large Delta table whose ~50 MB file could not be read back by the client, so every merge failed. Version 2 holds 102 days, 2,337,743 arrivals, 1,562,131 windows; merges verified |
| 2026-12-09 | Re-processed 2026-10-25, 2026-11-11 and 2026-11-24 with the fixes (18,876 / 23,965 / 24,998 arrivals) |
| 2026-12-09 | First LightGBM run (on version 1 data): MAE 82.6 s at 15 min vs 95.5 s for the historical average |
| 2026-12-08 | Kept with a note: 2026-09-20 has only 9,947 arrivals (median 24,760), a partial outage in KoDa's archive; the data it has is valid |
| 2026-12-09 | GitHub's cron ran the 5-minute live poller only once overnight, so polling and inference moved into one long-running job (`live_service.yml`) that restarts itself every ~5.5 h; cron is only a safety net |
| 2026-12-09 | Fixed: LightGBM and PyTorch in one process deadlocked (two OpenMP runtimes); the TFT now trains in its own process |
| 2026-12-09 | Fixed: 27 stop series had no location (stops missing from the latest timetable); earlier timetables are now searched |
| 2026-12-09 | Code cleanup: duplicated feed parsing, feature-store helpers and constants merged; finished migration and unused scripts removed |
| 2026-12-09 | Full training run: LightGBM MAE 77.2 s (15 min) / 85.4 s (30 min), TFT 86.3 / 90.1 s, historical average 90.5 s |
| 2026-12-09 | Models saved: `sl_delay_lgbm` v1 and `sl_delay_tft` v1 in the Hopsworks Model Registry (local copies in `data/models/`) |
| 2026-12-09 | Scope expanded to the 17x trunk lines and history from 2023-09-01 (KoDa has SL data back to at least 2023-09). Fixed for 2023 archives: the clock-offset check mistook a few previous-day trips after midnight for a -24 h offset |
| 2026-12-09 | Weather history 2023-08 to 2026-12 loaded (29,439 hours) from SMHI's archive with fallback stations |

### Design decisions

- **Scope:** blue bus lines: inner-city 1, 2, 3, 4, 6 and suburban trunk lines 172–179 (express
  variants excluded). History: every day from 2023-09-01 to 2026-12-08, including summers and
  Christmas periods, because the live service runs over Christmas 2026. The first version used
  only the inner-city lines and 2026-08-24 to 2026-12-06. Possible later addition: Pendeltåg.
- **Feed coverage:** a line-day is dropped when the archive holds under 50% of its scheduled
  stop arrivals (normal days: about 95%); e.g. lines 1 and 2 on 2023-09-18 (8%).
- **Weather stations:** gaps in the central station are filled from nearby stations
  (precipitation: Tullinge for 2023; snow depth: the old Stockholm manual station until March
  2024, then Norsborg until the central station starts in February 2025).
- **Target:** mean delay of buses *arriving* at a stop in a 15-min window, forecast 15 and
  30 min ahead (the windows starting 15 and 30 min after the forecast time). Grouping by
  actual arrival time means a window is fully known when it ends, so model inputs never
  contain future information.
- **Labels:** observed arrival = arrival time in the latest snapshot after the bus passed.
- **SL baseline:** SL's own prediction is only available for about half of the windows 15 min
  ahead (trips appear in the feed shortly before they start); elsewhere the historical
  average is used.
- **Weather:** SMHI Observatoriekullen (temperature, precipitation, snow depth) and Bromma
  (wind; the central station has no wind sensor). The autumn was mild: few freezing hours,
  at most 5 cm of snow.
- **Live data:** the poller keeps a rolling 4-hour buffer as a file in Hopsworks storage rather
  than a feature group, because each feature-group insert starts a server-side job.
- **API quota:** the live poller and the inference job together call the realtime API 12
  times an hour (about 8,600 calls a month).
- **TFT training:** 9 epochs on the Mac (about 107 s each on the Apple GPU); the checkpoint with
  the lowest validation loss is kept. Test forecasts use, per origin, the sample with the
  longest history (the library also creates shorter-history samples after gaps).

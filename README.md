# Real-Time Delay Forecasting for Stockholm Public Transit (SL)

ID2223 Scalable Machine Learning and Deep Learning — final project
(Chi Heng Liu, Luanjie Dong, Siew Yu Peh).

The system forecasts the average arrival delay at each stop of SL's inner-city blue bus lines
(1, 2, 3, 4, 6) in 15-minute windows, 15 and 30 minutes ahead. Data comes from Trafiklab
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

### Current status (2026-12-08)

**Waiting on**
- **First full training run** (baselines, LightGBM, TFT) on the Mac.
- **GitHub's scheduler:** scheduled runs are heavily delayed on this repository (the live
  poller ran once overnight instead of 8 times an hour; the 04:30 UTC daily job had not
  started by 06:00). Being watched.
- **First scheduled runs of the live poller** (`live.yml`); GitHub can take a while to start a
  new schedule.

**Next, once the history is in**
1. First training run: baselines, LightGBM and the TFT on a chronological split (last 14 days
   test, 14 days before that validation). Results go to the group (checkpoint 2).
2. Register the best models in the Hopsworks Model Registry.
3. Push the inference workflow (every 15 min) and deploy the dashboard to Hugging Face Spaces.
4. After a day of live forecasts, the daily job starts filling the monitoring feature group.
5. EDA notebook, error analysis (peak hours, weather, inner vs. outer stops), report draft
   (checkpoint 3).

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

### Design decisions

- **Scope:** inner-city blue lines 1, 2, 3, 4, 6; history 2026-08-24 to 2026-12-06 (one
  autumn timetable, close to live conditions). Possible later additions: suburban 17x trunk
  lines, Pendeltåg, and last winter's data if weather effects need more snow days.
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

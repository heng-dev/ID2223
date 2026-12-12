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

### Current status (2026-12-12)

**Results on the full dataset (checkpoint 2, second round).** Test period 2026-11-25 to
2026-12-09 (14 days, 470,933 stop windows per lead time), mean absolute error per stop and
15-min window. LightGBM and the baselines train on the full history (2023-09 to 2026-11);
the TFT on the last 180 days (see the memory limit under Design decisions).

| Model | MAE 15 min | MAE 30 min | ROC-AUC (>3 min late) 15 / 30 | 80% interval coverage |
|---|---|---|---|---|
| Historical average | 99.0 s | 99.0 s | 0.75 / 0.75 | – |
| SL's own prediction (historical average where SL has none) | 102.8 s | 105.8 s | 0.76 / 0.71 | – |
| LightGBM (`sl_delay_lgbm` v2) | **75.5 s** | **84.6 s** | **0.87 / 0.83** | 0.80 |
| TFT, 8 epochs (`sl_delay_tft` v2)* | 82.7 s | 84.9 s | 0.85 / 0.84 | 0.79 |
| TFT, 16 epochs (`sl_delay_tft` v3)* | 82.3 s | 84.5 s | 0.85 / 0.84 | 0.78 |
| Chronos-2, zero-shot, no covariates** | 89.6 s | 89.7 s | 0.81 / 0.80 | 0.78 |
| Chronos-2, zero-shot, weather and calendar covariates** | 86.4 s | 86.3 s | 0.82 / 0.82 | 0.77 / 0.79 |

\* The TFT forecasts the windows where the stop has at least an hour of history (77% of test
windows at 15 min, 90% at 30 min). On those same windows: LightGBM 77.2 / 85.5 s, historical
average 100.0 / 100.2 s. So the TFT is behind LightGBM at 15 min and level with it at 30 min.
Doubling training to 16 epochs (2.5 h) lowered the validation loss from 48.3 to 47.8 but the
test error by only 0.4 s.

\*\* Pretrained model (no training on our data), 1 week of history (672 windows) as context, a forecast
from every 4th window. On the same windows: LightGBM 76.4 / 84.9 s, historical average
99.6 / 99.0 s. Covariates improve it by about 3 s but it stays well behind LightGBM. Speed on
a free Colab T4: 290 forecasts/s without covariates (13 min), 23/s with (2 h 47 min).
Chronos-3 (base) runs at 13/s (about 5 h without covariates), too slow for free Colab, so it
was stopped; it could be evaluated on a sample of forecast times.

Where SL publishes a prediction, its error is 126 s (15 min) and 152 s (30 min), against 80 /
97 s for LightGBM on the same windows.

**Does the TFT need the full history? No: more history makes the models worse.** LightGBM
and the historical average retrained on the same last 180 days as the TFT
(`train.py --part lgbm --lgbm-days 180 --results data/results_lgbm180`, 11 min, 30 GB peak):

| Model (same test period) | MAE 15 min | MAE 30 min | ROC-AUC 15 / 30 | 80% coverage |
|---|---|---|---|---|
| Historical average, full history | 99.0 s | 99.0 s | 0.75 / 0.75 | – |
| Historical average, last 180 days | 91.5 s | 91.5 s | 0.79 / 0.79 | – |
| LightGBM, full history | 75.5 s | 84.6 s | 0.87 / 0.83 | 0.80 |
| LightGBM, last 180 days | **74.0 s** | **82.3 s** | **0.87 / 0.84** | 0.78 |

On the windows the TFT forecasts: TFT 82.7 / 84.9 s, LightGBM 77.2 / 85.5 s (full history)
and 75.9 / 83.4 s (180 days). So the TFT's gap to LightGBM is not caused by its shorter
history. Recent months describe current delays better than older years, probably because
timetables, roadworks and traffic patterns change; the historical average gains the most
(99.0 → 91.5 s), since it weights 2023 as much as last month. One test period only, so this
should be checked on a second period before relying on it.

**All models on the same windows** (`pipelines/compare_models.py`; results in
`comparison.csv` and `comparison_splits.csv`). Only the 199,104 windows (21%) that every model
forecasts: the TFT needs an hour of history at the stop and Chronos-2 forecasts from every 4th
window. Probability of a delay over 3 min is derived from each model's 10/50/90% quantiles.

| Model | MAE 15 / 30 min | RMSE 15 / 30 min | ROC-AUC 15 / 30 | F1 15 / 30 | 80% coverage 15 / 30 |
|---|---|---|---|---|---|
| Historical average, full history | 100.1 / 100.4 s | 146.5 / 145.1 s | 0.75 / 0.75 | 0.47 / 0.47 | – |
| Historical average, 180 days | 93.4 / 93.5 s | 140.5 / 138.5 s | 0.79 / 0.79 | 0.50 / 0.50 | – |
| SL's prediction (hist. average where none) | 106.4 / 108.1 s | 153.6 / 160.2 s | 0.75 / 0.70 | 0.36 / 0.38 | – |
| Chronos-2, zero-shot | 90.4 / 90.2 s | 134.4 / 133.3 s | 0.81 / 0.81 | 0.53 / 0.52 | 0.78 / 0.78 |
| Chronos-2 + weather and calendar | 87.5 / 87.0 s | 129.8 / 128.8 s | 0.82 / 0.83 | 0.55 / 0.54 | 0.77 / 0.78 |
| TFT, 180 days, 16 epochs | 83.0 / 84.8 s | 122.2 / 126.3 s | 0.85 / 0.84 | 0.59 / 0.57 | 0.78 / 0.78 |
| LightGBM, full history | 77.9 / 86.0 s | 115.1 / 126.3 s | 0.86 / 0.83 | 0.62 / 0.54 | 0.79 / 0.79 |
| LightGBM, 180 days | **76.7 / 83.9 s** | **114.9 / 124.6 s** | **0.87 / 0.84** | **0.62 / 0.56** | 0.78 / 0.78 |

MAE (s) by condition, 15 min ahead (30 min in brackets):

| Condition | Hist. avg (180 d) | Chronos-2 + cov. | TFT | LightGBM (180 d) |
|---|---|---|---|---|
| Off-peak | 90.5 (90.6) | 85.8 (84.9) | 80.9 (82.0) | **74.7 (81.4)** |
| Rush hour | 104.8 (107.3) | 94.2 (96.9) | 91.7 (98.0) | **84.4 (95.7)** |
| Dry, 0 °C or above | 92.2 (92.0) | 86.7 (85.8) | 81.7 (82.9) | **75.6 (82.3)** |
| Dry, below 0 °C | 98.3 (100.2) | 90.3 (92.1) | 87.5 (91.9) | **80.4 (90.3)** |
| Precipitation | 89.1 (89.8) | 85.9 (84.1) | 83.2 (84.1) | **75.6 (82.3)** |
| Inner-city lines 1–6 | 92.5 (95.0) | 86.7 (88.4) | 82.6 (**87.2**) | **78.0** (87.6) |
| Trunk lines 172–179 | 94.2 (92.3) | 88.2 (85.9) | 83.4 (82.8) | **75.3 (80.8)** |

Ranking is the same in every condition: LightGBM, then the TFT, then Chronos-2, then the
baselines; the TFT only matches LightGBM 30 min ahead on the inner-city lines. Rush hours and
freezing dry weather are hardest for every model. SL's own prediction is poor on its own but
is LightGBM's second most important input at 15 min (after the historical average): LightGBM
learns how to correct it. The TFT relies most on the line, the stop, the recent delays at the
stop and on the line, and, for the forecast windows, the time of day and the delay of the
buses already on their way (`tft_importance.json`).

**Are the differences real?** Each model's MAE minus LightGBM's (180 days) on the windows both
forecast, with 95% paired bootstrap intervals that resample whole days (14) or whole stop
series (about 620), since errors within a day or a series are correlated
(`comparison_gaps.csv`):

| Model | Gap 15 min (95% CI by day) | Gap 30 min (95% CI by day) |
|---|---|---|
| LightGBM, full history | +1.5 s [1.3, 1.7] | +2.3 s [2.0, 2.6] |
| TFT | +6.4 s [5.7, 7.1] | +1.1 s [0.4, 1.7] |
| Chronos-2 + covariates | +11.4 s [10.0, 13.0] | +3.7 s [2.4, 4.9] |
| Chronos-2, zero-shot | +14.6 s [13.1, 16.4] | +7.0 s [5.7, 8.5] |
| Historical average, 180 days | +17.6 s [16.3, 18.7] | +9.3 s [8.5, 10.0] |
| SL's prediction | +28.8 s [26.9, 30.6] | +23.5 s [22.2, 24.8] |

Every interval excludes zero, by day and by series: LightGBM (180 days) is better than every
other model at both lead times, including the TFT 30 min ahead, though that gap is small
(1.1 s). Training on 180 days rather than the full history is also a real improvement.

**Robustness: the ranking does not depend on the shared windows.** On all test windows each
model forecasts (`comparison_all.csv`), the order is the same: LightGBM 180 days 74.0 / 82.3 s
(100% of windows), TFT 82.3 / 84.5 s (77% / 90%), Chronos-2 + covariates 86.4 / 86.3 s (25%),
historical average 91.5 s, SL's prediction 102.8 / 105.8 s.

**Wider shared set.** Chronos-2 zero-shot re-run on every window (on the Mac's GPU: 397
forecasts/s, 39 min; a free Colab T4 managed 290/s), MAE 88.9 / 89.6 s. Leaving out Chronos-2
with covariates (still every 4th window: about 8 h for every window), the models share 84% of
the test windows (77% at 15 min, 90% at 30 min, the TFT's coverage;
`compare_models.py --drop "Chronos-2 + covariates" --suffix _wide`):

| Model | MAE 15 min | MAE 30 min |
|---|---|---|
| LightGBM, 180 days | **75.9 s** | **83.4 s** |
| LightGBM, full history | 77.2 s | 85.5 s |
| TFT | 82.3 s | 84.5 s |
| Chronos-2, zero-shot | 89.9 s | 90.0 s |
| Historical average, 180 days | 93.1 s | 92.7 s |
| SL's prediction | 106.2 s | 107.3 s |

Same ranking as on the 21% shared set.

**Next**
1. Dashboard hosting: Hugging Face now requires a paid plan for Docker (Streamlit) Spaces on its
   free hardware (HTTP 402 on 2026-12-12); only static Spaces are free. To decide: pay, move the
   Streamlit app to Streamlit Community Cloud, or rebuild it as a static page fed by the live service.
2. Live results for the report: rolling MAE of live forecasts against observed delays, once a few
   weeks of monitoring exist (deadline 2027-01-11).
3. Optional: confirm the history-length finding on a second test period.
4. Final report: first draft written (2 pages; kept outside the repo).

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
| 2026-12-09 | First-round results (inner-city lines, 2026-08-24 to 2026-12-08, test 2026-11-25 to 2026-12-08): LightGBM 77.2 / 85.4 s, TFT 86.3 / 90.1 s, historical average 90.5 s, SL's prediction 104.8 / 100.6 s |
| 2026-12-09 | Trip-level features: the current delay of the buses on their way to each stop |
| 2026-12-10 | Backfill run on GitHub Actions in 6 batches of 200 days, each starting the next: about 1,040 of 1,195 days loaded, through 2026-12-09 |
| 2026-12-10 | Excluded about 150 days where KoDa has no usable data: the archive does not exist (HTTP 400 "does not exist") or is truncated (zeroed 7z start header, no end header; only the first hour survives). Concentrated in July to October 2025 (96 of 200 days in batch 4) and October 2023 |
| 2026-12-10 | Batch 3 failed to load (HDFS error, then a commit conflict with batch 6 loading at the same time). Reloaded on its own with `reload.yml`, which downloads a run's saved artifacts and loads them one writer at a time |
| 2026-12-10 | Stop attributes refreshed for all 12 lines (`build_windows.py --stops-only`) |
| 2026-12-11 | Feature-store reads made robust: Hopsworks' query service times out on large reads and sometimes hangs. Reads now go week by week in separate processes, each with its own certificate folder, killed after 4 min and retried; finished weeks are kept so a read can resume |
| 2026-12-11 | Memory: the full feature grid is 79 million rows (45 GB in pandas, 32 GB peak); the TFT dataset needs about 1.6 GB per month of history. The TFT therefore uses the last 180 days (8.6 GB, 5.4 million rows, 619 series) |
| 2026-12-11 | LightGBM retrained on the full history: MAE 75.5 / 84.6 s; registered as `sl_delay_lgbm` v2 (74 min, 35 GB peak) |
| 2026-12-11 | Free Colab (T4, 2 CPU threads) was too slow for the TFT: data loading could not keep up with the GPU, and the first epoch had not finished after 47 min. The TFT trained on the Mac instead (Apple GPU, 9.4 min an epoch, 75 min in total); registered as `sl_delay_tft` v2 |
| 2026-12-11 | History-length test: LightGBM on the last 180 days scores 74.0 / 82.3 s, better than on the full history (75.5 / 84.6 s); historical average 91.5 s vs 99.0 s. Options `--lgbm-days` and `--results` added to `train.py` |
| 2026-12-11 | TFT trained for 16 epochs (2.5 h on the Mac): MAE 82.3 / 84.5 s (8 epochs: 82.7 / 84.9 s); registered as `sl_delay_tft` v3 |
| 2026-12-11 | `sl_delay_lgbm` v3 registered: LightGBM on the last 180 days (74.0 / 82.3 s), now the production model |
| 2026-12-11 | Daily ingest for 2026-12-10 (48,551 arrivals, 93–99% coverage per line). The daily job now catches up missed days itself and has a backup schedule (GitHub skipped one scheduled run and delayed another by 15 h) |
| 2026-12-11 | Live inference tested end to end: 1,378 forecasts (689 series × 2 lead times) in 16 s, of which 0.1 s is the model |
| 2026-12-11 | Bootstrap confidence intervals and an all-windows robustness check added to `compare_models.py`: LightGBM (180 days) is better than every other model at both lead times |
| 2026-12-11 | Chronos-2 zero-shot on every test window (Mac GPU, 39 min): 88.9 / 89.6 s; models without Chronos-2 + covariates share 84% of test windows, same ranking |
| 2026-12-11 | All models compared on the same 199,104 test windows, overall and by rush hour, weather and line group (`pipelines/compare_models.py`) |
| 2026-12-11 | Chronos-2 evaluated on the Colab GPU: zero-shot 89.6 / 89.7 s (13 min); with weather and calendar covariates 86.4 / 86.3 s (2 h 47 min). Chronos-3 stopped: about 5 h without covariates on a free T4 |
| 2026-12-12 | Live service started on GitHub Actions (self-restarting chain plus a 2-hourly safety-net schedule): first forecasts at 06:15 UTC, 1,378 per run |
| 2026-12-12 | Dashboard deployment to Hugging Face failed: Docker Spaces on free hardware now need a paid plan (HTTP 402) |
| 2026-12-12 | First draft of the 2-page final report |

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
- **TFT training:** 8 epochs of 4,000 batches of 1,024 samples on the Mac (Apple GPU, about
  9.4 min each); the checkpoint with the lowest validation loss is kept. Free Colab is slower
  because its 2 CPU threads cannot prepare batches fast enough; Colab is used for the
  foundation models, which need the GPU but little data preparation.
- **TFT history:** the last 180 days, because pytorch-forecasting builds its whole dataset in
  memory (about 1.6 GB per month of history, so the full 3 years would need 50–55 GB). The
  validation and test weeks are the same as for LightGBM. Test forecasts use, per origin, the sample with the
  longest history (the library also creates shorter-history samples after gaps).

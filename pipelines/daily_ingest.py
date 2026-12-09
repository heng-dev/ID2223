"""Daily update: yesterday's KoDa history, weather, windows and the live trip map.

    python pipelines/daily_ingest.py                 # yesterday (Stockholm time)
    python pipelines/daily_ingest.py --date 2026-12-07
"""
import argparse
import logging
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from backfill_day import run as backfill_day  # noqa: E402
from sl_delay import config  # noqa: E402
from sl_delay.processing import windows  # noqa: E402
from sl_delay.sources import gtfs_static, koda, smhi  # noqa: E402
from sl_delay.store import fs, live  # noqa: E402

log = logging.getLogger("daily_ingest")


def refresh_trip_map(day: date) -> None:
    """Trip lookup for the live poller, and for today and tomorrow (inference) the scheduled
    counts per window and every scheduled stop arrival (for the trip-level features)."""
    zip_path = koda.fetch_static(day)
    static = gtfs_static.load(zip_path)
    live.write("trip_map.parquet", static.trips[["trip_id", "line", "direction_id"]])
    days = [day + timedelta(days=k) for k in (1, 2)]
    sched = pd.concat([gtfs_static.scheduled_counts(zip_path, static, d) for d in days], ignore_index=True)
    sched = sched.groupby(["series_id", "window_ts"], as_index=False).n_scheduled.sum()
    live.write("schedule.parquet", sched)
    live.write("schedule_trips.parquet",
               pd.concat([gtfs_static.scheduled_trips(zip_path, static, d) for d in days], ignore_index=True))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", type=date.fromisoformat)
    a = ap.parse_args()
    day = a.date or (datetime.now(config.TZ).date() - timedelta(days=1))

    # 1. Arrivals for the day.
    out = backfill_day(day, local=False, keep_raw=False)
    today_arr = pd.read_parquet(out)

    # 2. Weather (re-upserting the last months is cheap and fills any gaps).
    fs.insert_weather(smhi.hourly("latest-months"))

    # 3. Windows for the day, with the previous day as context for rolling/upstream features.
    prev = fs.read_arrivals((day - timedelta(days=1)).isoformat(), (day - timedelta(days=1)).isoformat())
    w = windows.build(pd.concat([prev, today_arr], ignore_index=True)[today_arr.columns])
    w = w[w.window_start >= pd.Timestamp(day, tz=config.TZ)]
    fs.insert_windows(w)

    # 4. Trip lookup for the live poller (the static feed covers the coming days too).
    refresh_trip_map(day)

    # 5. Monitoring: yesterday's live forecasts against the observed windows.
    preds = live.read("predictions_log.parquet")
    if len(preds):
        from sl_delay.models.monitor import daily_quality
        q = daily_quality(preds, w, day)
        if len(q):
            fs.insert_monitoring(q)
            log.info("monitoring:\n%s", q.round(1).to_string(index=False))
    log.info("daily ingest for %s done", day)

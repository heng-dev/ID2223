"""Daily update: KoDa history, weather, windows, monitoring and the live trip map.

    python pipelines/daily_ingest.py                 # every day since the last ingested one, up to yesterday
    python pipelines/daily_ingest.py --date 2026-12-07

GitHub's cron sometimes runs hours late or not at all, so without --date the job catches up
on every day missed since the last successful run (state in daily_state.parquet, at most
MAX_CATCH_UP days). A second run on the same day finds nothing to do.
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
STATE = "daily_state.parquet"
MAX_CATCH_UP = 7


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


def ingest_day(day: date) -> pd.DataFrame:
    """Arrivals and windows for one day, and monitoring of that day's live forecasts."""
    out = backfill_day(day, local=False, keep_raw=False)
    today_arr = pd.read_parquet(out)
    # Windows for the day, with the previous day as context for rolling/upstream features.
    prev = fs.read_arrivals((day - timedelta(days=1)).isoformat(), (day - timedelta(days=1)).isoformat())
    w = windows.build(pd.concat([prev, today_arr], ignore_index=True)[today_arr.columns])
    w = w[w.window_start >= pd.Timestamp(day, tz=config.TZ)]
    fs.insert_windows(w)
    # Monitoring: the day's live forecasts against the observed windows.
    preds = live.read("predictions_log.parquet")
    if len(preds):
        from sl_delay.models.monitor import daily_quality
        q = daily_quality(preds, w, day)
        if len(q):
            fs.insert_monitoring(q)
            log.info("monitoring:\n%s", q.round(1).to_string(index=False))
    return w


def days_to_ingest(yesterday: date) -> list[date]:
    state = live.read(STATE)
    last = date.fromisoformat(state.last_date.iloc[0]) if len(state) else yesterday - timedelta(days=1)
    first = max(last + timedelta(days=1), yesterday - timedelta(days=MAX_CATCH_UP - 1))
    return [first + timedelta(days=k) for k in range((yesterday - first).days + 1)]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", type=date.fromisoformat)
    a = ap.parse_args()
    yesterday = datetime.now(config.TZ).date() - timedelta(days=1)
    days = [a.date] if a.date else days_to_ingest(yesterday)
    if not days:
        log.info("nothing to do: %s already ingested", yesterday)
        raise SystemExit(0)
    log.info("ingesting %s", ", ".join(d.isoformat() for d in days))

    for day in days:
        ingest_day(day)
        if not a.date:
            live.write(STATE, pd.DataFrame({"last_date": [day.isoformat()]}))
        log.info("daily ingest for %s done", day)

    # Weather (re-upserting the last months is cheap and fills any gaps).
    fs.insert_weather(smhi.hourly("latest-months"))
    # Trip lookup and timetable for the live service (the static feed covers the coming days too).
    refresh_trip_map(max(days))

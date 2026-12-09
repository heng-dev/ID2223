"""Hopsworks feature store access: one place for names, keys and versions."""
import functools
import logging

import pandas as pd

from sl_delay import config

log = logging.getLogger(__name__)

# Version 2 of the large groups is partitioned by day. Version 1 was one big Delta table; the
# full backfill wrote a ~50 MB file that the client could not read back, so every later merge
# (upsert) failed. With daily partitions each write only touches small per-day files.
ARRIVALS_FG = dict(
    name="sl_arrivals",
    version=2,
    primary_key=["trip_id", "service_date", "stop_sequence"],
    partition_key=["service_date"],
    event_time="scheduled_time",
    description="Observed SL blue-line stop arrivals, one row per trip and stop, from KoDa GTFS-RT history. "
                "delay_s = actual - scheduled; sl_pred_delay_<h> = SL's own prediction h minutes before the "
                "scheduled 15-min window.",
    online_enabled=False,
)


@functools.cache
def feature_store():
    import hopsworks
    project = hopsworks.login(api_key_value=config.env("HOPSWORKS_API_KEY"),
                              project=config.env("HOPSWORKS_PROJECT"))
    return project.get_feature_store()


def arrivals_fg():
    return feature_store().get_or_create_feature_group(**ARRIVALS_FG)


def _arrivals_schema(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["scheduled_time"] = pd.to_datetime(out.scheduled_ts, unit="s", utc=True)
    for c in ["trip_id", "stop_id", "line", "direction_id", "service_date"]:
        out[c] = out[c].astype(str)
    for c in ["stop_sequence", "scheduled_ts", "actual_ts", "feed_delay_s", "delay_s"]:
        out[c] = out[c].astype("int64")
    for c in out.columns:
        if c.startswith("sl_pred_delay_"):
            out[c] = out[c].astype("float64")
    return out


def insert_arrivals(df: pd.DataFrame) -> None:
    """Upsert arrivals. Offline feature groups are Delta tables written directly by the client,
    so only one writer may insert at a time (parallel inserts fail with a commit conflict)."""
    if df.empty:
        log.warning("no arrivals to insert")
        return
    fg = arrivals_fg()
    fg.insert(_arrivals_schema(df), write_options={"wait_for_job": False})
    log.info("inserted %d arrivals into %s v%d", len(df), fg.name, fg.version)


WEATHER_FG = dict(
    name="weather_hourly",
    version=1,
    primary_key=["obs_hour"],
    event_time="obs_time",
    description="Hourly SMHI observations for central Stockholm: temperature and precipitation "
                "(Observatoriekullen), daily snow depth forward-filled, wind (Bromma).",
    online_enabled=False,
)


def weather_fg():
    return feature_store().get_or_create_feature_group(**WEATHER_FG)


def insert_weather(df: pd.DataFrame) -> None:
    if df.empty:
        log.warning("no weather rows to insert")
        return
    out = df.copy()
    out["obs_hour"] = (out.obs_time.astype("int64") // 10**9).astype("int64")
    for c in ["temp_c", "precip_mm", "snow_depth_m", "wind_ms"]:
        out[c] = out[c].astype("float64")
    fg = weather_fg()
    fg.insert(out, write_options={"wait_for_job": False})
    log.info("inserted %d weather hours", len(out))


WINDOWS_FG = dict(
    name="stop_window_delays",
    version=2,
    primary_key=["series_id", "window_ts"],
    partition_key=["service_date"],
    event_time="window_start",
    description="Per stop/line/direction 15-min windows grouped by actual arrival time: mean delay, "
                "counts, SL's own predictions, line-level rolling context and upstream-stop delays.",
    online_enabled=False,
)

STOPS_FG = dict(
    name="stop_static",
    version=1,
    primary_key=["series_id"],
    description="Static attributes per series (line, direction, stop): name, location, distance to "
                "T-Centralen, relative position along the route, transfer-hub flag.",
    online_enabled=False,
)


def windows_fg():
    return feature_store().get_or_create_feature_group(**WINDOWS_FG)


def stops_fg():
    return feature_store().get_or_create_feature_group(**STOPS_FG)


def insert_windows(df: pd.DataFrame) -> None:
    out = df.copy()
    out["window_ts"] = out.window_ts.astype("int64")
    out["window_start"] = pd.to_datetime(out.window_start, utc=True)  # data read back from Hopsworks is tz-naive UTC
    out["service_date"] = out.window_start.dt.tz_convert(config.TZ).dt.date.astype(str)
    windows_fg().insert(out, write_options={"wait_for_job": False})
    log.info("inserted %d windows", len(out))


def insert_stops(df: pd.DataFrame) -> None:
    stops_fg().insert(df, write_options={"wait_for_job": False})
    log.info("inserted %d series attributes", len(df))


def read_arrivals(start: str | None = None, end: str | None = None) -> pd.DataFrame:
    """Read arrivals for service dates in [start, end] (ISO strings)."""
    q = arrivals_fg().select_all()
    if start:
        q = q.filter(arrivals_fg().service_date >= start)
    if end:
        q = q.filter(arrivals_fg().service_date <= end)
    return q.read()


def read_training_data(cache_dir=None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(windows, stops, weather) from the feature store, optionally cached as local parquet."""
    from pathlib import Path
    names = {"windows": windows_fg, "stops": stops_fg, "weather": weather_fg}
    out = {}
    for key, getter in names.items():
        path = Path(cache_dir) / f"{key}.parquet" if cache_dir else None
        if path is not None and path.exists():
            out[key] = pd.read_parquet(path)
            continue
        df = getter().read()
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(path, index=False)
        out[key] = df
    w = out["windows"]
    w["window_start"] = pd.to_datetime(w.window_start, utc=True)
    out["weather"]["obs_time"] = pd.to_datetime(out["weather"].obs_time, utc=True)
    return w, out["stops"], out["weather"]


MONITORING_FG = dict(
    name="monitoring",
    version=1,
    primary_key=["service_date", "lead_min"],
    event_time="day_start",
    description="Daily live-forecast quality: forecasts from the inference pipeline joined with "
                "observed delays from KoDa. MAE of the model and of SL's own prediction, interval "
                "coverage, and mean observed/predicted delay (simple drift signal).",
    online_enabled=False,
)


def monitoring_fg():
    return feature_store().get_or_create_feature_group(**MONITORING_FG)

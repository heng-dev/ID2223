"""Hopsworks feature store access: one place for names, keys and versions."""
import functools
import logging
from pathlib import Path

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

WEATHER_FG = dict(
    name="weather_hourly",
    version=1,
    primary_key=["obs_hour"],
    event_time="obs_time",
    description="Hourly SMHI observations for central Stockholm: temperature and precipitation "
                "(Observatoriekullen), daily snow depth forward-filled, wind (Bromma).",
    online_enabled=False,
)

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


@functools.cache
def feature_store():
    import hopsworks
    project = hopsworks.login(api_key_value=config.env("HOPSWORKS_API_KEY"),
                              project=config.env("HOPSWORKS_PROJECT"))
    return project.get_feature_store()


@functools.cache
def _fg(name: str):
    spec = {"arrivals": ARRIVALS_FG, "weather": WEATHER_FG, "windows": WINDOWS_FG,
            "stops": STOPS_FG, "monitoring": MONITORING_FG}[name]
    return feature_store().get_or_create_feature_group(**spec)


def arrivals_fg():
    return _fg("arrivals")


def weather_fg():
    return _fg("weather")


def windows_fg():
    return _fg("windows")


def stops_fg():
    return _fg("stops")


def monitoring_fg():
    return _fg("monitoring")


def _insert(group: str, df: pd.DataFrame, what: str) -> None:
    """Upsert without waiting for the server-side materialization job. Offline feature groups
    are Delta tables written directly by the client, so only one writer may insert at a time
    (parallel inserts fail with a commit conflict)."""
    if df.empty:
        log.warning("no %s to insert", what)
        return
    fg = _fg(group)
    fg.insert(df, write_options={"wait_for_job": False})
    log.info("inserted %d %s into %s v%d", len(df), what, fg.name, fg.version)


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
    _insert("arrivals", _arrivals_schema(df) if len(df) else df, "arrivals")


def insert_weather(df: pd.DataFrame) -> None:
    out = df.copy()
    if len(out):
        out["obs_hour"] = (out.obs_time.astype("int64") // 10**9).astype("int64")
        for c in ["temp_c", "precip_mm", "snow_depth_m", "wind_ms"]:
            out[c] = out[c].astype("float64")
    _insert("weather", out, "weather hours")


def insert_windows(df: pd.DataFrame) -> None:
    out = df.copy()
    out["window_ts"] = out.window_ts.astype("int64")
    out["window_start"] = pd.to_datetime(out.window_start, utc=True)  # data read back from Hopsworks is tz-naive UTC
    out["service_date"] = out.window_start.dt.tz_convert(config.TZ).dt.date.astype(str)
    _insert("windows", out, "windows")


def insert_stops(df: pd.DataFrame) -> None:
    _insert("stops", df, "series attributes")


def insert_monitoring(df: pd.DataFrame) -> None:
    _insert("monitoring", df, "monitoring rows")


def read_arrivals(start: str | None = None, end: str | None = None) -> pd.DataFrame:
    """Read arrivals for service dates in [start, end] (ISO strings)."""
    fg = arrivals_fg()
    q = fg.select_all()
    if start:
        q = q.filter(fg.service_date >= start)
    if end:
        q = q.filter(fg.service_date <= end)
    return q.read()


def read_training_data(cache_dir=None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(windows, stops, weather) from the feature store, optionally cached as local parquet."""
    out = {}
    for key in ("windows", "stops", "weather"):
        path = Path(cache_dir) / f"{key}.parquet" if cache_dir else None
        if path is not None and path.exists():
            out[key] = pd.read_parquet(path)
            continue
        df = _fg(key).read()
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(path, index=False)
        out[key] = df
    w = out["windows"]
    w["window_start"] = pd.to_datetime(w.window_start, utc=True)
    out["weather"]["obs_time"] = pd.to_datetime(out["weather"].obs_time, utc=True)
    return w, out["stops"], out["weather"]


def read_trip_features(cache_dir=None) -> pd.DataFrame:
    """Trip-level features (processing.trips) for the whole history, computed from the
    arrivals feature group and optionally cached as local parquet."""
    from sl_delay.processing import trips
    path = Path(cache_dir) / "trips.parquet" if cache_dir else None
    if path is not None and path.exists():
        return pd.read_parquet(path)
    cols = ["trip_id", "service_date", "line", "direction_id", "stop_id", "scheduled_ts", "actual_ts", "delay_s"]
    arr = arrivals_fg().select(cols).read()
    log.info("computing trip features from %d arrivals", len(arr))
    tf = trips.from_arrivals(arr)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tf.to_parquet(path, index=False)
    return tf

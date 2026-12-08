"""Hopsworks feature store access: one place for names, keys and versions."""
import functools
import logging

import pandas as pd

from sl_delay import config

log = logging.getLogger(__name__)

ARRIVALS_FG = dict(
    name="sl_arrivals",
    version=1,
    primary_key=["trip_id", "service_date", "stop_sequence"],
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


def insert_arrivals(df: pd.DataFrame, materialize: bool = True) -> None:
    """Upsert arrivals. With materialize=False, rows wait in Hopsworks until materialize_arrivals()
    runs, which lets many parallel backfill jobs share one materialization job."""
    if df.empty:
        log.warning("no arrivals to insert")
        return
    fg = arrivals_fg()
    fg.insert(_arrivals_schema(df), write_options={"start_offline_materialization": materialize,
                                                   "wait_for_job": False})
    log.info("inserted %d arrivals into %s v%d", len(df), fg.name, fg.version)


def materialize_arrivals() -> None:
    fg = arrivals_fg()
    fg.materialization_job.run(await_termination=True)
    log.info("materialization finished for %s", fg.name)

"""Small files in the Hopsworks project's file storage, shared between scheduled jobs.

- trip_map.parquet: trip_id -> line, direction (refreshed daily from the static timetable)
- observations.parquet: rolling buffer of the last few hours of live observed arrivals
- predictions_latest.parquet / predictions_log.parquet: written by the inference pipeline

Feature groups would start a server-side job on every insert; these files are updated every
few minutes, so plain files are much lighter. Long-term history lives in the feature groups.
"""
import logging
import tempfile
from pathlib import Path

import pandas as pd

from sl_delay.store.fs import feature_store

log = logging.getLogger(__name__)

REMOTE_DIR = "Resources/sl_live"
BUFFER_HOURS = 4


def _dataset_api():
    import hopsworks
    feature_store()  # ensures we are logged in
    return hopsworks.get_current_project().get_dataset_api()


def read(name: str) -> pd.DataFrame:
    api = _dataset_api()
    remote = f"{REMOTE_DIR}/{name}"
    if not api.exists(remote):
        return pd.DataFrame()
    with tempfile.TemporaryDirectory() as d:
        local = api.download(remote, d, overwrite=True)
        return pd.read_parquet(local)


def write(name: str, df: pd.DataFrame) -> None:
    api = _dataset_api()
    if not api.exists(REMOTE_DIR):
        api.mkdir(REMOTE_DIR)
    with tempfile.TemporaryDirectory() as d:
        local = Path(d) / name
        df.to_parquet(local, index=False)
        api.upload(str(local), REMOTE_DIR, overwrite=True)
    log.info("wrote %s/%s (%d rows)", REMOTE_DIR, name, len(df))


def merge_observations(buffer: pd.DataFrame, new: pd.DataFrame, now_ts: int) -> pd.DataFrame:
    """Add new observations; a later poll overrides an earlier value for the same trip and stop."""
    df = pd.concat([buffer, new], ignore_index=True) if len(buffer) else new
    df = df.sort_values("poll_ts").drop_duplicates(["trip_id", "start_date", "stop_sequence"], keep="last")
    return df[df.actual_ts >= now_ts - BUFFER_HOURS * 3600].reset_index(drop=True)

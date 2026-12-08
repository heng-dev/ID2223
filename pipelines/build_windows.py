"""Build 15-min window features from arrivals and write them to Hopsworks.

    python pipelines/build_windows.py                         # full history from Hopsworks
    python pipelines/build_windows.py --start 2026-12-07      # incremental (re-uses 1 day of context)
    python pipelines/build_windows.py --local data/arrivals   # from local parquet files, no upload
"""
import argparse
import logging
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sl_delay import config  # noqa: E402
from sl_delay.processing import windows  # noqa: E402
from sl_delay.sources import gtfs_static, koda  # noqa: E402

log = logging.getLogger("build_windows")


def stop_attributes(w: pd.DataFrame, static_day: date) -> pd.DataFrame:
    static = gtfs_static.load(koda.fetch_static(static_day))
    s = windows.stop_position(w).merge(static.stops, on="stop_id", how="left")
    lines_per_name = s.groupby("stop_name").line.nunique()
    s["is_hub"] = s.stop_name.map(lines_per_name).fillna(1).ge(2).astype("int64")
    return s


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=date.fromisoformat, help="first service date to (re)build")
    ap.add_argument("--end", type=date.fromisoformat)
    ap.add_argument("--local", type=Path, help="folder of arrivals-*.parquet; skip Hopsworks")
    a = ap.parse_args()

    if a.local:
        arr = pd.concat(pd.read_parquet(p) for p in sorted(a.local.glob("arrivals-*.parquet")))
    else:
        from sl_delay.store import fs
        # One extra day of context so rolling and upstream features at the start are complete.
        start = (a.start - timedelta(days=1)).isoformat() if a.start else None
        arr = fs.read_arrivals(start, a.end.isoformat() if a.end else None)
    log.info("read %d arrivals", len(arr))

    w = windows.build(arr)
    if a.start:
        w = w[w.window_start >= pd.Timestamp(a.start, tz=config.TZ)]
    log.info("built %d windows for %d series", len(w), w.series_id.nunique())

    if a.local:
        out = config.DATA_DIR / "windows.parquet"
        w.to_parquet(out, index=False)
        log.info("wrote %s", out)
    else:
        fs.insert_windows(w)
        if not a.start:  # full rebuild: refresh static attributes too
            fs.insert_stops(stop_attributes(w, config.HISTORY_END))

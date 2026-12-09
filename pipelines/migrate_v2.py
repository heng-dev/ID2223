"""One-off migration of sl_arrivals and stop_window_delays to day-partitioned version 2.

Reads version 1 (which reads fine), replaces the days given as corrected parquet files, and
writes version 2 in single inserts into fresh tables (no merge needed).

    python pipelines/migrate_v2.py data/rerun          # folder with arrivals-*.parquet to swap in
"""
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sl_delay.processing import windows  # noqa: E402
from sl_delay.store import fs  # noqa: E402

log = logging.getLogger("migrate_v2")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    store = fs.feature_store()
    old = store.get_feature_group("sl_arrivals", version=1).read()
    log.info("v1 arrivals: %d rows, %d days", len(old), old.service_date.nunique())

    fixed = pd.concat([pd.read_parquet(p) for p in sorted(Path(sys.argv[1]).rglob("arrivals-*.parquet"))],
                      ignore_index=True)
    days = sorted(fixed.service_date.unique())
    log.info("replacing %s with %d corrected rows", days, len(fixed))
    keep = old[~old.service_date.isin(days)][fixed.columns.tolist()]
    arr = pd.concat([keep, fixed], ignore_index=True)
    per_day = arr.groupby("service_date").size()
    log.info("v2 arrivals: %d rows, %d days (min %d, median %d per day)", len(arr), len(per_day),
             per_day.min(), per_day.median())

    fs.insert_arrivals(arr)
    w = windows.build(arr)
    log.info("built %d windows for %d series", len(w), w.series_id.nunique())
    fs.insert_windows(w)
    log.info("migration done")

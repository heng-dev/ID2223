"""Load backfilled days (parquet files from the parallel jobs) into Hopsworks in single writes,
then build the window features from them.

    python pipelines/load_backfill.py data/arrivals

Stop attributes (position along the route, hub flag) need the whole history, so they are
refreshed once after the last batch (build_windows.py --stops-only).
"""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_windows import read_arrivals_dir
from sl_delay.processing import windows
from sl_delay.store import fs

log = logging.getLogger("load_backfill")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    arr = read_arrivals_dir(Path(sys.argv[1]))
    per_day = arr.groupby("service_date").size()
    log.info("%d days, %d arrivals; per day min %d / median %d / max %d",
             len(per_day), len(arr), per_day.min(), per_day.median(), per_day.max())
    low = per_day[per_day < 0.5 * per_day.median()]
    if len(low):
        log.warning("days with unusually few arrivals (possible feed outages): %s", low.to_dict())

    fs.insert_arrivals(arr)
    w = windows.build(arr)
    log.info("built %d windows for %d series", len(w), w.series_id.nunique())
    fs.insert_windows(w)
    log.info("loaded days %s .. %s", per_day.index.min(), per_day.index.max())

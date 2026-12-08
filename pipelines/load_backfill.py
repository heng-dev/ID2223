"""Load backfilled days (parquet files from the parallel jobs) into Hopsworks in single writes,
then build the window features and stop attributes from them.

    python pipelines/load_backfill.py data/arrivals
"""
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_windows import stop_attributes  # noqa: E402
from sl_delay import config  # noqa: E402
from sl_delay.processing import windows  # noqa: E402
from sl_delay.store import fs  # noqa: E402

log = logging.getLogger("load_backfill")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    files = sorted(Path(sys.argv[1]).rglob("arrivals-*.parquet"))
    days = [p.stem.removeprefix("arrivals-") for p in files]
    arr = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
    per_day = arr.groupby("service_date").size()
    log.info("%d days, %d arrivals; per day min %d / median %d / max %d",
             len(files), len(arr), per_day.min(), per_day.median(), per_day.max())
    low = per_day[per_day < 0.5 * per_day.median()]
    if len(low):
        log.warning("days with unusually few arrivals (possible feed outages): %s", low.to_dict())

    fs.insert_arrivals(arr)
    w = windows.build(arr)
    log.info("built %d windows for %d series", len(w), w.series_id.nunique())
    fs.insert_windows(w)
    if len(files) >= 30:  # stop attributes come from the whole history; skip for partial re-runs
        fs.insert_stops(stop_attributes(w, config.HISTORY_END))
    log.info("loaded days %s .. %s", days[0], days[-1])

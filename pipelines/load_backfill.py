"""Load backfilled days (parquet files from the parallel jobs) into Hopsworks in single writes,
then build the window features from them.

    python pipelines/load_backfill.py data/arrivals            # one batch of days
    python pipelines/load_backfill.py data/arrivals --stops    # also refresh stop attributes

Stop attributes (position along the route, hub flag) should come from the whole history, so
with batched backfills they are refreshed once at the end (build_windows.py --stops-only).
"""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_windows import read_arrivals_dir, stop_attributes  # noqa: E402
from sl_delay import config  # noqa: E402
from sl_delay.processing import windows  # noqa: E402
from sl_delay.store import fs  # noqa: E402

log = logging.getLogger("load_backfill")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    arr = read_arrivals_dir(Path(sys.argv[1]))
    with_stops = "--stops" in sys.argv[2:]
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
    if with_stops:
        fs.insert_stops(stop_attributes(w, config.HISTORY_END))
    log.info("loaded days %s .. %s", per_day.index.min(), per_day.index.max())

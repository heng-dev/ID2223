"""Poll SL's live feed once and add newly observed arrivals to the rolling live buffer.

    python pipelines/live_poll.py
"""
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sl_delay.sources import gtfs_rt  # noqa: E402
from sl_delay.store import live  # noqa: E402

log = logging.getLogger("live_poll")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    trip_map = live.read("trip_map.parquet")
    if trip_map.empty:
        raise SystemExit("trip_map.parquet missing: run pipelines/daily_ingest.py first")
    msg = gtfs_rt.fetch()
    obs = gtfs_rt.observed_arrivals(msg, trip_map)
    lag = time.time() - msg.header.timestamp
    log.info("feed age %.0fs, %d observed arrivals on our lines", lag, len(obs))
    buffer = live.read("observations.parquet")
    merged = live.merge_observations(buffer, obs, now_ts=msg.header.timestamp)
    log.info("buffer: %d -> %d rows", len(buffer), len(merged))
    live.write("observations.parquet", merged)

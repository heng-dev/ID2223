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


def poll():
    """Fetch the feed, add its observed arrivals to the live buffer and save it.

    Returns (feed message, trip map, updated buffer)."""
    trip_map = live.read("trip_map.parquet")
    if trip_map.empty:
        raise SystemExit("trip_map.parquet missing: run pipelines/daily_ingest.py first")
    msg = gtfs_rt.fetch()
    obs = gtfs_rt.observed_arrivals(msg, trip_map)
    log.info("feed age %.0fs, %d observed arrivals on our lines", time.time() - msg.header.timestamp, len(obs))
    buffer = live.read("observations.parquet")
    merged = live.merge_observations(buffer, obs, now_ts=msg.header.timestamp)
    log.info("buffer: %d -> %d rows", len(buffer), len(merged))
    live.write("observations.parquet", merged)
    return msg, trip_map, merged


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    poll()

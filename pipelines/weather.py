"""Fetch SMHI hourly weather and upsert it into Hopsworks.

    python pipelines/weather.py --period latest-months   # backfill (about the last 4 months)
    python pipelines/weather.py --period latest-day      # daily update
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sl_delay.sources import smhi  # noqa: E402
from sl_delay.store import fs  # noqa: E402

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="latest-day", choices=["latest-hour", "latest-day", "latest-months"])
    a = ap.parse_args()
    df = smhi.hourly(a.period)
    logging.info("fetched %d hours (%s to %s)", len(df), df.obs_time.min(), df.obs_time.max())
    fs.insert_weather(df)

"""Build 15-min window features from arrivals and write them to Hopsworks.

    python pipelines/build_windows.py                         # full history from Hopsworks
    python pipelines/build_windows.py --start 2026-12-07      # incremental (re-uses 1 day of context)
    python pipelines/build_windows.py --local data/arrivals   # from local parquet files, no upload
    python pipelines/build_windows.py --stops-only            # refresh stop attributes only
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


def read_arrivals_dir(folder: Path) -> pd.DataFrame:
    """All arrivals-*.parquet files under a folder (backfill output), as one frame."""
    files = sorted(Path(folder).rglob("arrivals-*.parquet"))
    if not files:
        raise SystemExit(f"no arrivals-*.parquet files under {folder}")
    return pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)


def stop_attributes(w: pd.DataFrame, static_day: date) -> pd.DataFrame:
    """Stop name, coordinates, distance to T-Centralen and hub flag per series.

    Stops are looked up in the timetable of static_day first. Stops served only earlier in
    the period (temporary or renumbered stop points) are missing there, so those are looked
    up in timetables going back in 2-week steps to HISTORY_START."""
    pos = windows.stop_position(w)
    found, day = [], static_day
    while True:
        stops = gtfs_static.load(koda.fetch_static(day)).stops
        found.append(stops[~stops.stop_id.isin(pd.concat(found).stop_id if found else [])])
        missing = set(pos.stop_id) - set(pd.concat(found).stop_id)
        if not missing or day <= config.HISTORY_START:
            break
        log.info("%d stops not in the %s timetable, trying earlier", len(missing), day)
        day = max(day - timedelta(days=14), config.HISTORY_START)
    if missing:
        log.warning("no timetable has stops %s", sorted(missing))
    s = pos.merge(pd.concat(found, ignore_index=True), on="stop_id", how="left")
    lines_per_name = s.groupby("stop_name").line.nunique()
    s["is_hub"] = s.stop_name.map(lines_per_name).fillna(1).ge(2).astype("int64")
    return s


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=date.fromisoformat, help="first service date to (re)build")
    ap.add_argument("--end", type=date.fromisoformat)
    ap.add_argument("--local", type=Path, help="folder of arrivals-*.parquet; skip Hopsworks")
    ap.add_argument("--stops-only", action="store_true",
                    help="only refresh stop attributes from the stored windows (after a batched backfill)")
    a = ap.parse_args()

    if a.stops_only:
        from sl_delay.store import fs
        cols = ["series_id", "line", "direction_id", "stop_id", "stop_sequence"]
        w = fs.windows_fg().select(cols).read()
        log.info("read %d windows for %d series", len(w), w.series_id.nunique())
        fs.insert_stops(stop_attributes(w, config.HISTORY_END))
        raise SystemExit(0)

    if a.local:
        arr = read_arrivals_dir(a.local)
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

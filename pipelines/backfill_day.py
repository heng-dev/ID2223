"""Process one day of KoDa history into labelled stop arrivals.

    python pipelines/backfill_day.py --date 2026-11-18 --local   # write parquet only
    python pipelines/backfill_day.py --date 2026-11-18            # also upload to Hopsworks
"""
import argparse
import logging
import shutil
import sys
import time
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sl_delay import config  # noqa: E402
from sl_delay.processing.labels import extract_labels  # noqa: E402
from sl_delay.sources import gtfs_static, koda  # noqa: E402

log = logging.getLogger("backfill_day")
MIN_LINE_COVERAGE = 0.5   # normal days label about 95% of scheduled stop arrivals


def drop_unreported_lines(labels, static_zip, static, day: date):
    """Drop lines the feed barely reported that day (observed < MIN_LINE_COVERAGE of the
    timetable). Otherwise their empty windows would look like real quiet periods."""
    if labels.empty:
        return labels
    coverage = (labels.groupby("line").size() / gtfs_static.scheduled_per_line(static_zip, static, day)).fillna(0)
    low = coverage[coverage < MIN_LINE_COVERAGE]
    if len(low):
        log.warning("%s: dropping lines with low feed coverage: %s", day, low.round(2).to_dict())
    log.info("coverage per line: %s", coverage.round(2).to_dict())
    return labels[~labels.line.isin(low.index)].reset_index(drop=True)


def run(day: date, local: bool, keep_raw: bool) -> Path:
    t0 = time.time()
    static_zip = koda.fetch_static(day)
    archive = koda.fetch_trip_updates(day)
    log.info("downloaded in %.0fs (%.0f MB)", time.time() - t0, archive.stat().st_size / 1e6)

    t1 = time.time()
    raw_dir = config.DATA_DIR / "raw" / "koda" / day.isoformat()
    snapshots = koda.extract(archive, raw_dir)
    log.info("extracted %d snapshots in %.0fs", len(snapshots), time.time() - t1)

    t2 = time.time()
    static = gtfs_static.load(static_zip)
    labels = drop_unreported_lines(extract_labels(snapshots, static, day), static_zip, static, day)
    log.info("labelled %d arrivals in %.0fs", len(labels), time.time() - t2)

    out = config.DATA_DIR / "arrivals" / f"arrivals-{day.isoformat()}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    labels.to_parquet(out, index=False)

    if not keep_raw:
        shutil.rmtree(raw_dir, ignore_errors=True)

    if not local:
        from sl_delay.store import fs
        fs.insert_arrivals(labels)
    log.info("done %s in %.0fs total", day, time.time() - t0)
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True, type=date.fromisoformat)
    ap.add_argument("--local", action="store_true", help="skip the Hopsworks upload")
    ap.add_argument("--keep-raw", action="store_true", help="keep extracted snapshots")
    a = ap.parse_args()
    run(a.date, a.local, a.keep_raw)

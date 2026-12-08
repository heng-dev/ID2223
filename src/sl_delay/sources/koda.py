"""Trafiklab KoDa: historical GTFS static and GTFS-Realtime archives, per operator and day."""
import logging
import time
from datetime import date
from pathlib import Path

import py7zr
import requests

from sl_delay import config

log = logging.getLogger(__name__)


def _download(url: str, params: dict, dest: Path, max_wait_s: int = 3 * 3600) -> Path:
    """Download a KoDa archive. KoDa answers 202 while it prepares an archive; poll until 200."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    waited, delay = 0, 30
    while True:
        try:
            with requests.get(url, params=params, stream=True, timeout=600) as r:
                if r.status_code == 202:
                    log.info("KoDa preparing %s, waiting %ss", dest.name, delay)
                elif r.status_code == 200:
                    tmp = dest.with_suffix(dest.suffix + ".part")
                    with open(tmp, "wb") as f:
                        for chunk in r.iter_content(1 << 20):
                            f.write(chunk)
                    tmp.rename(dest)
                    return dest
                elif r.status_code in (429, 500, 502, 503, 504):
                    log.warning("KoDa HTTP %s for %s, retrying", r.status_code, dest.name)
                else:
                    raise RuntimeError(f"KoDa HTTP {r.status_code}: {r.text[:300]}")
        except (requests.ConnectionError, requests.Timeout) as e:
            log.warning("KoDa connection problem (%s), retrying", e)
        if waited >= max_wait_s:
            raise TimeoutError(f"KoDa archive {dest.name} not ready after {waited}s")
        time.sleep(delay)
        waited += delay
        delay = min(delay * 2, 300)


def fetch_static(day: date, dest_dir: Path | None = None) -> Path:
    dest_dir = dest_dir or config.DATA_DIR / "raw" / "static"
    dest = dest_dir / f"{config.OPERATOR}-{day.isoformat()}.zip"
    if dest.exists():
        return dest
    return _download(f"{config.KODA_BASE}/gtfs-static/{config.OPERATOR}",
                     {"date": day.isoformat(), "key": config.env("KODA_KEY")}, dest)


def fetch_trip_updates(day: date, dest_dir: Path | None = None) -> Path:
    dest_dir = dest_dir or config.DATA_DIR / "raw" / "koda"
    dest = dest_dir / f"{config.OPERATOR}-TripUpdates-{day.isoformat()}.7z"
    if dest.exists():
        return dest
    return _download(f"{config.KODA_BASE}/gtfs-rt/{config.OPERATOR}/TripUpdates",
                     {"date": day.isoformat(), "key": config.env("KODA_KEY")}, dest)


def extract(archive: Path, dest_dir: Path) -> list[Path]:
    """Extract a KoDa .7z archive; return its snapshot files sorted by time (names are ISO timestamps)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    with py7zr.SevenZipFile(archive) as z:
        z.extractall(dest_dir)
    return sorted(dest_dir.rglob("*.pb"), key=lambda p: p.name)

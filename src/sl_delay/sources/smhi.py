"""SMHI open data meteorological observations (no API key needed).

Each variable has a list of stations in priority order (config.SMHI_SERIES); gaps in the first
station are filled from the next. Recent data comes from the JSON API ('latest-day',
'latest-months' = about the last 4 months); older data from the quality-controlled CSV archive
('corrected-archive', everything except the last ~3 months).
"""
import io
import logging

import pandas as pd
import requests

from sl_delay import config

log = logging.getLogger(__name__)

BASE = "https://opendata-download-metobs.smhi.se/api/version/1.0"


def _recent(param: int, station: int, period: str) -> pd.Series:
    r = requests.get(f"{BASE}/parameter/{param}/station/{station}/period/{period}/data.json", timeout=120)
    if r.status_code == 404:
        return pd.Series(dtype="float64")
    r.raise_for_status()
    values = r.json().get("value") or []
    if not values:
        return pd.Series(dtype="float64")
    df = pd.DataFrame(values)
    idx = pd.to_datetime(df["date"], unit="ms", utc=True)
    return pd.Series(pd.to_numeric(df["value"], errors="coerce").to_numpy(), index=idx).sort_index()


def _archive(param: int, station: int) -> pd.Series:
    """The station's full corrected archive. The CSV has a metadata header; data rows start
    after the line beginning with 'Datum;' and hold date;time (UTC);value;quality."""
    r = requests.get(f"{BASE}/parameter/{param}/station/{station}/period/corrected-archive/data.csv", timeout=300)
    if r.status_code == 404:
        return pd.Series(dtype="float64")
    r.raise_for_status()
    text = r.content.decode("utf-8-sig")
    start = text.find("\nDatum;")
    if start < 0:
        return pd.Series(dtype="float64")
    df = pd.read_csv(io.StringIO(text[start + 1:]), sep=";", usecols=[0, 1, 2], header=0,
                     names=["date", "time", "value"], dtype=str)
    idx = pd.to_datetime(df.date + " " + df.time, utc=True, errors="coerce")
    s = pd.Series(pd.to_numeric(df.value, errors="coerce").to_numpy(), index=idx)
    return s[s.index.notna()].sort_index()


def _station_series(param: int, station: int, period: str, archive: bool) -> pd.Series:
    parts = [_archive(param, station)] if archive else []
    parts.append(_recent(param, station, period))
    s = pd.concat([p for p in parts if len(p)]) if any(len(p) for p in parts) else pd.Series(dtype="float64")
    return s[~s.index.duplicated(keep="last")].sort_index()


def hourly(period: str = "latest-months", archive: bool = False) -> pd.DataFrame:
    """One row per UTC hour: temp_c, precip_mm, snow_depth_m, wind_ms.

    period: 'latest-hour', 'latest-day' or 'latest-months'. archive=True adds the full
    corrected archive (needed for anything older than about 4 months)."""
    cols = {}
    for name, (param, stations) in config.SMHI_SERIES.items():
        merged = None
        for station in stations:
            s = _station_series(param, station, period, archive)
            if s.empty:
                continue
            # Snow depth is one reading a day (at different hours per station): merge per day.
            freq = "1D" if name == "snow_depth_m" else "1h"
            s = s.resample(freq).sum(min_count=1) if name == "precip_mm" else s.resample(freq).mean()
            merged = s if merged is None else merged.combine_first(s)
        cols[name] = merged if merged is not None else pd.Series(dtype="float64")
    snow = cols.pop("snow_depth_m")
    df = pd.DataFrame(cols)
    if df.empty:
        return df
    df = df.reindex(pd.date_range(df.index.min(), df.index.max(), freq="1h", tz="UTC"))
    # The daily value applies to the whole day (and the next, if a reading is missing).
    df["snow_depth_m"] = (snow.reindex(df.index.union(snow.index)).ffill(limit=47).reindex(df.index)
                          if len(snow) else float("nan"))
    df = df[["temp_c", "precip_mm", "snow_depth_m", "wind_ms"]].copy()
    df[["temp_c", "wind_ms"]] = df[["temp_c", "wind_ms"]].interpolate(limit=3)
    df["precip_mm"] = df.precip_mm.fillna(0.0)
    df.index.name = "obs_time"
    return df.reset_index()

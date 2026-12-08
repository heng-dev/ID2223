"""SMHI open data meteorological observations (no API key needed)."""
import logging

import pandas as pd
import requests

from sl_delay import config

log = logging.getLogger(__name__)

BASE = "https://opendata-download-metobs.smhi.se/api/version/1.0"


def _series(param: int, station: int, period: str) -> pd.Series:
    """period: 'latest-hour', 'latest-day' or 'latest-months' (about the last 4 months)."""
    r = requests.get(f"{BASE}/parameter/{param}/station/{station}/period/{period}/data.json", timeout=120)
    r.raise_for_status()
    values = r.json().get("value") or []
    if not values:
        return pd.Series(dtype="float64")
    df = pd.DataFrame(values)
    idx = pd.to_datetime(df["date"], unit="ms", utc=True)
    return pd.Series(pd.to_numeric(df["value"], errors="coerce").to_numpy(), index=idx).sort_index()


def hourly(period: str = "latest-months") -> pd.DataFrame:
    """One row per UTC hour: temp_c, precip_mm, snow_depth_m, wind_ms."""
    cols = {}
    for name, (param, station) in config.SMHI_SERIES.items():
        s = _series(param, station, period)
        s = s[~s.index.duplicated(keep="last")]
        cols[name] = s.resample("1h").mean() if name != "precip_mm" else s.resample("1h").sum(min_count=1)
    df = pd.DataFrame(cols)
    if df.empty:
        return df
    df = df.reindex(pd.date_range(df.index.min(), df.index.max(), freq="1h", tz="UTC"))
    df["snow_depth_m"] = df.snow_depth_m.ffill()        # daily value applies to the whole day
    df[["temp_c", "wind_ms"]] = df[["temp_c", "wind_ms"]].interpolate(limit=3)
    df["precip_mm"] = df.precip_mm.fillna(0.0)
    df.index.name = "obs_time"
    return df.reset_index()

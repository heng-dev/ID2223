"""Model features, shared by training and inference (same code path = no training/serving skew).

Forecast origin t0 is a window boundary. For lead L minutes the target is the window starting at
t0 + L, so the latest fully observed window is the one ending at t0, i.e. (L / window) + 1
windows before the target window.
"""
import numpy as np
import pandas as pd

from sl_delay import config

WIN = config.WINDOW_MINUTES
WIN_S = config.WINDOW_S

STATIC_CAT = ["line", "direction_id", "series_id"]
STATIC_REAL = ["route_position", "dist_tcentralen_km", "is_hub"]
KNOWN_REAL = ["hour_sin", "hour_cos", "dow", "is_weekend", "is_holiday", "is_school_break", "is_rush", "n_scheduled"]
OBSERVED_REAL = ["mean_delay_s", "n_arrivals", "line_delay_s", "line_delay_mean_30m", "line_delay_mean_60m",
                 "line_delay_std_15m", "upstream1_delay_s", "upstream2_delay_s", "upstream3_delay_s",
                 "temp_c", "precip_mm", "wind_ms", "snow_depth_m"]
TARGET = "mean_delay_s"


def calendar(df: pd.DataFrame, col: str = "window_start") -> pd.DataFrame:
    t = df[col].dt.tz_convert(config.TZ)
    minutes = t.dt.hour * 60 + t.dt.minute
    out = df.copy()
    out["hour_sin"] = np.sin(2 * np.pi * minutes / 1440)
    out["hour_cos"] = np.cos(2 * np.pi * minutes / 1440)
    out["dow"] = t.dt.dayofweek
    out["is_weekend"] = (out.dow >= 5).astype("int64")
    days = t.dt.date
    out["is_holiday"] = days.isin(config.HOLIDAYS).astype("int64")
    breaks = {d: config.is_school_break(d) for d in days.unique()}
    out["is_school_break"] = days.map(breaks).astype("int64")
    weekday = (out.is_weekend == 0) & (out.is_holiday == 0)
    rush = ((minutes >= 450) & (minutes < 570)) | ((minutes >= 960) & (minutes < 1110))  # 07:30-09:30, 16:00-18:30
    out["is_rush"] = (weekday & rush).astype("int64")
    return out


def add_weather(df: pd.DataFrame, weather: pd.DataFrame, col: str = "window_start") -> pd.DataFrame:
    """Join the latest hourly observation at or before each window's start."""
    w = weather[["obs_time", "temp_c", "precip_mm", "wind_ms", "snow_depth_m"]].sort_values("obs_time")
    w = w.assign(obs_time=pd.to_datetime(w.obs_time, utc=True).astype("datetime64[ns, UTC]"))
    left = df.assign(_t=pd.to_datetime(df[col], utc=True).astype("datetime64[ns, UTC]")).sort_values("_t")
    out = pd.merge_asof(left, w, left_on="_t", right_on="obs_time", direction="backward")
    return out.drop(columns=["_t", "obs_time"]).sort_index()


def grid(w: pd.DataFrame) -> pd.DataFrame:
    """Regular per-series time grid; windows without arrivals get NaN observations.

    The scheduled count is known in advance, so it is 0 rather than NaN when missing."""
    start, end = w.window_ts.min(), w.window_ts.max()
    times = np.arange(start, end + WIN_S, WIN_S)
    idx = pd.MultiIndex.from_product([np.sort(w.series_id.unique()), times], names=["series_id", "window_ts"])
    g = w.set_index(["series_id", "window_ts"]).reindex(idx).reset_index()
    g["window_start"] = pd.to_datetime(g.window_ts, unit="s", utc=True)
    g["n_scheduled"] = g.n_scheduled.fillna(0)
    g["n_arrivals"] = g.n_arrivals.fillna(0)
    return g


def prepare(w: pd.DataFrame, stops: pd.DataFrame, weather: pd.DataFrame,
            trip: pd.DataFrame | None = None) -> pd.DataFrame:
    """Windows -> full grid with calendar, weather, static attributes and (optionally) the
    trip-level features from processing.trips, keyed by the window they describe."""
    g = grid(w.drop(columns=["line", "direction_id", "stop_id"], errors="ignore"))
    g = g.merge(stops[["series_id", "line", "direction_id", "stop_id"] + STATIC_REAL], on="series_id", how="left")
    if trip is not None:
        g = g.merge(trip, on=["series_id", "window_ts"], how="left")
    g = calendar(g)
    g = add_weather(g, weather)
    return g.sort_values(["series_id", "window_ts"]).reset_index(drop=True)


def tabular(g: pd.DataFrame, lead_min: int, n_lags: int = 4) -> pd.DataFrame:
    """One row per (series, target window) for a direct model at the given lead time.

    Observed features come from windows ending at or before the forecast origin; calendar and
    scheduled counts describe the target window (known in advance)."""
    off = lead_min // WIN + 1
    by = g.groupby("series_id", sort=False)
    out = g[["series_id", "window_ts", "window_start", TARGET, "n_arrivals", f"sl_pred_delay_{lead_min}"]
            + KNOWN_REAL + STATIC_REAL + ["line", "direction_id"]].copy()
    for k in range(n_lags):
        out[f"delay_lag{k}"] = by[TARGET].shift(off + k)
    out["arrivals_lag0"] = by["n_arrivals"].shift(off)
    for c in OBSERVED_REAL:
        if c not in (TARGET, "n_arrivals"):
            out[f"{c}_lag0"] = by[c].shift(off)
    # Delay persists: last known delay at this stop, however old (within 2 hours).
    last = by[TARGET].transform(lambda s: s.shift(off).ffill(limit=8))
    out["delay_last_known"] = last
    # Trip-level features of the target window as known at the origin (processing.trips).
    for c in ("trip_delay", "trip_seen", "trip_age"):
        if f"{c}_{lead_min}" in g:
            out[c] = g[f"{c}_{lead_min}"].to_numpy()
    out = out.rename(columns={f"sl_pred_delay_{lead_min}": "sl_pred_delay"})
    for c in ["line", "direction_id", "series_id"]:
        out[c] = out[c].astype("category")
    return out


def feature_columns(tab: pd.DataFrame) -> list[str]:
    drop = {"window_ts", "window_start", TARGET, "n_arrivals"}
    return [c for c in tab.columns if c not in drop]

"""Trip-level features: how late are the buses that are on their way to a stop?

For a stop series and a target window W (by scheduled arrival time), and a forecast lead L
(origin t0 = W - L), each bus scheduled to arrive at the stop in W is looked up at the last
stop it actually passed at or before t0. Its delay there is the best guess of its delay at
our stop: delays propagate along a route.

Per (series_id, window_ts = W) and lead L:
  trip_delay_<L> : mean of those last-known delays (NaN if no bus has been seen yet)
  trip_seen_<L>  : share of the scheduled buses that have been seen (0..1)
  trip_age_<L>   : mean age of the observations in seconds (stale ones say less)

Only observations with actual time <= t0 are used, so the features are known at the origin.
The same function serves training (history from the arrivals feature group) and inference
(live buffer of observations plus the timetable).
"""
import pandas as pd

from sl_delay import config
from sl_delay.processing.windows import series_id

WIN_S = config.WINDOW_S


def trip_features(targets: pd.DataFrame, observations: pd.DataFrame, leads=config.HORIZONS_MIN) -> pd.DataFrame:
    """targets: scheduled stop arrivals (trip_id, start_date, line, direction_id, stop_id,
    scheduled_ts); observations: observed arrivals (trip_id, start_date, actual_ts, delay_s).
    start_date identifies the trip's service day (trip ids repeat across days)."""
    t = targets[["trip_id", "start_date", "line", "direction_id", "stop_id", "scheduled_ts"]].copy()
    t["series_id"] = series_id(t.line, t.direction_id, t.stop_id)
    t["window_ts"] = t.scheduled_ts // WIN_S * WIN_S
    obs = (observations[["trip_id", "start_date", "actual_ts", "delay_s"]]
           .dropna().astype({"actual_ts": "int64"}).sort_values("actual_ts"))
    out = None
    for lead in leads:
        q = t[["trip_id", "start_date", "series_id", "window_ts"]].copy()
        q["t0"] = (q.window_ts - lead * 60).astype("int64")
        m = pd.merge_asof(q.sort_values("t0"), obs, left_on="t0", right_on="actual_ts",
                          by=["trip_id", "start_date"], direction="backward")
        m["age"] = m.t0 - m.actual_ts
        m["seen"] = m.delay_s.notna().astype("float64")
        f = m.groupby(["series_id", "window_ts"]).agg(
            **{f"trip_delay_{lead}": ("delay_s", "mean"),
               f"trip_seen_{lead}": ("seen", "mean"),
               f"trip_age_{lead}": ("age", "mean")})
        out = f if out is None else out.join(f, how="outer")
    return out.reset_index().astype({c: "float64" for c in out.columns})


def from_arrivals(arrivals: pd.DataFrame, leads=config.HORIZONS_MIN) -> pd.DataFrame:
    """Training: targets and observations both come from the observed arrivals history."""
    a = arrivals.rename(columns={"service_date": "start_date"})
    a["start_date"] = a.start_date.astype(str)
    return trip_features(a, a, leads)


def columns(lead: int) -> list[str]:
    return [f"trip_delay_{lead}", f"trip_seen_{lead}", f"trip_age_{lead}"]


def empty(leads=config.HORIZONS_MIN) -> pd.DataFrame:
    cols = ["series_id", "window_ts"] + [c for lead in leads for c in columns(lead)]
    return pd.DataFrame({c: pd.Series(dtype="float64") for c in cols}).astype({"series_id": str, "window_ts": "int64"})


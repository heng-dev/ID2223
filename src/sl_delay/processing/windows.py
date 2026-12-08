"""Aggregate stop arrivals into regular per-series time windows.

A series is one stop on one line in one direction. Arrivals are grouped by the window in which
the bus *actually* arrived, so a window's value is fully known when the window ends. This keeps
the model's input history free of future information.

Forecast setup: at origin t0 (a window boundary), the model sees windows ending at or before t0
and predicts the windows starting HORIZONS_MIN after t0 (15 -> window [t0+15, t0+30), etc.).
"""
import pandas as pd

from sl_delay import config

WIN_S = config.WINDOW_MINUTES * 60


def series_id(line, direction, stop_id) -> pd.Series:
    return line.astype(str) + "_" + direction.astype(str) + "_" + stop_id.astype(str)


def aggregate(arrivals: pd.DataFrame) -> pd.DataFrame:
    """Arrivals -> one row per (series, window) with at least one arrival."""
    a = arrivals.copy()
    a["series_id"] = series_id(a.line, a.direction_id, a.stop_id)
    a["window_ts"] = a.actual_ts // WIN_S * WIN_S
    sl_cols = [c for c in a.columns if c.startswith("sl_pred_delay_")]
    agg = {"delay_s": ["mean", "count", "max"], "stop_sequence": "median", **{c: "mean" for c in sl_cols}}
    w = a.groupby(["series_id", "line", "direction_id", "stop_id", "window_ts"]).agg(agg)
    w.columns = ["mean_delay_s", "n_arrivals", "max_delay_s", "stop_sequence"] + sl_cols
    w = w.reset_index()

    # Buses *scheduled* in the window (known in advance from the timetable).
    a["sched_window_ts"] = a.scheduled_ts // WIN_S * WIN_S
    sched = a.groupby(["series_id", "sched_window_ts"]).size().rename("n_scheduled")
    w = w.merge(sched, left_on=["series_id", "window_ts"], right_index=True, how="left")
    w["n_scheduled"] = w.n_scheduled.fillna(0).astype("int64")

    w["window_start"] = pd.to_datetime(w.window_ts, unit="s", utc=True)
    w["n_arrivals"] = w.n_arrivals.astype("int64")
    w["max_delay_s"] = w.max_delay_s.astype("float64")
    w["stop_sequence"] = w.stop_sequence.astype("float64")
    return w.sort_values(["series_id", "window_ts"]).reset_index(drop=True)


def add_line_context(w: pd.DataFrame) -> pd.DataFrame:
    """Line-level (line + direction) delay per window, plus rolling mean/std over the past 30 and
    60 minutes (time-based, so windows without arrivals do not stretch the span). The 15-minute
    spread is the spread across the line's stops within the window."""
    ld = (w.assign(wsum=w.mean_delay_s * w.n_arrivals)
            .groupby(["line", "direction_id", "window_ts"])
            .agg(wsum=("wsum", "sum"), n=("n_arrivals", "sum"), line_delay_std_15m=("mean_delay_s", "std")))
    ld["line_delay_s"] = ld.wsum / ld.n
    ld = ld.reset_index().sort_values(["line", "direction_id", "window_ts"])
    ld["t"] = pd.to_datetime(ld.window_ts, unit="s")
    parts = []
    for _, grp in ld.groupby(["line", "direction_id"], sort=False):
        s = grp.set_index("t").line_delay_s
        grp = grp.copy()
        for mins in (30, 60):
            r = s.rolling(f"{mins}min", closed="right")
            grp[f"line_delay_mean_{mins}m"] = r.mean().to_numpy()
            grp[f"line_delay_std_{mins}m"] = r.std().to_numpy()
        parts.append(grp)
    ld = pd.concat(parts)
    keep = ["line", "direction_id", "window_ts"] + [c for c in ld.columns if c.startswith("line_delay_")]
    return w.merge(ld[keep], on=["line", "direction_id", "window_ts"], how="left")


def add_upstream(w: pd.DataFrame, n_up: int = 3) -> pd.DataFrame:
    """Mean delay in the same window at the 1..n_up previous stops of the same line and direction.

    Stop order comes from the median stop_sequence of each series."""
    order = (w.groupby(["line", "direction_id", "series_id"]).stop_sequence.median()
              .reset_index().sort_values(["line", "direction_id", "stop_sequence"]))
    pos = w[["series_id", "window_ts", "mean_delay_s"]]
    out = w
    for k in range(1, n_up + 1):
        order[f"up{k}"] = order.groupby(["line", "direction_id"]).series_id.shift(k)
        m = order[["series_id", f"up{k}"]].dropna()
        up = (m.merge(pos.rename(columns={"series_id": f"up{k}"}), on=f"up{k}")
               .rename(columns={"mean_delay_s": f"upstream{k}_delay_s"})[["series_id", "window_ts", f"upstream{k}_delay_s"]])
        out = out.merge(up, on=["series_id", "window_ts"], how="left")
    return out


def build(arrivals: pd.DataFrame) -> pd.DataFrame:
    w = aggregate(arrivals)
    w = add_line_context(w)
    w = add_upstream(w)
    num = [c for c in w.columns if c.startswith(("line_delay_", "upstream")) or c.startswith("sl_pred_delay_")]
    w[num] = w[num].astype("float64")
    return w


def stop_position(w: pd.DataFrame) -> pd.DataFrame:
    """Static per-series attributes derived from the data: position along the route."""
    s = w.groupby(["series_id", "line", "direction_id", "stop_id"]).stop_sequence.median().reset_index()
    s["route_position"] = s.groupby(["line", "direction_id"]).stop_sequence.rank(pct=True)
    return s.drop(columns="stop_sequence")


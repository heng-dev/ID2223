"""Compare logged live forecasts with observed window delays."""
import numpy as np
import pandas as pd

from sl_delay import config


def daily_quality(preds: pd.DataFrame, actual: pd.DataFrame, day) -> pd.DataFrame:
    """preds: predictions log; actual: windows with mean_delay_s. One row per lead time."""
    j = preds.merge(actual[["series_id", "window_ts", "mean_delay_s"]], on=["series_id", "window_ts"])
    j = j[pd.to_datetime(j.window_ts, unit="s", utc=True).dt.tz_convert(config.TZ).dt.date == day]
    rows = []
    for lead, d in j.groupby("lead_min"):
        err = d.q50 - d.mean_delay_s
        sl = d[d.sl_pred_delay.notna()]
        rows.append({
            "service_date": day.isoformat(), "lead_min": int(lead), "n": int(len(d)),
            "mae": float(err.abs().mean()), "bias": float(err.mean()),
            "coverage_80": float(((d.mean_delay_s >= d.q10) & (d.mean_delay_s <= d.q90)).mean()),
            "mae_sl_where_available": float((sl.sl_pred_delay - sl.mean_delay_s).abs().mean()) if len(sl) else np.nan,
            "mae_model_where_sl_available": float((sl.q50 - sl.mean_delay_s).abs().mean()) if len(sl) else np.nan,
            "mean_observed_delay": float(d.mean_delay_s.mean()), "mean_predicted_delay": float(d.q50.mean()),
            "model": str(d.model.iloc[-1]),
        })
    out = pd.DataFrame(rows)
    if len(out):
        out["day_start"] = pd.Timestamp(day, tz=config.TZ).tz_convert("UTC")
    return out

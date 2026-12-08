"""Baselines: historical average and SL's own prediction."""
import numpy as np
import pandas as pd

from sl_delay import config


def _day_type(t: pd.Series) -> pd.Series:
    local = t.dt.tz_convert(config.TZ)
    holiday = local.dt.date.isin(config.HOLIDAYS)
    dow = local.dt.dayofweek
    # 0 = weekday, 1 = Saturday, 2 = Sunday or public holiday
    return np.select([holiday | (dow == 6), dow == 5], [2, 1], 0)


class HistoricalAverage:
    """Mean delay per stop series, time of day and day type, learned on the training period.

    Falls back to series x hour, then series, then the global mean when a cell is empty."""

    def fit(self, df: pd.DataFrame, target: str = "mean_delay_s"):
        d = self._keys(df).assign(y=df[target].to_numpy()).dropna(subset=["y"])
        self.full = d.groupby(["series_id", "hour", "day_type"]).y.mean()
        self.hour = d.groupby(["series_id", "hour"]).y.mean()
        self.series = d.groupby("series_id").y.mean()
        self.global_ = d.y.mean()
        return self

    @staticmethod
    def _keys(df: pd.DataFrame) -> pd.DataFrame:
        local = df.window_start.dt.tz_convert(config.TZ)
        return pd.DataFrame({"series_id": df.series_id.astype(str).to_numpy(),
                             "hour": local.dt.hour.to_numpy(),
                             "day_type": _day_type(df.window_start)})

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        k = self._keys(df)
        p = pd.Series(self.full.reindex(pd.MultiIndex.from_frame(k)).to_numpy())
        p = p.fillna(pd.Series(self.hour.reindex(pd.MultiIndex.from_frame(k[["series_id", "hour"]])).to_numpy()))
        p = p.fillna(pd.Series(self.series.reindex(k.series_id).to_numpy()))
        return p.fillna(self.global_).to_numpy()


def sl_prediction(df: pd.DataFrame, fallback: np.ndarray) -> np.ndarray:
    """SL's own predicted delay at the forecast origin; historical average where SL has none."""
    return np.where(df.sl_pred_delay.notna(), df.sl_pred_delay, fallback)

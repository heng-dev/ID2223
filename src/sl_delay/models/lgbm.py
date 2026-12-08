"""LightGBM: one model per lead time and quantile (0.1, 0.5, 0.9)."""
import lightgbm as lgb
import numpy as np
import pandas as pd

QUANTILES = (0.1, 0.5, 0.9)

PARAMS = dict(n_estimators=2000, learning_rate=0.03, num_leaves=63, min_child_samples=50,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1)


class QuantileLGBM:
    def __init__(self, features: list[str], params: dict | None = None):
        self.features = features
        self.params = {**PARAMS, **(params or {})}
        self.models: dict[float, lgb.LGBMRegressor] = {}

    def fit(self, train: pd.DataFrame, valid: pd.DataFrame, target: str = "mean_delay_s"):
        for q in QUANTILES:
            m = lgb.LGBMRegressor(objective="quantile", alpha=q, **self.params)
            m.fit(train[self.features], train[target], eval_set=[(valid[self.features], valid[target])],
                  eval_metric="quantile", callbacks=[lgb.early_stopping(100, verbose=False)])
            self.models[q] = m
        return self

    def predict(self, df: pd.DataFrame) -> dict[float, np.ndarray]:
        preds = {q: m.predict(df[self.features]) for q, m in self.models.items()}
        lo, mid, hi = (np.minimum.reduce([preds[q] for q in QUANTILES]), preds[0.5],
                       np.maximum.reduce([preds[q] for q in QUANTILES]))
        return {0.1: lo, 0.5: mid, 0.9: hi}  # sorted so quantiles never cross

    def importance(self) -> pd.Series:
        m = self.models[0.5]
        return pd.Series(m.booster_.feature_importance("gain"), index=self.features).sort_values(ascending=False)

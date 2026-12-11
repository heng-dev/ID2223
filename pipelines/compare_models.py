"""Compare every model on the same test rows, overall and split as planned in the abstract
(peak vs. off-peak, weather, inner-city vs. trunk lines).

    python pipelines/compare_models.py
        --main data/results_tft16          # LightGBM (full history) + TFT predictions
        --lgbm180 data/results_lgbm180     # LightGBM trained on the last 180 days
        --foundation data/results          # foundation_chronos-2*.parquet

Writes comparison.csv and comparison_splits.csv to the --main folder. Only rows that every
model forecasts are used: the TFT needs an hour of history at the stop and Chronos-2 forecasts
from every 4th window, so this is about a quarter of the test windows.
"""
import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sl_delay.models import baselines, evaluate  # noqa: E402

log = logging.getLogger("compare")
KEY = ["series_id", "window_ts", "lead_min"]
Y = "mean_delay_s"


def load(a) -> tuple[pd.DataFrame, dict]:
    d = pd.read_parquet(a.main / "test_predictions.parquet")
    d["sl"] = baselines.sl_prediction(d, d.hist_avg.to_numpy())
    l180 = pd.read_parquet(a.lgbm180 / "test_predictions.parquet")
    d = d.merge(l180[KEY + ["lgbm_q10", "lgbm_q50", "lgbm_q90", "hist_avg"]]
                .rename(columns=lambda c: c if c in KEY else c.replace("lgbm", "lgbm180").replace("hist_avg", "hist180")),
                on=KEY, how="left")
    for name in ("chronos-2", "chronos-2_cov"):
        f = pd.read_parquet(a.foundation / f"foundation_{name}.parquet")
        tag = name.replace("-", "").replace("_", "")
        d = d.merge(f[KEY + ["q10", "q50", "q90"]].rename(columns=lambda c: c if c in KEY else f"{tag}_{c}"),
                    on=KEY, how="left")
    # name -> (q50, q10, q90); baselines have a point forecast only
    models = {
        "Historical average (full history)": ("hist_avg", None, None),
        "Historical average (180 days)": ("hist180", None, None),
        "SL's prediction (hist. average where none)": ("sl", None, None),
        "Chronos-2 zero-shot": ("chronos2_q50", "chronos2_q10", "chronos2_q90"),
        "Chronos-2 + covariates": ("chronos2cov_q50", "chronos2cov_q10", "chronos2cov_q90"),
        "TFT (180 days, 16 epochs)": ("tft_q50", "tft_q10", "tft_q90"),
        "LightGBM (full history)": ("lgbm_q50", "lgbm_q10", "lgbm_q90"),
        "LightGBM (180 days)": ("lgbm180_q50", "lgbm180_q10", "lgbm180_q90"),
    }
    cols = [c for spec in models.values() for c in spec if c]
    common = d.dropna(subset=cols).copy()
    log.info("test rows %d, forecast by every model %d (%.0f%%)", len(d), len(common), 100 * len(common) / len(d))
    return common, models


def metrics(df: pd.DataFrame, models: dict) -> pd.DataFrame:
    rows = []
    for lead, g in df.groupby("lead_min"):
        y = g[Y].to_numpy()
        for name, (p50, p10, p90) in models.items():
            m = {"model": name, "lead_min": lead, "n": len(g), **evaluate.point_metrics(y, g[p50].to_numpy())}
            if p10:
                lo, mid, hi = g[p10].to_numpy(), g[p50].to_numpy(), g[p90].to_numpy()
                m.update(evaluate.threshold_metrics(y, evaluate.prob_exceed(lo, mid, hi), threshold=0.5))
                m.update(evaluate.interval_metrics(y, lo, hi))
            else:
                m.update(evaluate.threshold_metrics(y, g[p50].to_numpy()))
            rows.append(m)
    return pd.DataFrame(rows)


def splits(df: pd.DataFrame, models: dict) -> pd.DataFrame:
    df = df.assign(
        hours=np.where(df.is_rush == 1, "rush hour", "off-peak"),
        weather=np.select([df.precip_mm_lag0 > 0, df.temp_c_lag0 < 0], ["precipitation", "dry, below 0 °C"],
                          "dry, 0 °C or above"),
        lines=np.where(df.line.astype(str).str.startswith("17"), "trunk lines 172-179", "inner-city lines 1-6"))
    rows = []
    for split in ("hours", "weather", "lines"):
        for (lead, value), g in df.groupby(["lead_min", split]):
            for name, (p50, _, _) in models.items():
                rows.append({"split": split, "group": value, "lead_min": lead, "model": name, "n": len(g),
                             "mae": float(np.mean(np.abs(g[p50] - g[Y])))})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", type=Path, default=Path("data/results"))
    ap.add_argument("--lgbm180", type=Path, default=Path("data/results_lgbm180"))
    ap.add_argument("--foundation", type=Path, default=Path("data/results"))
    a = ap.parse_args()
    common, models = load(a)
    m, s = metrics(common, models), splits(common, models)
    m.to_csv(a.main / "comparison.csv", index=False)
    s.to_csv(a.main / "comparison_splits.csv", index=False)
    pd.set_option("display.width", 220)
    print(m.round(3).to_string(index=False))
    print(s.pivot_table(index=["split", "group", "lead_min"], columns="model", values="mae").round(1).to_string())

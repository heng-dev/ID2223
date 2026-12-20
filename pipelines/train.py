"""Train and evaluate baselines, LightGBM and the TFT; optionally register models in Hopsworks.

    python pipelines/train.py --cache data/cache --part lgbm --register   # baselines + LightGBM
    python pipelines/train.py --cache data/cache --part tft --register    # TFT (GPU recommended)
    python pipelines/train.py --cache data/cache                          # both

The TFT always trains in a separate process (--part tft): LightGBM and PyTorch ship different
OpenMP runtimes, and once both are loaded in one process PyTorch's CPU threads can deadlock.

Split (chronological): the last TEST_DAYS days are the test set, the VAL_DAYS before them are
used for early stopping, everything earlier is training data.
"""
import argparse
import json
import logging
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sl_delay import config
from sl_delay.models import baselines, evaluate
from sl_delay.processing import features as F

log = logging.getLogger("train")
TEST_DAYS, VAL_DAYS = 14, 14
RESULTS = config.DATA_DIR / "results"
MODELS = config.DATA_DIR / "models"   # local copies; the registry holds the deployed ones


def split_times(g: pd.DataFrame) -> tuple[int, int]:
    end = g.window_ts.max()
    test_start = end - TEST_DAYS * 86400
    val_start = test_start - VAL_DAYS * 86400
    return int(val_start), int(test_start)


def report(name: str, lead: int, df: pd.DataFrame, p50, p10=None, p90=None) -> dict:
    y = df[F.TARGET].to_numpy()
    score = p50 if p10 is None else evaluate.prob_exceed(p10, p50, p90)
    m = {"model": name, "lead_min": lead, "n": len(y), **evaluate.point_metrics(y, p50),
         **evaluate.threshold_metrics(y, score, threshold=0.5 if p10 is not None else config.DELAY_THRESHOLD_S)}
    if p10 is not None:
        m.update(evaluate.interval_metrics(y, p10, p90))
    log.info("%-18s lead %2d  MAE %6.1f  RMSE %6.1f  %s", name, lead, m["mae"], m["rmse"],
             f"cov80 {m['coverage_80']:.2f}" if "coverage_80" in m else "")
    return m


def load_grid(cache: Path | None, days: int = 0) -> pd.DataFrame:
    """The feature grid, cut to the last `days` days if the data is cached (0 = all history)."""
    from sl_delay.store import fs
    since = None
    if days and cache and (cache / "windows.parquet").exists():
        end = pd.read_parquet(cache / "windows.parquet", columns=["window_ts"]).window_ts.max()
        since = int(end - days * 86400)
    w, stops, weather = fs.read_training_data(cache, since_ts=since)
    return F.prepare(w, stops, weather, trip=fs.read_trip_features(cache, since_ts=since))


def run_lgbm(g: pd.DataFrame, val_start: int, test_start: int, register: bool) -> None:
    """Baselines and LightGBM. Never imports torch (see module docstring)."""
    metrics, models, predictions = [], {}, []
    for lead in config.HORIZONS_MIN:
        tab = F.tabular(g, lead)
        tab = tab[tab[F.TARGET].notna()]
        train = tab[tab.window_ts < val_start].copy()
        val = tab[(tab.window_ts >= val_start) & (tab.window_ts < test_start)].copy()
        test = tab[tab.window_ts >= test_start].copy()
        hist = baselines.HistoricalAverage().fit(pd.concat([train, val]))
        for part in (train, val, test):
            part.loc[:, "hist_avg"] = hist.predict(part)
        p_hist = test.hist_avg.to_numpy()
        metrics.append(report("historical_avg", lead, test, p_hist))
        metrics.append(report("sl_prediction", lead, test, baselines.sl_prediction(test, p_hist)))
        sl_avail = test.sl_pred_delay.notna()
        sub = test[sl_avail]
        metrics.append(report("sl_prediction_avail", lead, sub, sub.sl_pred_delay.to_numpy()))

        from sl_delay.models.lgbm import QuantileLGBM
        cols = F.feature_columns(tab) + ["hist_avg"]
        t0 = time.time()
        lgbm = QuantileLGBM(cols).fit(train, val)
        q = lgbm.predict(test)
        log.info("LightGBM lead %d trained in %.0fs", lead, time.time() - t0)
        metrics.append(report("lightgbm", lead, test, q[0.5], q[0.1], q[0.9]))
        metrics.append(report("lightgbm_sl_avail", lead, sub, q[0.5][sl_avail.to_numpy()]))
        models[f"lightgbm_{lead}"] = (lgbm, hist)  # hist_avg is an input feature, so it ships with the model
        lgbm.importance().head(15).to_csv(RESULTS / f"lgbm_importance_{lead}.csv")
        predictions.append(test[["series_id", "window_ts", "window_start", F.TARGET, "hist_avg", "sl_pred_delay",
                                 "is_rush", "temp_c_lag0", "precip_mm_lag0", "dist_tcentralen_km", "line"]]
                           .assign(lead_min=lead, lgbm_q10=q[0.1], lgbm_q50=q[0.5], lgbm_q90=q[0.9]))
    pd.concat(predictions, ignore_index=True).to_parquet(RESULTS / "test_predictions.parquet", index=False)
    pd.DataFrame(metrics).to_csv(RESULTS / "metrics.csv", index=False)
    import joblib
    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump({int(k.split("_")[1]): v for k, v in models.items()}, MODELS / "lgbm.joblib")
    if register:
        from sl_delay.models.registry import register_models
        register_models(models, pd.DataFrame(metrics))


def tft_frame(g: pd.DataFrame) -> pd.DataFrame:
    """The TFT's input: observed windows, only the columns it uses."""
    from sl_delay.models import tft
    df = tft.frame(g)
    keep = ["series_id", "window_ts", "time_idx", F.TARGET, *tft.STATIC_CAT, *tft.STATIC_REAL, *tft.KNOWN, *tft.UNKNOWN]
    df = df[list(dict.fromkeys(keep))].reset_index(drop=True)
    for c in df.columns[df.dtypes == object]:
        df[c] = df[c].astype("category")
    return df


def run_tft(df: pd.DataFrame, val_start: int, test_start: int, epochs: int, patience: int, register: bool,
            **train_kwargs) -> None:
    """TFT on its input frame (tft_frame), evaluated on the same test rows as the LightGBM run
    (reads its saved predictions)."""
    from sl_delay.models import tft
    preds = pd.read_parquet(RESULTS / "test_predictions.parquet")
    metrics = pd.read_csv(RESULTS / "metrics.csv")
    metrics = metrics[~metrics.model.str.startswith(("tft", "lightgbm_same_rows", "historical_avg_same_rows"))]
    preds = preds.drop(columns=[c for c in preds.columns if c.startswith("tft_")])
    preds = preds.drop_duplicates(["series_id", "window_ts", "lead_min"])

    base = int(df.window_ts.iloc[0] - df.time_idx.iloc[0] * F.WIN_S)   # window_ts of time_idx 0
    t_val = int((val_start - base) // F.WIN_S)
    t_test = int((test_start - base) // F.WIN_S)
    t0 = time.time()
    model, train_ds = tft.train(df, train_end=t_val - 1, val_end=t_test - 1, max_epochs=epochs,
                                patience=patience or None, **train_kwargs)
    log.info("TFT trained in %.0fs", time.time() - t0)
    MODELS.mkdir(parents=True, exist_ok=True)
    shutil.copy(model.checkpoint_path, MODELS / "tft.ckpt")
    # Origins in the test period only: first decoder step at or after the test start.
    tp = tft.predict(model, train_ds, df, first_target_idx=t_test)
    tp["window_ts"] = base + tp.time_idx * F.WIN_S
    preds = preds.merge(tp.drop(columns="time_idx").rename(columns={"q10": "tft_q10", "q50": "tft_q50", "q90": "tft_q90"}),
                        on=["series_id", "window_ts", "lead_min"], how="left")
    log.info("TFT predictions cover %.1f%% of test rows", 100 * preds.tft_q50.notna().mean())
    new = []
    for lead in config.HORIZONS_MIN:
        d = preds[(preds.lead_min == lead) & preds.tft_q50.notna()]
        new.append(report("tft", lead, d, d.tft_q50.to_numpy(), d.tft_q10.to_numpy(), d.tft_q90.to_numpy()))
        # The other models on the same rows, for a like-for-like comparison.
        new.append(report("lightgbm_same_rows", lead, d, d.lgbm_q50.to_numpy(), d.lgbm_q10.to_numpy(), d.lgbm_q90.to_numpy()))
        new.append(report("historical_avg_same_rows", lead, d, d.hist_avg.to_numpy()))
    try:
        imp = tft.interpretation(model, train_ds, df[df.time_idx >= t_test - tft.ENCODER_STEPS - 1], t_test)
        (RESULTS / "tft_importance.json").write_text(json.dumps(imp, indent=2))
    except Exception as e:  # optional output: never lose a trained model over it
        log.warning("TFT interpretation failed: %s", e)
    metrics = pd.concat([metrics, pd.DataFrame(new)], ignore_index=True)
    preds.to_parquet(RESULTS / "test_predictions.parquet", index=False)
    metrics.to_csv(RESULTS / "metrics.csv", index=False)
    if register:
        from sl_delay.models.registry import register_models
        register_models({"tft": (model, train_ds)}, metrics)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, help="cache feature-store reads here")
    ap.add_argument("--part", choices=["all", "lgbm", "tft"], default="all")
    ap.add_argument("--tft-epochs", type=int, default=16)
    ap.add_argument("--tft-patience", type=int, default=0, help="early-stopping patience; 0 = train all epochs")
    ap.add_argument("--tft-batch-size", type=int, default=1024)
    ap.add_argument("--tft-batches", type=int, default=4000, help="training batches per epoch; 0 = all")
    ap.add_argument("--tft-days", type=int, default=180,
                    help="TFT trains on the last N days (about 1.6 GB of memory per month); 0 = all")
    ap.add_argument("--lgbm-days", type=int, default=180,
                    help="LightGBM and the baselines train on the last N days; 0 = all history")
    ap.add_argument("--results", type=Path,
                    help="write results and models here instead of data/results and data/models (experiments)")
    ap.add_argument("--register", action="store_true")
    a = ap.parse_args()
    if a.results:
        RESULTS, MODELS = a.results, a.results / "models"
    RESULTS.mkdir(parents=True, exist_ok=True)

    g = load_grid(a.cache, a.tft_days if a.part == "tft" else a.lgbm_days)
    val_start, test_start = split_times(g)
    log.info("grid %d rows, %d series; val from %s, test from %s", len(g), g.series_id.nunique(),
             pd.Timestamp(val_start, unit="s", tz=config.TZ), pd.Timestamp(test_start, unit="s", tz=config.TZ))
    if a.part == "tft":
        run_tft(tft_frame(g), val_start, test_start, a.tft_epochs, a.tft_patience, a.register,
                batch_size=a.tft_batch_size, limit_train_batches=a.tft_batches or None)
    else:
        run_lgbm(g, val_start, test_start, a.register)
        if a.part == "all":
            subprocess.run([sys.executable, __file__, *sys.argv[1:], "--part", "tft"], check=True)
        log.info("\n%s", pd.read_csv(RESULTS / "metrics.csv").round(3).to_string(index=False))

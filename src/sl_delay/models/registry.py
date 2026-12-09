"""Save and load models through the Hopsworks Model Registry.

Two registered models, each a bundle for all lead times:
  sl_delay_lgbm : {lead: (QuantileLGBM, HistoricalAverage)} (joblib)
  sl_delay_tft  : Lightning checkpoint + TimeSeriesDataSet parameters
Each version stores test metrics (mae_15, mae_30, ...); inference uses the model with the
lowest mae_15 across both names.
"""
import logging
import shutil
import tempfile
from pathlib import Path

import joblib
import pandas as pd

from sl_delay import config
from sl_delay.store.fs import feature_store

log = logging.getLogger(__name__)
NAMES = {"lightgbm": "sl_delay_lgbm", "tft": "sl_delay_tft"}


def _registry():
    import hopsworks
    feature_store()
    return hopsworks.get_current_project().get_model_registry()


def _metrics(metrics: pd.DataFrame, model: str) -> dict:
    out = {}
    for _, r in metrics[metrics.model == model].iterrows():
        for k in ("mae", "rmse", "coverage_80", "roc_auc"):
            if k in r and pd.notna(r[k]):
                out[f"{k}_{int(r.lead_min)}"] = float(r[k])
    return out


def register_models(models: dict, metrics: pd.DataFrame) -> None:
    mr = _registry()
    lgbm = {int(k.split("_")[1]): v for k, v in models.items() if k.startswith("lightgbm_")}
    if lgbm:
        with tempfile.TemporaryDirectory() as d:
            joblib.dump(lgbm, Path(d) / "lgbm.joblib")
            m = mr.python.create_model(NAMES["lightgbm"], metrics=_metrics(metrics, "lightgbm"),
                                       description="LightGBM quantile models (q10/q50/q90) per lead time")
            m.save(d)
            log.info("registered %s v%s", m.name, m.version)
    if "tft" in models:
        model, train_ds = models["tft"]
        with tempfile.TemporaryDirectory() as d:
            shutil.copy(model.checkpoint_path, Path(d) / "tft.ckpt")
            joblib.dump(train_ds.get_parameters(), Path(d) / "dataset_params.joblib")
            m = mr.python.create_model(NAMES["tft"], metrics=_metrics(metrics, "tft"),
                                       description="Temporal Fusion Transformer, quantile loss, leads 0/15/30 min")
            m.save(d)
            log.info("registered %s v%s", m.name, m.version)


def metric_value(model, name: str) -> float:
    """A stored training metric. The registry returns names with underscores doubled
    (mae_15 comes back as mae__15), so both spellings are accepted."""
    metrics = {k.replace("__", "_"): v for k, v in model.training_metrics.items()}
    return float(metrics[name])


def load_best(metric: str = f"mae_{config.HORIZONS_MIN[0]}"):
    """Return (kind, artifacts, model metadata) for the registered model with the lowest metric."""
    mr = _registry()
    best = None
    for kind, name in NAMES.items():
        try:
            m = mr.get_best_model(name, metric, "min")
        except Exception:
            m = None
        if m is not None and (best is None or metric_value(m, metric) < metric_value(best[1], metric)):
            best = (kind, m)
    if best is None:
        raise RuntimeError("no registered model found")
    kind, m = best
    path = Path(m.download())
    if kind == "lightgbm":
        return kind, joblib.load(path / "lgbm.joblib"), m
    from pytorch_forecasting import TemporalFusionTransformer
    model = TemporalFusionTransformer.load_from_checkpoint(path / "tft.ckpt", map_location="cpu")
    return kind, (model, joblib.load(path / "dataset_params.joblib")), m

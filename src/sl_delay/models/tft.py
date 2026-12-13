"""Temporal Fusion Transformer (pytorch-forecasting).

Each sample: an encoder of ENCODER_STEPS past windows of one series, then PREDICTION_STEPS
future windows. Decoder step 1 is the window starting at the origin (lead 0), step 2 lead 15 min,
step 3 lead 30 min. Only steps 2 and 3 are evaluated, to match the other models.
"""
import logging
import time
import warnings

import lightning.pytorch as pl
import pandas as pd
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.metrics import QuantileLoss

from sl_delay import config
from sl_delay.processing import features as F

log = logging.getLogger(__name__)
warnings.filterwarnings("ignore", ".*does not have many workers.*")

ENCODER_STEPS = 8            # 2 hours of history
PREDICTION_STEPS = 3         # leads 0, 15, 30 min
QUANTILES = [0.1, 0.5, 0.9]
UNKNOWN = F.OBSERVED_REAL
# Trip-level features of a window as known 30 min before it starts: known at every origin of
# the 0/15/30-min forecasts, so the decoder may use them without leakage.
TRIP_KNOWN = ["trip_delay_30", "trip_seen_30"]
KNOWN = F.KNOWN_REAL + TRIP_KNOWN
STATIC_CAT = F.STATIC_CAT
STATIC_REAL = F.STATIC_REAL


def frame(g: pd.DataFrame) -> pd.DataFrame:
    """Grid -> TFT input: rows with an observed target, gaps in other inputs filled."""
    df = g.copy()
    df["time_idx"] = ((df.window_ts - df.window_ts.min()) // F.WIN_S).astype("int64")
    for c in TRIP_KNOWN:  # no bus seen yet (or no trip features at all): 0, with trip_seen = 0
        df[c] = df[c].fillna(0.0) if c in df else 0.0
    for k in (1, 2, 3):  # missing upstream stop: use this stop's own delay
        df[f"upstream{k}_delay_s"] = df[f"upstream{k}_delay_s"].fillna(df.mean_delay_s)
    df["line_delay_std_15m"] = df.line_delay_std_15m.fillna(0.0)
    for c in ["line_delay_s", "line_delay_mean_30m", "line_delay_mean_60m"]:
        df[c] = df[c].fillna(df.mean_delay_s)
    df[["temp_c", "precip_mm", "wind_ms", "snow_depth_m"]] = (
        df.groupby("series_id")[["temp_c", "precip_mm", "wind_ms", "snow_depth_m"]].ffill().fillna(0.0))
    for c in STATIC_REAL:  # the TFT rejects NA; a stop without attributes gets the median
        df[c] = df[c].fillna(df[c].median())
    df = df[df.mean_delay_s.notna()].copy()
    for c in STATIC_CAT:
        df[c] = df[c].astype(str)
    for c in KNOWN + UNKNOWN + STATIC_REAL:
        df[c] = df[c].astype("float32")
    return df


def dataset(df: pd.DataFrame, max_time_idx: int) -> TimeSeriesDataSet:
    return TimeSeriesDataSet(
        df[df.time_idx <= max_time_idx],
        time_idx="time_idx", target=F.TARGET, group_ids=["series_id"],
        max_encoder_length=ENCODER_STEPS, min_encoder_length=ENCODER_STEPS // 2,
        max_prediction_length=PREDICTION_STEPS, min_prediction_length=PREDICTION_STEPS,
        static_categoricals=STATIC_CAT, static_reals=STATIC_REAL,
        time_varying_known_reals=KNOWN, time_varying_unknown_reals=UNKNOWN,
        target_normalizer=GroupNormalizer(groups=["series_id"]),
        allow_missing_timesteps=True, add_relative_time_idx=True, add_encoder_length=True,
    )


class EpochLog(pl.Callback):
    """One log line per epoch (the progress bar is off: it floods log files)."""

    def on_train_epoch_start(self, trainer, pl_module):
        self.t0 = time.time()

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        loss = trainer.callback_metrics.get("val_loss")
        log.info("TFT epoch %d: val_loss %.2f, %.0fs", trainer.current_epoch,
                 float(loss) if loss is not None else float("nan"), time.time() - getattr(self, "t0", time.time()))


def train(df: pd.DataFrame, train_end: int, val_end: int, max_epochs: int = 16, batch_size: int = 1024,
          limit_train_batches: int | None = 4000, hidden_size: int = 48, accelerator: str = "auto",
          patience: int | None = None, num_workers: int = 0):
    """Train on time_idx <= train_end, validate on (train_end, val_end]. Returns the checkpoint
    with the lowest validation loss. patience=None trains all max_epochs (no early stopping)."""
    train_ds = dataset(df, train_end)
    # Only the rows validation needs (its period plus encoder history): building a dataset
    # over the whole frame again would double the memory.
    val_rows = (df.time_idx > train_end - ENCODER_STEPS - 1) & (df.time_idx <= val_end)
    val_ds = TimeSeriesDataSet.from_dataset(train_ds, df[val_rows],
                                            min_prediction_idx=train_end + 1, stop_randomization=True)
    workers = dict(num_workers=num_workers, persistent_workers=num_workers > 0)
    train_dl = train_ds.to_dataloader(train=True, batch_size=batch_size, **workers)
    val_dl = val_ds.to_dataloader(train=False, batch_size=batch_size * 4, **workers)
    pl.seed_everything(42)
    model = TemporalFusionTransformer.from_dataset(
        train_ds, learning_rate=3e-3, hidden_size=hidden_size, attention_head_size=4, dropout=0.1,
        hidden_continuous_size=16, loss=QuantileLoss(QUANTILES), log_interval=-1, reduce_on_plateau_patience=2)
    log.info("TFT parameters: %.0fk", sum(p.numel() for p in model.parameters()) / 1e3)
    trainer = pl.Trainer(
        max_epochs=max_epochs, accelerator=accelerator, gradient_clip_val=0.1,
        limit_train_batches=limit_train_batches or 1.0, enable_model_summary=False, logger=False,
        enable_progress_bar=False, default_root_dir=config.DATA_DIR / "tft",
        callbacks=[pl.callbacks.ModelCheckpoint(monitor="val_loss", save_top_k=1), EpochLog()]
        + ([pl.callbacks.EarlyStopping(monitor="val_loss", patience=patience)] if patience else []))
    trainer.fit(model, train_dataloaders=train_dl, val_dataloaders=val_dl)
    best_path = trainer.checkpoint_callback.best_model_path
    best = TemporalFusionTransformer.load_from_checkpoint(best_path)
    best.checkpoint_path = best_path  # kept for the model registry
    return best, train_ds


def predict_device() -> str:
    """GPU if there is a CUDA one (Colab), else CPU (prediction on Apple's MPS is not faster)."""
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def predict(model: TemporalFusionTransformer, train_ds: TimeSeriesDataSet, df: pd.DataFrame,
            first_target_idx: int, accelerator: str | None = None) -> pd.DataFrame:
    """Quantile forecasts for every origin whose decoder starts at or after first_target_idx.

    Returns one row per (series_id, target time_idx, lead_min). After a gap in a series the
    dataset holds several samples with the same forecast origin but different encoder lengths
    (4..8 steps); only the one with the longest history is kept, as at inference."""
    df = df[df.time_idx >= first_target_idx - ENCODER_STEPS - 1]   # the rows these forecasts need
    ds = TimeSeriesDataSet.from_dataset(train_ds, df, min_prediction_idx=first_target_idx,
                                        stop_randomization=True, predict=False)
    dl = ds.to_dataloader(train=False, batch_size=2048, num_workers=0)
    out = model.predict(dl, mode="quantiles", return_index=True, return_x=True,
                        trainer_kwargs=dict(accelerator=accelerator or predict_device(), logger=False,
                                            enable_progress_bar=False))
    q = out.output.cpu().numpy()            # (n, steps, quantiles)
    idx = out.index                          # series_id, time_idx of the first decoder step
    enc_len = out.x["encoder_lengths"].cpu().numpy()
    rows = []
    for step in range(PREDICTION_STEPS):
        lead = step * config.WINDOW_MINUTES
        if lead not in config.HORIZONS_MIN:
            continue
        rows.append(pd.DataFrame({
            "series_id": idx.series_id.to_numpy(), "time_idx": idx.time_idx.to_numpy() + step, "lead_min": lead,
            "encoder_length": enc_len, "q10": q[:, step, 0], "q50": q[:, step, 1], "q90": q[:, step, 2]}))
    out = pd.concat(rows, ignore_index=True).sort_values("encoder_length")
    out = out.drop_duplicates(["series_id", "time_idx", "lead_min"], keep="last")
    return out.drop(columns="encoder_length").reset_index(drop=True)


def interpretation(model: TemporalFusionTransformer, train_ds: TimeSeriesDataSet, df: pd.DataFrame,
                   first_idx: int) -> dict:
    """Variable importance (encoder, decoder, static) averaged over a sample of predictions."""
    ds = TimeSeriesDataSet.from_dataset(train_ds, df, min_prediction_idx=first_idx, stop_randomization=True)
    dl = ds.to_dataloader(train=False, batch_size=1024, num_workers=0, shuffle=False)
    raw = model.predict(dl, mode="raw", return_x=True,
                        trainer_kwargs=dict(accelerator=predict_device(), logger=False, enable_progress_bar=False))
    interp = model.interpret_output(raw.output, reduction="sum")
    names = {"encoder_variables": model.encoder_variables, "decoder_variables": model.decoder_variables,
             "static_variables": model.static_variables}
    result = {}
    for key, cols in names.items():
        v = interp[key].cpu().numpy()
        v = v / v.sum()
        result[key] = dict(sorted(zip(cols, map(float, v)), key=lambda kv: -kv[1]))
    return result

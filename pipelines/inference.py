"""Forecast delays for the next windows with the best registered model.

Runs every 15 minutes, just after a window boundary. It also polls the live feed (so the
buffer is fresh and SL's current predictions are available) and writes:
  predictions_latest.parquet : the current forecasts, read by the dashboard
  predictions_log.parquet    : the last 14 days of forecasts, used for monitoring

    python pipelines/inference.py
"""
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sl_delay import config  # noqa: E402
from sl_delay.models import evaluate  # noqa: E402
from sl_delay.processing import features as F  # noqa: E402
from sl_delay.processing import trips, windows  # noqa: E402
from live_poll import poll  # noqa: E402
from sl_delay.sources import gtfs_rt, smhi  # noqa: E402
from sl_delay.store import fs, live  # noqa: E402

log = logging.getLogger("inference")
LOG_DAYS = 14


def sl_predictions(msg, trip_map: pd.DataFrame, target_windows: dict) -> pd.DataFrame:
    """SL's current predicted delay, averaged per series over upcoming arrivals in each target window."""
    T = msg.header.timestamp
    info = dict(zip(trip_map.trip_id, zip(trip_map.line, trip_map.direction_id)))
    rows = []
    for ent in msg.entity:
        tu = ent.trip_update
        meta = info.get(tu.trip.trip_id)
        if meta is None or tu.trip.schedule_relationship == gtfs_rt.CANCELED:
            continue
        for stu in tu.stop_time_update:
            ev = gtfs_rt.stop_event(stu)
            if ev is None or ev.time <= T:
                continue
            win = ev.time // F.WIN_S * F.WIN_S
            for lead, wts in target_windows.items():
                if win == wts:
                    rows.append((meta[0], meta[1], stu.stop_id, wts, lead, ev.delay))
    df = pd.DataFrame(rows, columns=["line", "direction_id", "stop_id", "window_ts", "lead", "sl_pred"])
    df["series_id"] = windows.series_id(df.line, df.direction_id, df.stop_id)
    return df.groupby(["series_id", "window_ts", "lead"], as_index=False).sl_pred.mean()


def recent_windows(buffer: pd.DataFrame, origin: int) -> pd.DataFrame:
    """Complete windows (ending at or before the origin) from the live buffer."""
    arr = buffer.rename(columns={"start_date": "service_date"}).copy()
    for lead in config.HORIZONS_MIN:
        arr[f"sl_pred_delay_{lead}"] = np.nan
    w = windows.build(arr)
    return w[w.window_ts + F.WIN_S <= origin]


def future_rows(series: pd.Series, origin: int, schedule: pd.DataFrame, sl: pd.DataFrame) -> pd.DataFrame:
    steps = [origin + k * F.WIN_S for k in range(3)]  # windows starting at lead 0, 15, 30
    fut = pd.DataFrame([(s, t) for s in series for t in steps], columns=["series_id", "window_ts"])
    fut = fut.merge(schedule, on=["series_id", "window_ts"], how="left")
    fut["n_scheduled"] = fut.n_scheduled.fillna(0)
    for lead in config.HORIZONS_MIN:
        s = sl[sl.lead == lead][["series_id", "window_ts", "sl_pred"]].rename(columns={"sl_pred": f"sl_pred_delay_{lead}"})
        fut = fut.merge(s, on=["series_id", "window_ts"], how="left")
    fut["window_start"] = pd.to_datetime(fut.window_ts, unit="s", utc=True)
    return fut


def predict_lgbm(bundle: dict, g: pd.DataFrame, origin: int) -> pd.DataFrame:
    out = []
    for lead, (model, hist) in bundle.items():
        tab = F.tabular(g, lead)
        tab = tab[tab.window_ts == origin + lead * 60].copy()
        tab["hist_avg"] = hist.predict(tab)
        q = model.predict(tab)
        out.append(pd.DataFrame({"series_id": tab.series_id.astype(str).to_numpy(), "window_ts": tab.window_ts.to_numpy(),
                                 "lead_min": lead, "q10": q[0.1], "q50": q[0.5], "q90": q[0.9]}))
    return pd.concat(out, ignore_index=True)


def predict_tft(bundle, g: pd.DataFrame, origin: int) -> pd.DataFrame:
    from pytorch_forecasting import TimeSeriesDataSet
    from sl_delay.models import tft
    model, params = bundle
    g = g.copy()
    future = g.window_ts >= origin
    g.loc[future, F.TARGET] = 0.0  # placeholder: the decoder never sees the target
    df = tft.frame(g)
    ds = TimeSeriesDataSet.from_parameters(params, df, predict=True, stop_randomization=True)
    res = model.predict(ds.to_dataloader(train=False, batch_size=1024, num_workers=0), mode="quantiles",
                        return_index=True, trainer_kwargs=dict(accelerator="cpu", logger=False,
                                                               enable_progress_bar=False))
    q = res.output.cpu().numpy()
    out = []
    for step in range(tft.PREDICTION_STEPS):
        lead = step * config.WINDOW_MINUTES
        if lead in config.HORIZONS_MIN:
            out.append(pd.DataFrame({"series_id": res.index.series_id.to_numpy(), "window_ts": origin + lead * 60,
                                     "lead_min": lead, "q10": q[:, step, 0], "q50": q[:, step, 1], "q90": q[:, step, 2]}))
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from sl_delay.models.registry import load_best

    msg, trip_map, buffer = poll()
    origin = int(msg.header.timestamp // F.WIN_S * F.WIN_S)

    targets = {lead: origin + lead * 60 for lead in config.HORIZONS_MIN}
    sl = sl_predictions(msg, trip_map, targets)
    w = recent_windows(buffer, origin)
    stops = fs.stops_fg().read()
    fut = future_rows(stops.series_id, origin, live.read("schedule.parquet"), sl)
    weather = smhi.hourly("latest-day")
    # Trip-level features: buses scheduled in the buffer's windows and the coming ones, looked up
    # in the live observations.
    sched_trips = live.read("schedule_trips.parquet")
    if len(sched_trips):
        targets = sched_trips[(sched_trips.scheduled_ts >= origin - live.BUFFER_HOURS * 3600)
                              & (sched_trips.scheduled_ts < origin + 3 * F.WIN_S)]
        trip = trips.trip_features(targets, buffer)
    else:
        log.warning("schedule_trips.parquet missing: trip-level features left empty")
        trip = trips.empty()
    g = F.prepare(pd.concat([w, fut], ignore_index=True), stops, weather, trip=trip)
    log.info("origin %s: %d observed windows in buffer", pd.Timestamp(origin, unit="s", tz=config.TZ), len(w))

    kind, bundle, meta = load_best()
    t = time.time()
    preds = predict_lgbm(bundle, g, origin) if kind == "lightgbm" else predict_tft(bundle, g, origin)
    log.info("%s v%s predicted %d rows in %.1fs", meta.name, meta.version, len(preds), time.time() - t)

    preds = preds.merge(stops[["series_id", "line", "direction_id", "stop_id", "stop_name", "stop_lat", "stop_lon"]],
                        on="series_id", how="left")
    preds = preds.merge(sl.rename(columns={"lead": "lead_min", "sl_pred": "sl_pred_delay"}),
                        on=["series_id", "window_ts", "lead_min"], how="left")
    preds["window_start"] = pd.to_datetime(preds.window_ts, unit="s", utc=True)
    preds["origin_ts"] = origin
    preds["model"] = f"{meta.name}:v{meta.version}"
    preds["p_delay_gt_3min"] = evaluate.prob_exceed(preds.q10, preds.q50, preds.q90)
    live.write("predictions_latest.parquet", preds)

    log_df = live.read("predictions_log.parquet")
    log_df = pd.concat([log_df, preds], ignore_index=True) if len(log_df) else preds
    log_df = log_df[log_df.origin_ts >= origin - LOG_DAYS * 86400]
    log_df = log_df.drop_duplicates(["series_id", "window_ts", "lead_min"], keep="last")
    live.write("predictions_log.parquet", log_df)

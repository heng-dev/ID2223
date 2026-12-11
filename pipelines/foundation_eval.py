"""Evaluate a pretrained time-series foundation model (Chronos-2 / Chronos-3) zero-shot on the
same test windows as the trained models.

At each forecast origin the model gets each stop series' recent history (context) and
forecasts the next three windows (leads 0, 15, 30 min), exactly like the TFT. With
--covariates it also gets past-only inputs (line and upstream delays, arrivals) and inputs known
in advance for the forecast windows (timetable counts, calendar, trip-level features).

    python pipelines/foundation_eval.py --model amazon/chronos-2 --cache data/cache
    python pipelines/foundation_eval.py --model amazon/chronos-3-base --covariates --cache data/cache

Run train.py first: scores are computed on the rows of data/results/test_predictions.parquet,
next to LightGBM's forecasts for the same rows. Needs requirements-fm.txt.
"""
import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sl_delay import config  # noqa: E402
from sl_delay.processing import features as F  # noqa: E402
from train import RESULTS, load_grid, report, split_times  # noqa: E402

log = logging.getLogger("foundation_eval")
STEPS = 3                        # windows starting at lead 0, 15, 30 min
PAST = ["line_delay_s", "upstream1_delay_s", "n_arrivals"]
KNOWN = ["n_scheduled", "hour_sin", "hour_cos", "dow", "is_rush", "is_holiday", "is_school_break",
         "trip_delay_30", "trip_seen_30"]


def series_arrays(g: pd.DataFrame, cols: list[str]) -> dict:
    """series_id -> (window_ts array, {column: values}); the grid is regular per series."""
    out = {}
    for sid, d in g.groupby("series_id", sort=False):
        out[sid] = (d.window_ts.to_numpy(), {c: d[c].to_numpy(dtype="float32") for c in cols if c in d})
    return out


def items(arrays: dict, test_start: int, context: int, every: int, covariates: bool):
    """Yield (series_id, origin index, model input) for every forecast origin in the test period.

    Origin index c is the last fully observed window; the forecast covers windows c+1..c+3."""
    for sid, (ts, cols) in arrays.items():
        first = np.searchsorted(ts, test_start) - STEPS          # earliest c whose lead-30 target is in test
        for c in range(max(first, context - 1), len(ts) - STEPS, every):
            y = cols[F.TARGET][c - context + 1: c + 1]
            if covariates:
                past = {k: v[c - context + 1: c + 1] for k, v in cols.items() if k in PAST + KNOWN}
                fut = {k: v[c + 1: c + 1 + STEPS] for k, v in cols.items() if k in KNOWN}
                yield sid, c, {"target": y, "past_covariates": past, "future_covariates": fut}
            else:
                yield sid, c, y


def run(pipeline, arrays, test_start, context, every, covariates, chunk=4096) -> pd.DataFrame:
    rows, buf, t0, n = [], [], time.time(), 0
    gen = items(arrays, test_start, context, every, covariates)

    def flush():
        nonlocal n
        inputs = [x for _, _, x in buf]
        q, _ = pipeline.predict_quantiles(inputs, prediction_length=STEPS, quantile_levels=[0.1, 0.5, 0.9])
        for (sid, c, _), qi in zip(buf, q):
            qi = qi.squeeze(0).float().cpu().numpy()          # (steps, quantiles)
            ts = arrays[sid][0]
            for step in range(STEPS):
                lead = step * config.WINDOW_MINUTES
                if lead in config.HORIZONS_MIN:
                    rows.append((sid, int(ts[c + 1 + step]), lead, *qi[step]))
        n += len(buf)
        buf.clear()
        log.info("%d origins, %.0f/s", n, n / (time.time() - t0))

    for it in gen:
        buf.append(it)
        if len(buf) >= chunk:
            flush()
    if buf:
        flush()
    return pd.DataFrame(rows, columns=["series_id", "window_ts", "lead_min", "q10", "q50", "q90"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="amazon/chronos-2")
    ap.add_argument("--covariates", action="store_true")
    ap.add_argument("--context", type=int, default=672, help="history length in windows (672 = 1 week)")
    ap.add_argument("--every", type=int, default=4, help="forecast origin every N windows (4 = hourly)")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--cache", type=Path)
    ap.add_argument("--from-local", type=Path)
    ap.add_argument("--no-trip-features", action="store_true")
    ap.add_argument("--save-grid", type=Path, help="save the part of the grid this evaluation needs, and stop")
    ap.add_argument("--grid", type=Path, help="grid part saved by --save-grid (skips building the full grid)")
    a = ap.parse_args()

    g = pd.read_parquet(a.grid) if a.grid else load_grid(a)
    _, test_start = split_times(g)
    if a.save_grid:  # the context before the test period plus the test period: all Colab needs
        cols = ["series_id", "window_ts", F.TARGET] + [c for c in PAST + KNOWN if c in g]
        g[g.window_ts >= test_start - (a.context + 96) * F.WIN_S][cols].to_parquet(a.save_grid, index=False)
        log.info("saved the grid part to %s", a.save_grid)
        raise SystemExit(0)

    import torch
    from chronos import BaseChronosPipeline
    arrays = series_arrays(g, [F.TARGET] + PAST + KNOWN)
    pipeline = BaseChronosPipeline.from_pretrained(a.model, device_map=a.device, torch_dtype=torch.float32)
    log.info("%s on %s, context %d windows, covariates %s", a.model, a.device, a.context, a.covariates)
    t = time.time()
    fc = run(pipeline, arrays, test_start, a.context, a.every, a.covariates)
    log.info("forecast %d rows in %.0fs", len(fc), time.time() - t)

    tag = a.model.split("/")[-1] + ("_cov" if a.covariates else "")
    preds = pd.read_parquet(RESULTS / "test_predictions.parquet").drop_duplicates(["series_id", "window_ts", "lead_min"])
    j = preds.merge(fc, on=["series_id", "window_ts", "lead_min"], how="inner")
    j.to_parquet(RESULTS / f"foundation_{tag}.parquet", index=False)
    metrics = []
    for lead in config.HORIZONS_MIN:
        d = j[j.lead_min == lead]
        metrics.append(report(tag, lead, d, d.q50.to_numpy(), d.q10.to_numpy(), d.q90.to_numpy()))
        metrics.append(report(f"lightgbm_same_rows_{tag}", lead, d, d.lgbm_q50.to_numpy(), d.lgbm_q10.to_numpy(), d.lgbm_q90.to_numpy()))
        metrics.append(report(f"historical_avg_same_rows_{tag}", lead, d, d.hist_avg.to_numpy()))
    out = RESULTS / "metrics_foundation.csv"
    m = pd.DataFrame(metrics)
    if out.exists():
        old = pd.read_csv(out)
        m = pd.concat([old[~old.model.str.endswith(tag)], m], ignore_index=True)
    m.to_csv(out, index=False)

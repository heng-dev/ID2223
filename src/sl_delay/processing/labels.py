"""Turn a day of GTFS-Realtime TripUpdates snapshots into one labelled row per (trip, stop).

Label rule: SL's feed keeps a stop for ~10 minutes after the bus has passed it. The observed
arrival is the arrival time in the most recent snapshot in which that time is already in the
past (time <= snapshot time). Stops never seen as passed are dropped as unobserved.

For the SL baseline we also keep SL's own predicted arrival as it stood at each forecast
origin: origin_h = (scheduled 15-min window start) - h minutes, for h in config.HORIZONS_MIN.
"""
import logging
from datetime import date
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from google.transit import gtfs_realtime_pb2 as rt

from sl_delay import config
from sl_delay.sources.gtfs_rt import CANCELED, SKIPPED, stop_event
from sl_delay.sources.gtfs_static import StaticData, service_day_reference

log = logging.getLogger(__name__)

WIN_S = config.WINDOW_S


def _schedule_lookup(static: StaticData, service_date: date) -> dict:
    """(trip_id, stop_sequence) -> (stop_id, scheduled epoch)."""
    ref = service_day_reference(service_date)
    st = static.stop_times
    sched = (ref + st.arr_s).to_numpy()
    return {(t, s): (stop, int(e)) for t, s, stop, e in zip(st.trip_id, st.stop_sequence, st.stop_id, sched)}


def _clock_offset(snapshots: list[Path], sched: dict, trip_ids: set, start_date: str, n_snapshots: int = 50) -> int:
    """Seconds to add to our scheduled times so they match the feed's own schedule clock.

    The feed reports arrival time and delay, so time - delay is SL's scheduled time. On normal
    days this equals our timetable time exactly (offset 0). On daylight-saving change days, SL's
    clock differs from the GTFS 'noon minus 12h' convention by an hour; measuring the offset
    keeps labels correct without hard-coding DST rules.

    Snapshots are sampled across the whole day: just after midnight the feed can carry a few
    trips with the new day's start_date but the previous day's times (seen in 2023 archives),
    which would otherwise look like a one-day offset. Only offsets of at most 2 hours are
    accepted."""
    diffs = []
    for path in snapshots[:: max(1, len(snapshots) // n_snapshots)]:
        msg = rt.FeedMessage()
        try:
            msg.ParseFromString(path.read_bytes())
        except Exception:
            continue
        for ent in msg.entity:
            tu = ent.trip_update
            if tu.trip.trip_id not in trip_ids or tu.trip.start_date != start_date:
                continue
            for stu in tu.stop_time_update:
                key = (tu.trip.trip_id, stu.stop_sequence)
                if key in sched and stu.HasField("arrival") and stu.arrival.time:
                    diffs.append(stu.arrival.time - stu.arrival.delay - sched[key][1])
    diffs = [d for d in diffs if abs(d) <= 2 * 3600]
    if not diffs:
        return 0
    offset = int(pd.Series(diffs).mode().iloc[0])
    if offset:
        log.info("%s: schedule clock offset %+d s (share matching %.0f%%)", start_date, offset,
                 100 * np.mean(np.array(diffs) == offset))
    return offset


def extract_labels(snapshots: Iterable[Path], static: StaticData, service_date: date) -> pd.DataFrame:
    snapshots = list(snapshots)
    trip_ids = set(static.trips.trip_id)
    start_date = service_date.strftime("%Y%m%d")
    sched = _schedule_lookup(static, service_date)
    offset = _clock_offset(snapshots, sched, trip_ids, start_date)
    if offset:
        sched = {k: (stop, e + offset) for k, (stop, e) in sched.items()}
    seq_by_stop = {(t, stop): s for (t, s), (stop, _) in sched.items()}
    horizons = [h * 60 for h in config.HORIZONS_MIN]

    observed: dict = {}     # key -> (arrival epoch, feed delay)
    sl_pred: dict = {h: {} for h in horizons}
    skipped, cancelled = set(), set()
    n_snap = 0

    for path in snapshots:
        msg = rt.FeedMessage()
        try:
            msg.ParseFromString(path.read_bytes())
        except Exception:  # corrupt snapshot: skip it
            log.warning("could not parse %s", path.name)
            continue
        T = msg.header.timestamp
        n_snap += 1
        for ent in msg.entity:
            if not ent.HasField("trip_update"):
                continue
            tu = ent.trip_update
            trip_id = tu.trip.trip_id
            if trip_id not in trip_ids or tu.trip.start_date != start_date:
                continue
            if tu.trip.schedule_relationship == CANCELED:
                cancelled.add(trip_id)
                continue
            for stu in tu.stop_time_update:
                seq = stu.stop_sequence if stu.HasField("stop_sequence") else seq_by_stop.get((trip_id, stu.stop_id))
                key = (trip_id, seq)
                if key not in sched:
                    continue
                if stu.schedule_relationship == SKIPPED:
                    skipped.add(key)
                    continue
                ev = stop_event(stu)
                if ev is None:
                    continue
                t = ev.time
                if t <= T:
                    observed[key] = (t, ev.delay)
                win = sched[key][1] - sched[key][1] % WIN_S
                for h in horizons:
                    if T <= win - h:
                        sl_pred[h][key] = t

    log.info("%s: %d snapshots, %d observed stop arrivals, %d cancelled trips",
             service_date, n_snap, len(observed), len(cancelled))
    if not observed:
        return pd.DataFrame()

    keys = [k for k in observed if k not in skipped and k[0] not in cancelled]
    df = pd.DataFrame(keys, columns=["trip_id", "stop_sequence"])
    df["stop_id"] = [sched[k][0] for k in keys]
    df["scheduled_ts"] = np.array([sched[k][1] for k in keys], dtype="int64")
    df["actual_ts"] = np.array([observed[k][0] for k in keys], dtype="int64")
    df["feed_delay_s"] = [observed[k][1] for k in keys]
    df["delay_s"] = df.actual_ts - df.scheduled_ts
    for h, m in zip(horizons, config.HORIZONS_MIN):
        pred = np.array([sl_pred[h].get(k, np.nan) for k in keys], dtype="float64")
        df[f"sl_pred_delay_{m}"] = pred - df.scheduled_ts
    df = df.merge(static.trips[["trip_id", "line", "direction_id"]], on="trip_id", how="left")
    df["service_date"] = service_date.isoformat()

    n0 = len(df)
    df = df[(df.delay_s >= config.MIN_DELAY_S) & (df.delay_s <= config.MAX_DELAY_S)]
    if n0 - len(df):
        log.info("dropped %d rows with implausible delays", n0 - len(df))
    return df.reset_index(drop=True)

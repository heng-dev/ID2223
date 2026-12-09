"""Live GTFS-Realtime TripUpdates for SL from Trafiklab GTFS Regional."""
import time

import pandas as pd
import requests
from google.transit import gtfs_realtime_pb2 as rt

from sl_delay import config

CANCELED = rt.TripDescriptor.CANCELED
SKIPPED = rt.TripUpdate.StopTimeUpdate.SKIPPED


def stop_event(stu):
    """The arrival of a stop time update, or its departure if there is no arrival; None if
    the stop is skipped or has no time."""
    if stu.schedule_relationship == SKIPPED:
        return None
    ev = stu.arrival if stu.HasField("arrival") else (stu.departure if stu.HasField("departure") else None)
    return ev if ev is not None and ev.time else None


def fetch() -> rt.FeedMessage:
    # The API refuses requests that do not accept compressed responses.
    for attempt in range(3):
        r = requests.get(config.GTFS_RT_URL, params={"key": config.env("TRAFIKLAB_RT_KEY")},
                         headers={"Accept-Encoding": "gzip, deflate"}, timeout=60)
        if r.status_code == 200:
            msg = rt.FeedMessage()
            msg.ParseFromString(r.content)  # requests decompresses gzip transparently
            return msg
        if r.status_code not in (429, 500, 502, 503, 504):
            break
        time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"GTFS-RT HTTP {r.status_code}: {r.text[:200]}")


def observed_arrivals(msg: rt.FeedMessage, trip_map: pd.DataFrame) -> pd.DataFrame:
    """Stops our buses have already passed in this snapshot (arrival time <= snapshot time).

    trip_map: trip_id, line, direction_id for the lines in scope."""
    T = msg.header.timestamp
    lines = dict(zip(trip_map.trip_id, zip(trip_map.line, trip_map.direction_id)))
    rows = []
    for ent in msg.entity:
        if not ent.HasField("trip_update"):
            continue
        tu = ent.trip_update
        info = lines.get(tu.trip.trip_id)
        if info is None or tu.trip.schedule_relationship == CANCELED:
            continue
        for stu in tu.stop_time_update:
            ev = stop_event(stu)
            if ev is None or ev.time > T:
                continue
            rows.append((tu.trip.trip_id, tu.trip.start_date, stu.stop_sequence, stu.stop_id,
                         ev.time - ev.delay, ev.time, ev.delay, info[0], info[1], T))
    return pd.DataFrame(rows, columns=["trip_id", "start_date", "stop_sequence", "stop_id", "scheduled_ts",
                                       "actual_ts", "delay_s", "line", "direction_id", "poll_ts"])

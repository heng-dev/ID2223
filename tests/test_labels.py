"""Label extraction on small synthetic snapshot sequences."""
import sys
from datetime import date
from pathlib import Path

import pandas as pd
from google.transit import gtfs_realtime_pb2 as rt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sl_delay.processing.labels import extract_labels  # noqa: E402
from sl_delay.sources.gtfs_static import StaticData, service_day_reference  # noqa: E402

DAY = date(2026, 11, 18)
REF = service_day_reference(DAY)
SCHED_S = 8 * 3600  # 08:00 local: exactly on a window boundary


def _static():
    trips = pd.DataFrame({"trip_id": ["A", "C"], "route_id": ["r", "r"], "line": ["4", "4"],
                          "direction_id": ["0", "0"], "service_id": ["s", "s"]})
    st = pd.DataFrame({"trip_id": ["A", "A", "C"], "stop_id": ["s1", "s2", "s1"],
                       "stop_sequence": [1, 2, 1], "arr_s": [SCHED_S, SCHED_S + 300, SCHED_S]})
    return StaticData(trips=trips, stop_times=st, stops=pd.DataFrame())


def _snapshot(tmp: Path, T: int, updates: dict, cancelled=()) -> Path:
    """updates: trip_id -> list of (stop_sequence, stop_id, arrival_epoch)."""
    m = rt.FeedMessage()
    m.header.gtfs_realtime_version = "2.0"
    m.header.timestamp = T
    for trip_id, stus in updates.items():
        e = m.entity.add(id=trip_id)
        e.trip_update.trip.trip_id = trip_id
        e.trip_update.trip.start_date = DAY.strftime("%Y%m%d")
        if trip_id in cancelled:
            e.trip_update.trip.schedule_relationship = rt.TripDescriptor.CANCELED
        for seq, stop, t in stus:
            s = e.trip_update.stop_time_update.add(stop_sequence=seq, stop_id=stop)
            s.arrival.time = t
            s.arrival.delay = t - (REF + SCHED_S)
    p = tmp / f"snap-{T}.pb"
    p.write_bytes(m.SerializeToString())
    return p


def test_last_update_after_passing_is_the_label(tmp_path):
    sched = REF + SCHED_S
    snaps = [
        _snapshot(tmp_path, sched - 40 * 60, {"A": [(1, "s1", sched + 30)]}),   # 40 min before: prediction
        _snapshot(tmp_path, sched - 20 * 60, {"A": [(1, "s1", sched + 90)]}),   # 20 min before: prediction
        _snapshot(tmp_path, sched + 100, {"A": [(1, "s1", sched + 95)]}),       # passed: observed 95 s late
        _snapshot(tmp_path, sched + 200, {"A": [(1, "s1", sched + 120)]}),      # corrected: 120 s late
        _snapshot(tmp_path, sched + 900, {"A": [(2, "s2", sched + 1000)]}),     # s1 dropped; s2 still upcoming
    ]
    df = extract_labels(snaps, _static(), DAY).set_index("stop_id")
    assert df.loc["s1", "delay_s"] == 120                 # latest passed value wins
    assert df.loc["s1", "sl_pred_delay_15"] == 90         # last prediction at or before 15 min before window
    assert df.loc["s1", "sl_pred_delay_30"] == 30
    assert "s2" not in df.index                           # never seen as passed -> unobserved


def test_cancelled_trips_are_dropped(tmp_path):
    sched = REF + SCHED_S
    snaps = [_snapshot(tmp_path, sched + 100, {"A": [(1, "s1", sched + 50)], "C": [(1, "s1", sched + 60)]},
                       cancelled={"C"})]
    df = extract_labels(snaps, _static(), DAY)
    assert set(df.trip_id) == {"A"}


def test_schedule_clock_offset_is_detected(tmp_path):
    """On DST-change days SL's schedule clock differs from ours by an hour: labels must follow the feed."""
    sched = REF + SCHED_S
    m = rt.FeedMessage()
    m.header.gtfs_realtime_version = "2.0"
    m.header.timestamp = sched + 3600 + 200
    e = m.entity.add(id="A")
    e.trip_update.trip.trip_id = "A"
    e.trip_update.trip.start_date = DAY.strftime("%Y%m%d")
    s = e.trip_update.stop_time_update.add(stop_sequence=1, stop_id="s1")
    s.arrival.time = sched + 3600 + 90     # SL's scheduled time is one hour later than ours
    s.arrival.delay = 90
    p = tmp_path / "snap.pb"
    p.write_bytes(m.SerializeToString())
    df = extract_labels([p], _static(), DAY)
    assert df.loc[0, "delay_s"] == 90

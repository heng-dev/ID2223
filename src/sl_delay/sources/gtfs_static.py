"""Static GTFS: restrict to our lines and compute scheduled arrival times as UTC epochs."""
import math
import zipfile
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path

import pandas as pd

from sl_delay import config


@dataclass
class StaticData:
    trips: pd.DataFrame        # trip_id, route_id, line, direction_id, service_id
    stop_times: pd.DataFrame   # trip_id, stop_id, stop_sequence, arr_s (seconds after service-day reference)
    stops: pd.DataFrame        # stop_id, stop_name, stop_lat, stop_lon, dist_tcentralen_km


def _gtfs_seconds(hms: pd.Series) -> pd.Series:
    parts = hms.str.split(":", expand=True).astype(int)
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


def _haversine_km(lat, lon, lat0, lon0):
    r = 6371.0
    p1, p2 = lat.map(math.radians), math.radians(lat0)
    dphi = (lat - lat0).map(math.radians)
    dl = (lon - lon0).map(math.radians)
    a = (dphi / 2).map(math.sin) ** 2 + p1.map(math.cos) * math.cos(p2) * (dl / 2).map(math.sin) ** 2
    return 2 * r * a.map(lambda x: math.asin(math.sqrt(x)))


def load(zip_path: Path, lines=config.LINES, route_desc=config.ROUTE_DESC) -> StaticData:
    z = zipfile.ZipFile(zip_path)
    routes = pd.read_csv(z.open("routes.txt"), dtype=str)
    routes = routes[routes.route_short_name.isin(lines) & (routes.route_desc == route_desc)]
    trips = pd.read_csv(z.open("trips.txt"), dtype=str)
    trips = trips[trips.route_id.isin(routes.route_id)].merge(
        routes[["route_id", "route_short_name"]], on="route_id").rename(columns={"route_short_name": "line"})
    trips = trips[["trip_id", "route_id", "line", "direction_id", "service_id"]]

    st = pd.read_csv(z.open("stop_times.txt"), dtype=str,
                     usecols=["trip_id", "arrival_time", "stop_id", "stop_sequence"])
    st = st[st.trip_id.isin(trips.trip_id)].copy()
    st["stop_sequence"] = st.stop_sequence.astype(int)
    st["arr_s"] = _gtfs_seconds(st.arrival_time)
    st = st.drop(columns="arrival_time")

    stops = pd.read_csv(z.open("stops.txt"), dtype=str)
    stops = stops[stops.stop_id.isin(st.stop_id)][["stop_id", "stop_name", "stop_lat", "stop_lon"]].copy()
    stops["stop_lat"] = stops.stop_lat.astype(float)
    stops["stop_lon"] = stops.stop_lon.astype(float)
    stops["dist_tcentralen_km"] = _haversine_km(stops.stop_lat, stops.stop_lon, *config.T_CENTRALEN_LATLON)
    return StaticData(trips=trips, stop_times=st, stops=stops)


def service_day_reference(service_date: date) -> int:
    """GTFS times count from 'noon minus 12h' local time on the service day (handles DST days)."""
    noon = datetime.combine(service_date, time(12), tzinfo=config.TZ)
    return int((noon - timedelta(hours=12)).timestamp())


def active_service_ids(zip_path: Path, day: date) -> set:
    """Service ids running on a day (calendar.txt ranges plus calendar_dates.txt exceptions)."""
    z = zipfile.ZipFile(zip_path)
    ymd = day.strftime("%Y%m%d")
    active = set()
    if "calendar.txt" in z.namelist():
        cal = pd.read_csv(z.open("calendar.txt"), dtype=str)
        if len(cal):
            dow = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"][day.weekday()]
            active = set(cal[(cal.start_date <= ymd) & (cal.end_date >= ymd) & (cal[dow] == "1")].service_id)
    cd = pd.read_csv(z.open("calendar_dates.txt"), dtype=str)
    cd = cd[cd.date == ymd]
    active |= set(cd[cd.exception_type == "1"].service_id)
    active -= set(cd[cd.exception_type == "2"].service_id)
    return active


def scheduled_counts(zip_path: Path, static: StaticData, day: date) -> pd.DataFrame:
    """Number of scheduled arrivals per (series_id, 15-min window) on a service day."""
    trips = static.trips[static.trips.service_id.isin(active_service_ids(zip_path, day))]
    from sl_delay.processing.windows import series_id
    st = static.stop_times.merge(trips[["trip_id", "line", "direction_id"]], on="trip_id")
    st["window_ts"] = (service_day_reference(day) + st.arr_s) // config.WINDOW_S * config.WINDOW_S
    st["series_id"] = series_id(st.line, st.direction_id, st.stop_id)
    return st.groupby(["series_id", "window_ts"]).size().rename("n_scheduled").reset_index()


def scheduled_per_line(zip_path: Path, static: StaticData, day: date) -> pd.Series:
    """Number of scheduled stop arrivals per line on a service day."""
    trips = static.trips[static.trips.service_id.isin(active_service_ids(zip_path, day))]
    st = static.stop_times.merge(trips[["trip_id", "line"]], on="trip_id")
    return st.groupby("line").size()


def scheduled_trips(zip_path: Path, static: StaticData, day: date) -> pd.DataFrame:
    """Every scheduled stop arrival on a service day: trip_id, start_date (YYYYMMDD, as in the
    realtime feed), line, direction_id, stop_id, stop_sequence, scheduled_ts (UTC epoch)."""
    trips = static.trips[static.trips.service_id.isin(active_service_ids(zip_path, day))]
    st = static.stop_times.merge(trips[["trip_id", "line", "direction_id"]], on="trip_id")
    st["scheduled_ts"] = service_day_reference(day) + st.arr_s
    st["start_date"] = day.strftime("%Y%m%d")
    return st[["trip_id", "start_date", "line", "direction_id", "stop_id", "stop_sequence", "scheduled_ts"]]

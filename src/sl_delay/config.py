"""Project-wide settings. Change scope here (lines, dates) without touching pipeline code."""
import os
from datetime import date
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("SL_DATA_DIR", ROOT / "data"))

TZ = ZoneInfo("Europe/Stockholm")

# Scope: inner-city blue bus lines. Matched on route_short_name AND route_desc,
# because SL reuses short names for other modes (e.g. Waxholmsbolaget ferries 2, 3, 4).
OPERATOR = "sl"
LINES = ["1", "2", "3", "4", "6"]
ROUTE_DESC = "blåbuss"

# Historical backfill period (autumn timetable).
HISTORY_START = date(2026, 8, 24)
HISTORY_END = date(2026, 12, 6)

# Forecasting setup.
WINDOW_MINUTES = 15         # 5-min windows were 48% empty in the one-day test; 15-min only 3%
HORIZONS_MIN = [15, 30]          # forecast lead times
DELAY_THRESHOLD_S = 180          # "significantly delayed"

# Swedish public holidays and common days off (helgdagar/aftnar) for the project period.
# Listed here instead of using the `holidays` package, whose dateutil 4 requirement conflicts
# with the hopsworks client.
HOLIDAYS = {
    date(2026, 6, 6), date(2026, 6, 19), date(2026, 6, 20),   # national day, midsummer
    date(2026, 10, 31),                                        # All Saints' Day
    date(2026, 12, 24), date(2026, 12, 25), date(2026, 12, 26), date(2026, 12, 31),
    date(2027, 1, 1), date(2027, 1, 6),                        # New Year, Epiphany
    date(2027, 3, 26), date(2027, 3, 28), date(2027, 3, 29),   # Easter
    date(2027, 5, 1), date(2027, 5, 6),                        # May Day, Ascension
}

# Label cleaning: delays outside this range are treated as data errors.
MIN_DELAY_S = -15 * 60
MAX_DELAY_S = 60 * 60

# T-Centralen (bus stops around Vasagatan/Centralen), for distance features.
T_CENTRALEN_LATLON = (59.3313, 18.0597)

# SMHI meteorological observations: column -> (parameter id, station id).
# 98230 = Stockholm-Observatoriekullen A (central). It has no wind sensor, so wind comes
# from 97200 = Stockholm-Bromma Flygplats (about 7 km west).
SMHI_SERIES = {
    "temp_c": (1, 98230),        # air temperature, hourly
    "precip_mm": (7, 98230),     # precipitation, hourly sum
    "snow_depth_m": (8, 98230),  # snow depth, daily (forward-filled to hours)
    "wind_ms": (4, 97200),       # wind speed, hourly
}

KODA_BASE = "https://api.koda.trafiklab.se/KoDa/api/v2"
GTFS_RT_URL = "https://opendata.samtrafiken.se/gtfs-rt/sl/TripUpdates.pb"
GTFS_STATIC_URL = "https://opendata.samtrafiken.se/gtfs/sl/sl.zip"


def env(name: str) -> str:
    """Read a secret from the environment, falling back to the local .env file."""
    if name not in os.environ:
        env_file = ROOT / ".env"
        if env_file.exists():
            from dotenv import load_dotenv
            load_dotenv(env_file)
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"Missing secret {name} (set it in .env or as a GitHub secret)")
    return value

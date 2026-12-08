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

# Label cleaning: delays outside this range are treated as data errors.
MIN_DELAY_S = -15 * 60
MAX_DELAY_S = 60 * 60

# T-Centralen (bus stops around Vasagatan/Centralen), for distance features.
T_CENTRALEN_LATLON = (59.3313, 18.0597)

# SMHI meteorological observations. Station 98230 = Stockholm-Observatoriekullen A.
SMHI_STATION = 98230
SMHI_PARAMS = {
    "temp_c": 1,          # air temperature, hourly instantaneous
    "wind_ms": 4,         # wind speed, 10-min mean, hourly
    "precip_mm": 7,       # precipitation, hourly sum
    "snow_depth_m": 8,    # snow depth, daily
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

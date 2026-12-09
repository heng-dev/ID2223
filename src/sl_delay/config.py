"""Project-wide settings. Change scope here (lines, dates) without touching pipeline code."""
import os
from datetime import date, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("SL_DATA_DIR", ROOT / "data"))

TZ = ZoneInfo("Europe/Stockholm")

# Scope: SL's blue buses: the inner-city lines and the suburban trunk lines (17x). Matched on
# route_short_name AND route_desc, because SL reuses short names for other modes (e.g.
# Waxholmsbolaget ferries 2, 3, 4). Express variants (176E, 677X, ...) are left out.
OPERATOR = "sl"
INNER_CITY_LINES = ["1", "2", "3", "4", "6"]
TRUNK_LINES = ["172", "173", "175", "176", "177", "178", "179"]   # 175 started in 2026
LINES = INNER_CITY_LINES + TRUNK_LINES
ROUTE_DESC = "blåbuss"

# Historical backfill period: every day, including summers and Christmas periods (the live
# service runs over Christmas). KoDa archives SL's realtime feed back to at least 2023.
HISTORY_START = date(2023, 9, 1)
HISTORY_END = date(2026, 12, 8)

# Forecasting setup.
WINDOW_MINUTES = 15         # 5-min windows were 48% empty in the one-day test; 15-min only 3%
WINDOW_S = WINDOW_MINUTES * 60
HORIZONS_MIN = [15, 30]          # forecast lead times
DELAY_THRESHOLD_S = 180          # "significantly delayed"


def _easter(year: int) -> date:
    """Gregorian Easter Sunday (anonymous Gregorian algorithm)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = divmod(b, 4)
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l_ = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l_) // 451
    month, day = divmod(h + l_ - 7 * m + 114, 31)
    return date(year, month, day + 1)


def _first_weekday_on_or_after(d: date, weekday: int) -> date:
    return d + timedelta(days=(weekday - d.weekday()) % 7)


def swedish_holidays(year: int) -> set:
    """Public holidays plus the eves SL runs a holiday timetable on (midsummer, Christmas and
    New Year's eve). Listed here instead of using the `holidays` package, whose dateutil 4
    requirement conflicts with the hopsworks client."""
    easter = _easter(year)
    midsummer_eve = _first_weekday_on_or_after(date(year, 6, 19), 4)      # Friday 19-25 June
    all_saints = _first_weekday_on_or_after(date(year, 10, 31), 5)        # Saturday 31 Oct-6 Nov
    return {
        date(year, 1, 1), date(year, 1, 6),
        easter - timedelta(days=2), easter, easter + timedelta(days=1),  # Good Friday .. Easter Monday
        date(year, 5, 1), easter + timedelta(days=39),                    # May Day, Ascension
        date(year, 6, 6), midsummer_eve, midsummer_eve + timedelta(days=1),
        all_saints,
        date(year, 12, 24), date(year, 12, 25), date(year, 12, 26), date(year, 12, 31),
    }


HOLIDAYS = set().union(*(swedish_holidays(y) for y in range(2023, 2028)))


def is_school_break(d: date) -> bool:
    """Stockholm school breaks, when SL runs reduced 'lov' timetables and travel patterns change:
    Christmas (21 Dec-6 Jan), sports week (ISO week 9), Easter (the week after Easter Sunday),
    summer (mid-June to mid-August) and autumn (ISO week 44). Approximate: exact dates vary by
    a few days between years and municipalities."""
    week = d.isocalendar().week
    if (d.month == 12 and d.day >= 21) or (d.month == 1 and d.day <= 6):
        return True
    if week in (9, 44):
        return True
    easter = _easter(d.year)
    if easter + timedelta(days=1) <= d <= easter + timedelta(days=7):
        return True
    return date(d.year, 6, 15) <= d <= date(d.year, 8, 15)


# Label cleaning: delays outside this range are treated as data errors.
MIN_DELAY_S = -15 * 60
MAX_DELAY_S = 60 * 60

# T-Centralen (bus stops around Vasagatan/Centralen), for distance features.
T_CENTRALEN_LATLON = (59.3313, 18.0597)

# SMHI meteorological observations: column -> (parameter id, stations in priority order; gaps
# in the first are filled from the next). 98230 = Stockholm-Observatoriekullen A (central; no
# wind sensor, precipitation from 2024, snow depth from Feb 2025). Fallbacks: 97200 Bromma
# (wind, 7 km W), 97100 Tullinge (precipitation, 20 km SW), 98210 Stockholm manual station (snow
# until Mar 2024), 97160 Norsborg (snow, 18 km SW).
SMHI_SERIES = {
    "temp_c": (1, [98230]),                     # air temperature, hourly
    "precip_mm": (7, [98230, 97100]),           # precipitation, hourly sum
    "snow_depth_m": (8, [98230, 98210, 97160]),  # snow depth, daily (forward-filled to hours)
    "wind_ms": (4, [97200]),                    # wind speed, hourly
}

KODA_BASE = "https://api.koda.trafiklab.se/KoDa/api/v2"
GTFS_RT_URL = "https://opendata.samtrafiken.se/gtfs-rt/sl/TripUpdates.pb"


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

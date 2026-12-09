"""Date list for the backfill workflow's job matrix, as JSON.

    python pipelines/backfill_dates.py [START] [END] [D1,D2,...]

Empty START/END default to config.HISTORY_START/HISTORY_END; an explicit list wins.
"""
import json
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sl_delay import config  # noqa: E402

if __name__ == "__main__":
    args = sys.argv[1:] + [""] * 3
    start, end, explicit = args[:3]
    if explicit.strip():
        print(json.dumps([d.strip() for d in explicit.split(",") if d.strip()]))
    else:
        first = date.fromisoformat(start) if start else config.HISTORY_START
        last = date.fromisoformat(end) if end else config.HISTORY_END
        print(json.dumps([(first + timedelta(d)).isoformat() for d in range((last - first).days + 1)]))

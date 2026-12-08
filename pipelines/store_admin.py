"""Feature store housekeeping used by the workflows.

    python pipelines/store_admin.py setup         # create feature groups if missing
    python pipelines/store_admin.py materialize   # write pending rows to the offline store
    python pipelines/store_admin.py dates START END   # print the backfill date list as JSON
"""
import json
import logging
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sl_delay import config  # noqa: E402

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cmd = sys.argv[1]
    if cmd == "dates":
        start = date.fromisoformat(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] else config.HISTORY_START
        end = date.fromisoformat(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] else config.HISTORY_END
        print(json.dumps([(start + timedelta(d)).isoformat() for d in range((end - start).days + 1)]))
    elif cmd in ("setup", "materialize"):
        from sl_delay.store import fs
        if cmd == "setup":
            # The schema is created by the first insert (done once from a laptop run of
            # backfill_day.py); this check fails early if the group is missing.
            fg = fs.arrivals_fg()
            if fg.id is None:
                raise SystemExit("sl_arrivals does not exist yet: run backfill_day.py once without --local")
            print("feature groups ready")
        else:
            fs.materialize_arrivals()
    else:
        raise SystemExit(f"unknown command {cmd}")

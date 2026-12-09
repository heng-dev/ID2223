"""Trip-level features: only observations known at the forecast origin are used."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sl_delay.processing.trips import trip_features  # noqa: E402

W = 1_800_000_000 // 900 * 900          # a window start (08:00 say)


def test_only_observations_before_origin_count():
    targets = pd.DataFrame({"trip_id": ["A", "B"], "start_date": "20261118", "line": "4", "direction_id": "0",
                            "stop_id": "X", "scheduled_ts": [W + 60, W + 300]})
    obs = pd.DataFrame({
        "trip_id": ["A", "A", "B"], "start_date": "20261118",
        "actual_ts": [W - 1500, W - 1200, W + 10],      # A seen at -25 and -20 min, B only after W
        "delay_s": [60, 120, 999]})
    f = trip_features(targets, obs).set_index("window_ts").iloc[0]
    # Lead 15 (origin W - 15 min): A's latest observation (-20 min, 120 s); B not yet seen.
    assert f.trip_delay_15 == 120 and f.trip_seen_15 == 0.5 and f.trip_age_15 == 300
    # Lead 30 (origin W - 30 min): nothing observed yet.
    assert pd.isna(f.trip_delay_30) and f.trip_seen_30 == 0


def test_same_trip_id_on_another_day_is_not_used():
    targets = pd.DataFrame({"trip_id": ["A"], "start_date": "20261118", "line": "4", "direction_id": "0",
                            "stop_id": "X", "scheduled_ts": [W + 60]})
    obs = pd.DataFrame({"trip_id": ["A"], "start_date": "20261117", "actual_ts": [W - 1200], "delay_s": [120]})
    f = trip_features(targets, obs).iloc[0]
    assert pd.isna(f.trip_delay_15) and f.trip_seen_15 == 0

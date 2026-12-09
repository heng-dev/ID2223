"""Long-running live loop for GitHub Actions: poll every 5 minutes, forecast every 15.

GitHub's cron trigger is unreliable for frequent schedules (runs are delayed by hours or
dropped), so instead one job runs this loop for most of the 6-hour job limit and the workflow
then starts its own successor (see .github/workflows/live_service.yml).

Timing matches the old cron schedules: inference at minutes 1/16/31/46 (just after each window
boundary; inference.py also polls the feed itself), live polls at the other 5-minute marks.
Each step runs in a fresh process, so a crash in one step does not stop the loop.

    python pipelines/live_service.py --minutes 340
"""
import argparse
import logging
import subprocess
import sys
import time
from pathlib import Path

log = logging.getLogger("live_service")
HERE = Path(__file__).resolve().parent
STEP_S = 300          # one action every 5 minutes
OFFSET_S = 60         # at hh:01, hh:06, ...
STEP_TIMEOUT_S = 280  # a step never runs into the next slot


def next_slot(now: float) -> float:
    return ((now - OFFSET_S) // STEP_S + 1) * STEP_S + OFFSET_S


def run(script: str) -> None:
    t0 = time.time()
    try:
        r = subprocess.run([sys.executable, str(HERE / script)], timeout=STEP_TIMEOUT_S)
        log.info("%s exited %d after %.0fs", script, r.returncode, time.time() - t0)
    except subprocess.TimeoutExpired:
        log.warning("%s timed out after %ds", script, STEP_TIMEOUT_S)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=340, help="stop starting new steps after this long")
    a = ap.parse_args()
    stop_at = time.time() + a.minutes * 60
    while True:
        slot = next_slot(time.time())
        if slot > stop_at:
            break
        time.sleep(max(0.0, slot - time.time()))
        minute = int(slot // 60) % 60
        run("inference.py" if minute % 15 == 1 else "live_poll.py")
    log.info("done")

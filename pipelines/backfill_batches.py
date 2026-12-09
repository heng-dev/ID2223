"""Run the KoDa backfill workflow over a long period, one batch of days at a time.

GitHub allows at most 256 jobs in one workflow matrix, and the feature-store-writer
concurrency group keeps only one waiting run (extra ones are cancelled), so batches are
started one after another: start a batch, wait for it to finish, start the next.

    python pipelines/backfill_batches.py 2023-09-01 2026-12-08 --days 200
    python pipelines/backfill_batches.py 2023-09-01 2026-12-08 --days 200 --skip 2   # resume

Needs the GitHub CLI (gh), signed in to the repository. Writes progress to stdout.
"""
import argparse
import json
import subprocess
import time
from datetime import date, datetime, timedelta, timezone

WORKFLOW = "backfill.yml"


def gh(*args: str) -> str:
    return subprocess.run(["gh", *args], check=True, capture_output=True, text=True).stdout


def start_batch(first: date, last: date) -> int:
    """Dispatch the workflow and return the id of the run it created."""
    started = datetime.now(timezone.utc) - timedelta(seconds=5)
    gh("workflow", "run", WORKFLOW, "-f", f"start={first}", "-f", f"end={last}")
    for _ in range(60):
        time.sleep(10)
        runs = json.loads(gh("run", "list", "--workflow", WORKFLOW, "--event", "workflow_dispatch",
                             "--limit", "5", "--json", "databaseId,createdAt"))
        new = [r for r in runs if datetime.fromisoformat(r["createdAt"].replace("Z", "+00:00")) >= started]
        if new:
            return new[0]["databaseId"]
    raise RuntimeError("the dispatched run did not appear")


def wait(run_id: int) -> dict:
    while True:
        run = json.loads(gh("run", "view", str(run_id), "--json", "status,conclusion,jobs"))
        if run["status"] == "completed":
            return run
        time.sleep(120)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("start", type=date.fromisoformat)
    ap.add_argument("end", type=date.fromisoformat)
    ap.add_argument("--days", type=int, default=200, help="days per batch (at most 256)")
    ap.add_argument("--skip", type=int, default=0, help="batches to skip (to resume)")
    a = ap.parse_args()

    batches, first = [], a.start
    while first <= a.end:
        last = min(first + timedelta(days=a.days - 1), a.end)
        batches.append((first, last))
        first = last + timedelta(days=1)
    print(f"{len(batches)} batches", flush=True)

    for i, (first, last) in enumerate(batches):
        if i < a.skip:
            continue
        t0 = time.time()
        run_id = start_batch(first, last)
        print(f"[{datetime.now():%H:%M}] batch {i + 1}/{len(batches)} {first}..{last}: run {run_id}", flush=True)
        run = wait(run_id)
        days = [j for j in run["jobs"] if j["name"].startswith("process-day")]
        failed = sorted(j["name"].split("(")[-1].rstrip(")").strip() for j in days if j["conclusion"] != "success")
        load = next((j["conclusion"] for j in run["jobs"] if j["name"] == "load"), "missing")
        print(f"[{datetime.now():%H:%M}] batch {i + 1} done in {(time.time() - t0) / 60:.0f} min: "
              f"{len(days) - len(failed)}/{len(days)} days ok, load {load}; failed days: {','.join(failed) or '-'}",
              flush=True)
    print("ALL BATCHES DONE", flush=True)

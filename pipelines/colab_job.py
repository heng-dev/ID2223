"""Chronos-2 evaluation on a Google Colab GPU, handed over through Hopsworks file storage.

    python pipelines/colab_job.py export     # locally: upload the forecast inputs and LightGBM results
    python pipelines/colab_job.py run        # Colab: evaluate Chronos-2, upload the results
    python pipelines/colab_job.py collect    # locally: download the results into data/results

Hopsworks folders: Resources/sl_training/input and Resources/sl_training/output.
"""
import argparse
import logging
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sl_delay import config  # noqa: E402

log = logging.getLogger("colab_job")
HERE = Path(__file__).resolve().parent
REMOTE = "Resources/sl_training"
CACHE, RESULTS = config.DATA_DIR / "cache", config.DATA_DIR / "results"
# Free Colab's 12.7 GB of RAM cannot hold the full feature grid, so only the slice Chronos-2
# forecasts from (one week of context plus the test weeks) is uploaded.
FM_GRID = CACHE / "foundation_grid.parquet"
INPUT_FILES = {CACHE: [FM_GRID.name], RESULTS: ["test_predictions.parquet", "metrics.csv"]}
FOUNDATION_RUNS = [("amazon/chronos-2", False), ("amazon/chronos-2", True)]  # (model, with covariates)


def py(script: str, *args: str) -> None:
    cmd = [sys.executable, str(HERE / script), *args]
    log.info("running %s", " ".join(cmd[1:]))
    subprocess.run(cmd, check=True)


def export() -> None:
    """Upload the grid slice Chronos-2 needs and the LightGBM test predictions."""
    from sl_delay.store import live
    py("foundation_eval.py", "--cache", str(CACHE), "--save-grid", str(FM_GRID))
    staging = config.DATA_DIR / "colab_input"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    for folder, names in INPUT_FILES.items():
        for name in names:
            if (folder / name).exists():
                shutil.copy(folder / name, staging / name)
            else:
                log.warning("%s not found; not uploaded", folder / name)
    live.upload_dir(staging, f"{REMOTE}/input")
    shutil.rmtree(staging)


def run(every: int) -> None:
    import torch
    from sl_delay.store import live
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("device: %s%s", device, f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else "")
    staging = config.DATA_DIR / "colab_input"
    live.download_dir(f"{REMOTE}/input", staging)
    for folder, names in INPUT_FILES.items():
        folder.mkdir(parents=True, exist_ok=True)
        for name in names:
            if (staging / name).exists():
                shutil.move(str(staging / name), folder / name)
            else:
                log.warning("%s was not uploaded", name)

    out = config.DATA_DIR / "colab_output"

    def upload():
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        for p in RESULTS.glob("*"):
            shutil.copy(p, out / p.name)
        live.upload_dir(out, f"{REMOTE}/output")

    for model, cov in FOUNDATION_RUNS:
        try:
            py("foundation_eval.py", "--model", model, "--device", device, "--grid", str(FM_GRID),
               "--every", str(every), *(["--covariates"] if cov else []))
        except subprocess.CalledProcessError as e:
            log.warning("%s failed: %s", model, e)
        upload()


def collect() -> None:
    from sl_delay.store import live
    out = config.DATA_DIR / "colab_output"
    live.download_dir(f"{REMOTE}/output", out)
    for p in out.glob("foundation_*"):
        shutil.copy(p, RESULTS / p.name)
    for p in out.glob("metrics_foundation.csv"):
        shutil.copy(p, RESULTS / p.name)
    log.info("results in %s", RESULTS)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["export", "run", "collect"])
    ap.add_argument("--every", type=int, default=4, help="forecast origin every N windows")
    a = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    if a.stage == "export":
        export()
    elif a.stage == "run":
        run(a.every)
    else:
        collect()

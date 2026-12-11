"""GPU work on Google Colab, handed over through the Hopsworks project's file storage.

    python pipelines/colab_job.py export     # Mac or GitHub: upload the training data and LightGBM results
    python pipelines/colab_job.py export --results-only   # after a LightGBM retrain
    python pipelines/colab_job.py run        # Colab: TFT training + foundation models, upload results
    python pipelines/colab_job.py collect    # Mac: download the results into data/

Hopsworks folders: Resources/sl_training/input (cache + results from the Mac) and
Resources/sl_training/output (results, metrics and the TFT checkpoint from Colab). The TFT is
also registered in the Model Registry from Colab.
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
CACHE, RESULTS, MODELS = config.DATA_DIR / "cache", config.DATA_DIR / "results", config.DATA_DIR / "models"
# Free Colab has 12.7 GB of RAM, too little for the full feature grid (~30 GB). So the Mac
# prepares only what each Colab step needs: the TFT's input (last 180 days, float32) and the
# grid slice the foundation models forecast from (one week of context + the test weeks).
TFT_FRAME, FM_GRID = CACHE / "tft_frame.parquet", CACHE / "foundation_grid.parquet"
INPUT_FILES = {CACHE: [TFT_FRAME.name, FM_GRID.name],
               RESULTS: ["test_predictions.parquet", "metrics.csv"]}
FOUNDATION_RUNS = [  # (model, with covariates)
    ("amazon/chronos-2", False), ("amazon/chronos-2", True),
    ("amazon/chronos-3-base", False), ("amazon/chronos-3-base", True)]


def py(script: str, *args: str) -> None:
    cmd = [sys.executable, str(HERE / script), *args]
    log.info("running %s", " ".join(cmd[1:]))
    subprocess.run(cmd, check=True)


def export(results_only: bool) -> None:
    """Upload the training data and the LightGBM results. Files are overwritten one by one, so
    --results-only refreshes the results after a retrain and leaves the uploaded data in place."""
    from sl_delay.store import live
    if not results_only:
        py("train.py", "--part", "tft", "--cache", str(CACHE), "--save-tft-frame", str(TFT_FRAME))
        py("foundation_eval.py", "--cache", str(CACHE), "--save-grid", str(FM_GRID))
    staging = config.DATA_DIR / "colab_input"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    for folder, names in INPUT_FILES.items():
        if results_only and folder != RESULTS:
            continue
        for name in names:
            if (folder / name).exists():
                shutil.copy(folder / name, staging / name)
            else:
                log.warning("%s not found; not uploaded", folder / name)
    live.upload_dir(staging, f"{REMOTE}/input")
    shutil.rmtree(staging)


def run(epochs: int, batches: int, register: bool, foundation_every: int) -> None:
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
                log.warning("%s was not uploaded from the Mac", name)

    out = config.DATA_DIR / "colab_output"

    def upload():
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        for p in list(RESULTS.glob("*")) + list(MODELS.glob("tft*.ckpt")):
            shutil.copy(p, out / p.name)
        live.upload_dir(out, f"{REMOTE}/output")

    args = ["--part", "tft", "--tft-frame", str(TFT_FRAME), "--tft-epochs", str(epochs), "--tft-patience", "0",
            "--tft-batch-size", "1024", "--tft-batches", str(batches), "--tft-workers", "2"]
    if epochs > 0:
        py("train.py", *args, *(["--register"] if register else []))
        upload()                          # keep the TFT results even if a later step fails
    for model, cov in FOUNDATION_RUNS:
        try:
            py("foundation_eval.py", "--model", model, "--device", device, "--grid", str(FM_GRID),
               "--every", str(foundation_every), *(["--covariates"] if cov else []))
        except subprocess.CalledProcessError as e:
            log.warning("%s failed: %s", model, e)
        upload()


def collect() -> None:
    from sl_delay.store import live
    out = config.DATA_DIR / "colab_output"
    live.download_dir(f"{REMOTE}/output", out)
    for p in out.glob("*"):
        shutil.copy(p, (MODELS if p.suffix == ".ckpt" else RESULTS) / p.name)
    log.info("results in %s, checkpoint in %s", RESULTS, MODELS)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["export", "run", "collect"])
    ap.add_argument("--tft-epochs", type=int, default=8, help="0 = skip the TFT (foundation models only)")
    ap.add_argument("--tft-batches", type=int, default=4000, help="batches of 1024 per epoch; 0 = all")
    ap.add_argument("--register", action="store_true", help="register the TFT in the Model Registry")
    ap.add_argument("--foundation-every", type=int, default=4, help="forecast origin every N windows")
    ap.add_argument("--results-only", action="store_true", help="export: upload only the LightGBM results")
    a = ap.parse_args()
    MODELS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    if a.stage == "export":
        export(a.results_only)
    elif a.stage == "run":
        run(a.tft_epochs, a.tft_batches, a.register, a.foundation_every)
    else:
        collect()

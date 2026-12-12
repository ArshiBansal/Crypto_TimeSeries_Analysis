"""
scripts/prepare_data.py

Provisioning script for notebook stages 01-04.

Produces processed Parquet data and model/evaluation artifacts (baselines and
tree forecasts, volatility/regime/anomaly/change-point diagnostics, and
walk-forward/metric exports) as implemented in the notebooks.

Usage
-----
    python scripts/prepare_data.py [--full] [--no-notebooks]

By default this runs a streaming/sample audit path in notebook 01 logic as
configured there. Pass --full to run notebooks as-is for fuller materialization.

The script does not modify Java/Spark/Python path configuration; it reads
paths and settings from configs/pipeline.yaml and notebook/config code.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.manifest import write_run_manifest
from src.paths import resolve_configured_path

CONFIG_PATH = PROJECT_ROOT / "configs" / "pipeline.yaml"


def _read_config() -> dict:
    with CONFIG_PATH.open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def _ensure_dirs(config: dict) -> None:
    directories = (
        resolve_configured_path(config, "artifacts", "processed_dir", PROJECT_ROOT),
        resolve_configured_path(config, "artifacts", "base_dir", PROJECT_ROOT),
        resolve_configured_path(config, "artifacts", "models_dir", PROJECT_ROOT),
        resolve_configured_path(config, "artifacts", "scalers_dir", PROJECT_ROOT),
        resolve_configured_path(config, "artifacts", "encoders_dir", PROJECT_ROOT),
        resolve_configured_path(config, "reports", "base_dir", PROJECT_ROOT),
        resolve_configured_path(config, "reports", "metrics_dir", PROJECT_ROOT),
        resolve_configured_path(config, "reports", "figures_dir", PROJECT_ROOT),
    )
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


def _check_python() -> None:
    if sys.version_info < (3, 10):  # noqa: UP036
        raise RuntimeError("Python 3.10 or newer is required.")


def _check_dependencies(run_notebooks: bool) -> None:
    import importlib.util

    required = ["yaml"]
    if run_notebooks:
        required.extend(["datasets", "pyspark", "jupyter", "nbconvert"])
    missing = [name for name in required if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError(
            "Missing required dependencies: "
            + ", ".join(missing)
            + ". Install the project's research requirements with "
            "`python -m pip install -r requirements-research.txt`."
        )


def _run_notebooks(full_dataset: bool, sample_rows: int | None) -> None:
    notebooks = [
        "notebooks/01_data_pipeline.ipynb",
        "notebooks/02_feature_engineering.ipynb",
        "notebooks/03_modelling.ipynb",
        "notebooks/04_evaluation_and_export.ipynb",
    ]
    notebook_env = os.environ.copy()
    notebook_env["PIPELINE_FULL_DATASET"] = "1" if full_dataset else "0"
    notebook_env["PIPELINE_RUN_STARTED_NS"] = str(time.time_ns())
    if sample_rows is not None:
        notebook_env["PIPELINE_SAMPLE_ROWS"] = str(sample_rows)
    else:
        notebook_env.pop("PIPELINE_SAMPLE_ROWS", None)
    for nb in notebooks:
        print(f"\n{'='*60}\n  Running {nb} ...\n{'='*60}")
        result = subprocess.run(
            [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace", str(PROJECT_ROOT / nb)],
            cwd=str(PROJECT_ROOT),
            env=notebook_env,
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(f"Notebook {nb} failed with exit code {result.returncode}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build prepared data, model outputs, and a reproducibility manifest."
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Materialize the full remote dataset instead of the configured sample.",
    )
    parser.add_argument(
        "--sample-rows",
        type=int,
        help="Override the configured streaming sample size (ignored with --full).",
    )
    parser.add_argument("--no-notebooks", action="store_true", help="Only create directories; do not execute notebooks.")
    args = parser.parse_args()

    _check_python()
    if args.sample_rows is not None and args.sample_rows < 1:
        parser.error("--sample-rows must be a positive integer.")
    if args.full and args.sample_rows is not None:
        parser.error("--full and --sample-rows cannot be used together.")
    _check_dependencies(not args.no_notebooks)
    config = _read_config()
    _ensure_dirs(config)

    if args.no_notebooks:
        print("Directories created. Skipping notebook execution.")
        return

    print(
        "Provisioning "
        + ("the full dataset" if args.full else "a configured sample")
        + "..."
    )
    _run_notebooks(args.full, args.sample_rows)
    manifest_path = write_run_manifest(PROJECT_ROOT, CONFIG_PATH)
    print(f"\nRun manifest saved → {manifest_path}")
    print("Done. Run `streamlit run Home.py` to launch the dashboard.")


if __name__ == "__main__":
    main()

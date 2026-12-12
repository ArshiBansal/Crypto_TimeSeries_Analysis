<div align="center">

<img src="assets/dashboard-banner.svg" alt="Bitcoin market analytics dashboard illustration" width="100%">

# Bitcoin Market Intelligence

### Risk-first exploration of historical BTC market data

[![Python](https://img.shields.io/badge/Python-3.10%2B-526F8F?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![App](https://img.shields.io/badge/App-Streamlit-527C83?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Data](https://img.shields.io/badge/Data-Parquet-6675A8?style=flat-square)](https://parquet.apache.org/)
[![Tests](https://img.shields.io/badge/Tests-pytest-587F70?style=flat-square)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-587F70?style=flat-square)](LICENSE)

*Historical analysis · No live feeds · No trade execution*

</div>

---

> “Measure uncertainty before you measure performance.”
>
> This project is a research workspace for exploring Bitcoin market history—not a source of trading signals.

<span style="background-color: #DCE7F4; color: #263445; padding: 0.15em 0.35em; border-radius: 4px;">Past-only features · Chronological evaluation · Risk-first interpretation</span>

## Contents

- [Project focus](#project-focus)
- [Analysis areas](#analysis-areas)
- [Data and notebook workflow](#data-and-notebook-workflow)
- [Dashboard](#dashboard)
- [Quick start](#quick-start)
- [Data source and provenance](#data-source-and-provenance)
- [Artifacts and reproducibility](#artifacts-and-reproducibility)
- [Validation](#validation)
- [Project structure](#project-structure)
- [Documentation](#documentation)
- [Contributing and security](#contributing-and-security)
- [License](#license)

## Project focus

Explore historical BTC market data through volatility, market regimes, anomalies, change points, and carefully benchmarked short-horizon forecasts.

Forecasts are compared with **naive and regularized-linear baselines** and checked with chronological or walk-forward evaluation. MAE and RMSE are primary measures; **sMAPE is diagnostic only** because returns can be close to zero.

> [!IMPORTANT]
> <ins>Historical data only</ins>. This project does not provide investment advice, trading recommendations, or future-performance guarantees.

## Analysis areas

| Area | Methods and outputs |
|:--|:--|
| **Forecast evaluation** | Persistence and ridge/linear baselines, ARIMA benchmark, LightGBM and CatBoost. MAE/RMSE, directional accuracy, correlation/IC, MASE, naive-scaled MAE, and Diebold–Mariano diagnostics where available. |
| **Volatility and risk** | Rolling and realized-volatility proxies, Student-t GARCH, QLIKE/MAE comparisons, drawdowns, volatility regimes, and term-structure views. |
| **Market regimes** | GMM/HMM states with log-likelihood, BIC, state shares, persistence, switches, transition summaries, and regime-conditioned features. States are exploratory—not ground truth. |
| **Anomalies and breaks** | Isolation Forest scores, threshold sensitivity, CUSUM change points, Matrix Profile motifs/discords, and pre/post summaries. |
| **Explainability and diagnostics** | SHAP importance, beeswarm/dependence views, residual distributions and Q-Q plots, feature relationships, and distribution summaries. |

## Data and notebook workflow

Run the notebooks in order, or use the provisioning script to execute them and write a run manifest. The default pipeline uses a bounded 50,000-row streaming sample; `--full` requests the complete configured source split.

```mermaid
flowchart LR
    HF[(Historical BTC data<br/>Hugging Face)] --> N1[01 · Ingest and audit]
    N1 --> CLEAN[(Cleaned Parquet)]
    CLEAN --> N2[02 · Features and time split]
    N2 --> PARTS[(Train · Validation · Test)]
    PARTS --> N3[03 · Models and diagnostics]
    N3 --> N4[04 · Evaluation and export]
    N4 --> OUT[(Metrics · Models · Figures)]

    CLEAN --> APP[Streamlit dashboard]
    PARTS --> APP
    OUT --> APP
```

| Notebook | Responsibility |
|:--|:--|
| [`01_data_pipeline.ipynb`](notebooks/01_data_pipeline.ipynb) | Load and audit historical data, standardize timestamps, clean bars, report gaps, and export cleaned data. |
| [`02_feature_engineering.ipynb`](notebooks/02_feature_engineering.ipynb) | Build past-only features and chronological train/validation/test partitions. |
| [`03_modelling.ipynb`](notebooks/03_modelling.ipynb) | Evaluate baselines and tree models; generate volatility, regime, anomaly, and change-point diagnostics. |
| [`04_evaluation_and_export.ipynb`](notebooks/04_evaluation_and_export.ipynb) | Consolidate metrics, inspect residuals, log experiments, and report artifact readiness. |

### Run the research pipeline

```bash
python -m pip install -r requirements-research.txt
python scripts/prepare_data.py --full
```

`--no-notebooks` only creates the output directories. Spark-backed processing needs Java compatible with the installed PySpark version. Set `JAVA_HOME` in the environment rather than editing a machine-specific path into the project configuration.

## Dashboard

Launch the Streamlit app after preparing local data:

```bash
streamlit run Home.py
```

| Page | Explore |
|:--|:--|
| **Home** | Workspace overview and selected market window. |
| **Data Lab** | Feature distributions, relationships, and data-quality summaries. |
| **Forecasting** | Forecast replay, benchmark metrics, residuals, SHAP, and feature analysis. |
| **Volatility** | Rolling/conditional volatility, regimes, and drawdown diagnostics. |
| **Regimes** | GMM/HMM state summaries, transitions, persistence, and feature views. |
| **Anomalies** | Score timelines, market context, threshold sensitivity, and Matrix Profile exports. |
| **Change Points** | Change-point timelines and pre/post-change summaries. |

The app reads local Parquet data from `processed/` and optional exports from `artifacts/` and `reports/`. See [`DEPLOYMENT.md`](DEPLOYMENT.md) for deployment details and the page-by-page artifact requirements.

## Quick start

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run Home.py
```

The dashboard dependencies are intentionally smaller than the research environment. Research-only tools—including Spark, Hugging Face Datasets, `statsmodels`, `arch`, `stumpy`, `ruptures`, and SHAP—are listed in `requirements-research.txt`.

Open the repository folder in VS Code. The workspace recommends the Python, Pylance, and Jupyter extensions and includes Tasks for tests, the dashboard, and sample/full pipeline runs. Tasks use the selected `python` on PATH; no editor-specific interpreter path or extra project technology is installed.

To run the research pipeline, install the research requirements and execute the default sample:

```powershell
python -m pip install -r requirements-research.txt
python scripts/prepare_data.py
```

Use `python scripts/prepare_data.py --full` for all available rows or `--sample-rows 10000` for a smaller check. Optional environment variables documented in [`configs/.env.example`](configs/.env.example) select Java/Spark settings, dataset revisions, and external output directories. Paths are not loaded from `.env` automatically; set them in the shell or VS Code environment before launching.

## Data source and provenance

The pipeline fetches its primary BTC-USDT dataset from [Hugging Face](https://huggingface.co/datasets/WinkingFace/CryptoLM-Bitcoin-BTC-USDT), using the configured `train` split and a 50,000-row sample by default. Pass `--full` to materialize the complete split. The secondary `klines_spot` source is configured but not used in the primary notebook flow. The configured source revision defaults to `main`; set `HF_DATASET_REVISION` to select another Hub branch, tag, or commit. Downloads are not included in this repository; a pipeline run requires access to the remote source.

One recorded audit covers 800,000 one-minute bars from 2017-08-18 to 2020-05-14 and reports gaps in the series. These figures describe that run only; check generated `processed/audit_meta.yaml` after refreshing the data. Review the upstream dataset's license and terms before redistribution. The repository's MIT license applies to project code, not external data.

## Artifacts and reproducibility

Prepared data and model outputs are **not bundled**. Generated directories and files are git-ignored; regenerate them after changing source code, configuration, or notebooks. Successful runs write `processed/run_manifest.json` with the source revision, Git revision, Python and key package versions, configuration/dependency/code fingerprints, and generated-file metadata. The dashboard warns when the manifest is missing, malformed, or no longer matches the current source, configuration, or outputs.

| Output group | Examples |
|:--|:--|
| **Processed data** | `btc_cleaned.parquet`, `btc_features.parquet`, chronological split files, and `split_meta.yaml`. |
| **Model artifacts** | Forecast models, `regime_scaler.pkl`, GARCH volatility, anomaly scores, change points, and Matrix Profile exports. |
| **Reports** | Forecast metrics, walk-forward summaries, regime diagnostics, and generated figures. |

Optional dashboard exports may be absent until the relevant notebook stage has run. The pages explain when an artifact is unavailable.

> [!WARNING]
> Load only trusted serialized `joblib`/pickle artifacts: deserializing untrusted files can execute code.

## Validation

Run the unit tests from the repository root:

```bash
python -m pytest -q
```

The suite exercises Spark forward-horizon targets and timestamp cleaning when PySpark/Java are available, pandas and Spark chronological split boundaries with horizon purging, dashboard cache/schema behavior, and manifest validation. It does not require the remote dataset and does not replace a full notebook run or page-by-page validation against freshly generated artifacts.

> [!CAUTION]
> A notebook can finish while optional model sections are skipped because of convergence, memory, or data-alignment problems. Inspect notebook outputs and artifact timestamps; see [limitations](limitation.md#observed-validation-gaps).

## Project structure

| Path | Purpose |
|:--|:--|
| `Home.py`, `pages/` | Streamlit dashboard entry point and analysis pages. |
| `src/data/` | Dataset loading, timestamp cleaning, profiling, and Spark setup. |
| `src/features/` | Return, volatility, volume, market-structure, and target feature engineering. |
| `src/models/` | Chronological splitting, baselines, model wrappers, and evaluation. |
| `src/visualisation/` | Reusable figures for notebook analyses. |
| `notebooks/` | Ordered ingestion, feature, modeling, and evaluation workflow. |
| `configs/pipeline.yaml` | Dataset, Spark, feature, split, model, and output configuration. |
| `tests/` | Focused pytest suite. |
| `processed/`, `artifacts/`, `reports/` | Generated local data, models, figures, and metrics (not committed). |

## Documentation

- [Methodology](methodology.md) — data workflow, features, time splits, models, and metric definitions.
- [Limitations](limitation.md) — data caveats, statistical assumptions, recorded run failures, and safe interpretation.
- [Deployment guide](DEPLOYMENT.md) — dashboard artifact requirements and deployment steps.
- [Configuration](configs/pipeline.yaml) — editable pipeline defaults.

## Contributing and security

Contributions should preserve chronological evaluation, include focused tests for behavior changes, and avoid committing generated datasets or credentials. Run `python -m pytest -q` before submitting changes. This repository does not currently include separate contribution, code-of-conduct, or security-reporting policy files; do not put credentials or sensitive data in issues or pull requests.

## License

Distributed under the [MIT License](LICENSE).

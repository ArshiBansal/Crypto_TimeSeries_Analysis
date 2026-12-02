<div align="center">

<img src="assets/dashboard-banner.svg" alt="Bitcoin market analytics dashboard illustration" width="100%">

# Bitcoin Market Intelligence

### Risk-first exploration of historical BTC market data

[![Python](https://img.shields.io/badge/Python-3.10%2B-526F8F?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![App](https://img.shields.io/badge/App-Streamlit-527C83?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Data](https://img.shields.io/badge/Data-Parquet-6675A8?style=flat-square)](https://parquet.apache.org/)
[![Tests](https://img.shields.io/badge/Tests-22%20passing-587F70?style=flat-square)](tests/)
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
- [Artifacts and reproducibility](#artifacts-and-reproducibility)
- [Methodology and limitations](#methodology-and-limitations)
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

Run the notebooks in order. The diagram shows the main path from input data to the dashboard exports.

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

`--no-notebooks` only creates the output directories. Spark-backed processing needs a compatible Java installation; see [`configs/pipeline.yaml`](configs/pipeline.yaml) for the configured Java path and Spark settings.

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

## Artifacts and reproducibility

Prepared data and model outputs are **not bundled**. Generated directories and files are git-ignored; regenerate them after changing source code, configuration, or notebooks.

| Output group | Examples |
|:--|:--|
| **Processed data** | `btc_cleaned.parquet`, `btc_features.parquet`, chronological split files, and `split_meta.yaml`. |
| **Model artifacts** | Forecast models, `regime_scaler.pkl`, GARCH volatility, anomaly scores, change points, and Matrix Profile exports. |
| **Reports** | Forecast metrics, walk-forward summaries, regime diagnostics, and generated figures. |

Optional dashboard exports may be absent until the relevant notebook stage has run. The pages explain when an artifact is unavailable.

> [!WARNING]
> Load only trusted serialized `joblib`/pickle artifacts: deserializing untrusted files can execute code.

## Methodology and limitations

- Feature windows are designed to use past observations; forecast targets use future returns.
- Train/validation/test partitions are chronological—**never randomly shuffled**.
- Model performance should be compared with simple baselines and checked across time.
- Regime labels and anomaly scores are model-dependent exploratory summaries, not verified market events.
- ~~A single metric or model output is enough to assess a strategy.~~ Use multiple diagnostics and treat all conclusions as uncertain.

The dashboard is for research and education. **Nothing here is investment, trading, or financial advice.**

## License

Distributed under the [MIT License](LICENSE).

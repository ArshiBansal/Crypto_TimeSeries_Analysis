# Methodology

This document describes the implemented research workflow in [`notebooks/`](notebooks/) and `src/`. Defaults come from [`configs/pipeline.yaml`](configs/pipeline.yaml); regenerate outputs after changing data, code, or configuration.

> [!NOTE]
> The notebooks fetch the configured primary dataset from Hugging Face when run. They are not an immutable data snapshot; the source, split, and available rows may change over time.

## 1. Data source and audit

The configured primary source is [`WinkingFace/CryptoLM-Bitcoin-BTC-USDT`](https://huggingface.co/datasets/WinkingFace/CryptoLM-Bitcoin-BTC-USDT), split `train`. Notebook 01 materializes up to 800,000 rows for this run. A second source, `lanasx3/crypto-market-datasets` (`klines_spot`), is present in configuration but is not used by the four-notebook primary workflow.

Notebook 01 identifies the timestamp field, checks nulls and duplicate records, standardizes timestamps, sorts observations, and reports intervals greater than the expected candle spacing. For OHLCV data, the cleaning helper discards rows without timestamps and rows where every available OHLCV field is null.

The checked-in notebook outputs record one observed sample of 800,000 one-minute bars from 2017-08-18 through 2020-05-14 and report 1,014 gaps larger than 60 seconds. These are **run-specific audit results**, not guaranteed properties of a future download. Inspect the newly generated `processed/audit_meta.yaml` and gap report for the data actually used.

The notebooks download/read data in memory and write project outputs under `processed/`, `artifacts/`, and `reports/`. These generated files are git-ignored; they are not shipped with the source repository.

## 2. Feature construction and target

Notebook 02 selects timestamp and raw market fields used by the feature pipeline; supplied indicator columns are excluded from model features. This avoids treating precomputed provider indicators as trusted inputs.

Configured bar-count features include:

| Feature family | Implemented examples |
|:--|:--|
| Returns | Simple and log returns; lagged log returns at configured lags. |
| Rolling statistics | Past-only rolling return and volatility statistics over configured windows. |
| OHLC volatility proxies | Parkinson and Garman–Klass estimates when OHLC fields are present. |
| Volume/activity | Rolling volume, volume surprise, lagged volume, trade-count averages, and taker imbalance when source columns exist. |
| Market structure | Price range, rolling drawdown, momentum, and a lag-based trend-slope proxy. |

Defaults are rolling windows of 7, 14, 30, and 60 bars, return lags of 1, 2, 3, 5, and 10 bars, and a one-bar target horizon. Rolling features use the current observation and prior observations only. The target is `F.lead(log_return, horizon)`: for a one-bar horizon, the label at time *t* is the next bar's close-to-close log return. Rows without a future label are removed.

The feature pipeline computes an annualization factor from the observed candle interval in the notebook. Interpret annualized values in the context of that interval and the chosen convention.

## 3. Time split and model fitting

Observations are sorted by timestamp and split contiguously, using 70% train, 15% validation, and 15% test by default. The validation partition supports model selection/early stopping; the final test partition is held out for reporting. For a multi-bar target horizon, the notebook purges target-overlap rows at partition boundaries.

Forecasting methods in notebook 03 include:

- Persistence/naive forecast and ridge regression baselines.
- ARIMA(1,0,1) as a diagnostic benchmark.
- LightGBM and CatBoost regressors, with scalers fit on training data and validation data used for early stopping.
- Expanding-window walk-forward validation for the ridge baseline and a naive comparator.

Risk and exploratory analyses include Student-t GARCH(1,1), GMM/HMM regime models, Isolation Forest, CUSUM change-point detection, and a Matrix Profile with a configured 30-bar window. Applicability depends on optional packages, input shape, available memory, and successful model convergence. A notebook can complete while an optional section is explicitly skipped; inspect each cell's output before treating its artifact as current.

## 4. Evaluation

Forecast evaluation reports MAE, RMSE, directional accuracy, Pearson correlation (labeled IC in parts of the dashboard), MASE, naive-scaled MAE, and sMAPE. MAE/RMSE and comparison to naive/linear baselines should be interpreted together. sMAPE is diagnostic only for near-zero returns. MASE uses a one-step naive scale; if no training series is supplied, the implementation derives that scale from the evaluation series.

The Diebold–Mariano-style helper uses a HAC-free normal approximation to the loss differential. Treat it as a lightweight diagnostic, not formal significance evidence for serially dependent forecast errors.

Volatility evaluation reports MAE, RMSE, and the QLIKE-like expression implemented in `src/models/evaluator.py`, using strictly positive aligned pairs. Regime, anomaly, and change-point outputs are unsupervised or exploratory unless an independently validated labeled dataset is provided.

## 5. Reproduce the workflow

From the repository root, install research dependencies and execute notebooks in sequence:

```powershell
python -m pip install -r requirements-research.txt
python scripts/prepare_data.py --full
```

The helper executes notebooks 01–04. Spark-backed processing needs a compatible Java installation (PySpark 4.x supports Java 17 or 21); check the `spark.java_home` setting in `configs/pipeline.yaml` and adjust it for the local machine. `python scripts/prepare_data.py --no-notebooks` creates directories only.

For code tests, use:

```powershell
python -m pytest -q
```

The tests cover selected evaluator, feature-pipeline, and chronological-split behavior. They are not a substitute for re-running the data pipeline or checking generated artifacts.

## Related documentation

- [Project overview and quick start](README.md)
- [Limitations, data caveats, and known validation gaps](limitation.md)
- [Dashboard deployment and required artifacts](DEPLOYMENT.md)
- [Pipeline configuration](configs/pipeline.yaml)

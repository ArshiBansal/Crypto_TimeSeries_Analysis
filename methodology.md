# Methodology

This document describes the implemented research workflow in [`notebooks/`](notebooks/) and `src/`. Defaults come from [`configs/pipeline.yaml`](configs/pipeline.yaml); regenerate outputs after changing data, code, or configuration.

> [!NOTE]
> The notebooks fetch the configured primary dataset from Hugging Face when run. They are not an immutable data snapshot; the source, split, and available rows may change over time.

## 1. Data source and audit

The configured primary source is [`WinkingFace/CryptoLM-Bitcoin-BTC-USDT`](https://huggingface.co/datasets/WinkingFace/CryptoLM-Bitcoin-BTC-USDT), split `train`, revision `main` by default. Notebook 01 streams a 50,000-row sample by default; `python scripts/prepare_data.py --full` materializes the full configured split, and `--sample-rows N` selects another bounded sample size. Set `HF_DATASET_REVISION` to select a Hub branch, tag, or commit. A second source, `lanasx3/crypto-market-datasets` (`klines_spot`), is present in configuration but is not used by the four-notebook primary workflow.

Notebook 01 identifies the timestamp field, checks nulls and duplicate records, normalizes timestamps to UTC, sorts observations, and reports intervals greater than the expected candle spacing. Duplicate timestamps are reduced deterministically after timestamp normalization; rows without timestamps and rows where every available OHLCV field is null are discarded.

The previously recorded 800,000-row audit covered one-minute bars from 2017-08-18 through 2020-05-14 and reported 1,014 gaps larger than 60 seconds. These are **run-specific audit results**, not guaranteed properties of a future download. Inspect the newly generated `processed/audit_meta.yaml` and gap report for the data actually used.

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

Defaults are rolling windows of 7, 14, 30, and 60 bars, return lags of 1, 2, 3, 5, and 10 bars, and a one-bar target horizon. Rolling features use the current observation and prior observations only. The target is the cumulative forward return `log(close[t + horizon] / close[t])`; therefore a multi-bar horizon spans exactly that many rows rather than selecting only the final one-bar return. Rows without a valid future close are removed.

The feature pipeline computes an annualization factor from the observed candle interval in the notebook. Interpret annualized values in the context of that interval and the chosen convention.

## 3. Time split and model fitting

Observations must have unique, non-null timestamps. The splitter sorts rows and assigns rank-based contiguous 70% train, 15% validation, and 15% test partitions by default. It removes the final `target_horizon` rows from train and validation so their labels cannot cross into the following partition. The validation partition supports model selection/early stopping; the final test partition is held out for reporting. The same split implementation handles pandas and Spark DataFrames.

Forecasting methods in notebook 03 include:

- Persistence/naive forecast and ridge regression baselines.
- ARIMA(1,0,1) as a diagnostic benchmark.
- LightGBM and CatBoost regressors, with scalers fit on training data and validation data used for early stopping.
- Expanding-window walk-forward validation for the ridge baseline and a naive comparator.

Risk and exploratory analyses include Student-t GARCH(1,1), GMM/HMM regime models, Isolation Forest, CUSUM change-point detection, and a Matrix Profile with a configured 30-bar window. Regime/anomaly fitting defaults to at most 50,000 training rows, and full-data scoring is batched to limit temporary arrays. GARCH returns are scaled to unit standard deviation before fitting and converted back to return units; non-converged fits fail explicitly. Applicability still depends on optional packages, input shape, available memory, and successful convergence. GMM/HMM and other advanced analyses are optional; their notebook cells report skips, while the final evaluation cell fails rather than declaring completion if required data, benchmark metrics, or tree forecast exports are absent or stale.

## 4. Evaluation

Forecast evaluation reports MAE, RMSE, directional accuracy, Pearson correlation (labeled IC in parts of the dashboard), MASE, naive-scaled MAE, and sMAPE. MAE/RMSE and comparison to naive/linear baselines should be interpreted together. sMAPE is diagnostic only for near-zero returns. MASE uses a one-step naive scale; if no training series is supplied, the implementation derives that scale from the evaluation series.

The Diebold–Mariano-style helper uses a HAC-free normal approximation to the loss differential. Treat it as a lightweight diagnostic, not formal significance evidence for serially dependent forecast errors.

Volatility evaluation reports MAE, RMSE, and the QLIKE-like expression implemented in `src/models/evaluator.py`, using strictly positive aligned pairs. Regime, anomaly, and change-point outputs are unsupervised or exploratory unless an independently validated labeled dataset is provided.

## 5. Reproduce the workflow

From the repository root, install research dependencies and execute notebooks in sequence:

```powershell
python -m pip install -r requirements-research.txt
python scripts/prepare_data.py
```

The helper executes notebooks 01–04 on a 50,000-row sample and writes `processed/run_manifest.json` only after successful completion. Use `--full` for the full source split, or `--sample-rows N` for another bounded sample. The manifest records configured dataset revision, Git/Python/package versions, configuration/dependency/code fingerprints, and output file metadata. The dashboard compares the manifest against current inputs and warns about stale or unverifiable artifacts. Spark-backed processing uses `JAVA_HOME` from the environment (or the optional `spark.java_home` setting); no machine-specific Java path is stored in the repository. `python scripts/prepare_data.py --no-notebooks` creates directories only.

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

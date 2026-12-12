# Deploying the Streamlit dashboard

The dashboard entry point is the repository-root `Home.py`. Streamlit discovers
the analysis pages from the sibling `pages/` directory.

## Required files and folders

The app reads prepared Parquet data from `processed/` and optional exported
artifacts from `artifacts/` and `reports/` (all git-ignored, not bundled).
The dashboard declares a prepared timestamped Parquet dataset as its global
required input; the other exports below are page-specific optional artifacts.
Each optional CSV loader validates the columns it needs and displays a clear
error instead of silently treating malformed data as a valid result.

- **Minimum for analytics:** at least one readable Parquet file with a
  timestamp column in `processed/` (e.g. `btc_features.parquet`).
- **Forecasting (`pages/2_Forecasting.py`):** `processed/split_meta.yaml` and
  LightGBM/CatBoost artifacts in `artifacts/models/` (`lgbm_return.pkl`,
  `catboost_return.pkl`); optional exports `reports/metrics/walk_forward_summary.json`,
  `artifacts/models/*_test_predictions.csv`. **New:** SHAP explainability tab
  (requires `shap>=0.44.0` and tree-based models).
- **Volatility (`pages/3_Volatility.py`):** `artifacts/models/garch_cond_vol.csv`
  (optional realized-vol comparison uses overlapping feature columns).
  **New:** Volatility regime analysis (GMM clustering) and term structure views.
- **Regimes (`pages/4_Regimes.py`):** GMM/HMM `.pkl` in `artifacts/models/`,
  `artifacts/scalers/regime_scaler.pkl`, `processed/split_meta.yaml`; optional
  `reports/metrics/regime_diagnostics.json`. **New:** Gaussian component visualizations,
  transition persistence/duration, regime sequence analysis.
- **Anomalies (`pages/5_Anomalies.py`):** `artifacts/models/anomaly_scores.csv`;
  optional `artifacts/models/matrix_profile.csv` and `matrix_profile_meta.json`.
  **New:** Distribution analysis (ECDF, violin), anomaly clustering, matrix profile density.
- **Change points (`pages/6_ChangePoints.py`):** `artifacts/models/changepoints.csv`.
  **New:** Pre/post statistical tests (t-test, Mann-Whitney), shift visualization,
  penalty/model distributions.

Pages degrade gracefully when data/artifacts are missing, but analyses are only
meaningful with artifacts regenerated from the current code and notebooks.
`processed/run_manifest.json` is written after a successful scripted run. It
records the dataset source/revision, Git/Python/package versions, configuration
and dependency fingerprints, source-code fingerprint, and generated-file
metadata. The sidebar warns when the manifest is absent, invalid, or stale;
optional exports remain optional and are listed when unavailable.

## Regenerating artifacts (local/research environment)

Install research dependencies and run the notebook pipeline in order
`01_data_pipeline` → `02_feature_engineering` → `03_modelling` → `04_evaluation_and_export`,
or use the helper:

```bash
python -m pip install -r requirements-research.txt
python scripts/prepare_data.py
```

Notes:
- `--no-notebooks` only creates directories.
- The default uses the configured 50,000-row streaming sample. Use
  `--sample-rows N` for another bounded sample or `--full` to load the full
  source split. `--full` and `--sample-rows` are mutually exclusive.
- Spark uses the active `JAVA_HOME` environment variable or the optional
  `spark.java_home` config setting. `SPARK_MASTER`,
  `SPARK_DRIVER_MEMORY`, `SPARK_EXECUTOR_MEMORY`, and
  `SPARK_SQL_SHUFFLE_PARTITIONS` are optional environment overrides; see
  [`configs/.env.example`](configs/.env.example).
- `PROCESSED_DIR`, `ARTIFACTS_DIR`, and `REPORTS_DIR` can relocate generated
  outputs. Set them in the process environment before running the pipeline or
  dashboard. The project does not automatically load `.env` files.
- Re-run regeneration after changes to data schema, features, models, configs,
  or notebooks. The run manifest detects code, configuration, dependency, and
  output changes; an old run manifest does not make old outputs current.

## Streamlit Community Cloud

1. Push the application source to a GitHub repository.
2. Set **Main file path** to `Home.py` and use Python 3.10+.
3. Provision `processed/`, required `artifacts/`, and any `reports/metrics`/figure
   exports **before** deploying (the app does not download them). Options:
   - Regenerate locally and publish versioned artifacts via controlled object
     storage or a persistent data store approved by your hosting platform.
   - Avoid committing large generated files to git unless size/terms permit;
     review `.gitignore`.
4. Add credentials via Streamlit app secrets or the platform secret manager.
   Never commit `.streamlit/secrets.toml` or secrets in source.
5. Validate each page that depends on optional artifacts after deploy.

## Local dashboard check

```bash
python -m pip install -r requirements.txt
python -m streamlit run Home.py
```

## Operational notes

- Use the smallest dependency set for deployment; research/notebook deps are in
  `requirements-research.txt` (includes optional `statsmodels`, `arch`, `stumpy`,
  `ruptures`, `shap`, Spark/HF/MLflow stack).
- Load only trusted serialized artifacts (`pickle`/`joblib` can execute code).
- Short-horizon BTC return forecasts are noisy; treat walk-forward/baseline
  comparisons and risk/diagnostic views as primary decision context.
- Check dataset terms and redistribution permissions before hosting source data.

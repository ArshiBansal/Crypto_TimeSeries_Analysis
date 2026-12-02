# Limitations and interpretation

This project is an exploratory historical-data and model-evaluation workspace. Its charts and model outputs describe a particular dataset, feature set, implementation, and run; they do not establish a profitable strategy or predict future market behavior.

## Data limitations

- **External, mutable source:** the primary dataset is fetched from Hugging Face at run time, not vendored or version-pinned here. Changes to the remote dataset, schema, split, or access policy can change results or break ingestion.
- **Finite historical window:** notebook 01 materializes at most 800,000 rows by default. One recorded run covers minute bars from August 2017 through May 2020; it does not represent current market conditions.
- **Missing intervals:** the recorded audit found 1,014 gaps longer than 60 seconds. Rolling features count rows/bars, not elapsed time, so bars separated by a gap are not necessarily equally spaced in clock time.
- **No tick/order-book data:** the recorded primary sample has candles and no tick-driven inputs. Microstructure analyses requiring trades, bids/asks, or order-book depth are out of scope unless new data is sourced and validated.
- **Provider fields and provenance:** the raw source includes precomputed indicators, but the feature notebook limits the modeling input to selected raw market fields. Verify upstream definitions, licensing, redistribution terms, and timestamp semantics before publishing or combining data.
- **No bundled generated data:** processed datasets, models, figures, and metrics are ignored by Git. A clean checkout needs a successful pipeline run to reproduce data-dependent views.

## Modeling and statistical limitations

- **Noisy target:** one-bar returns are highly variable. Near-zero targets make sMAPE unstable, and small numerical differences in MAE/RMSE do not imply useful forecasts.
- **Single temporal holdout:** a chronological 70/15/15 split gives one regime-specific view of performance. The included walk-forward workflow is limited (primarily to ridge and a naive comparator); it is not broad evidence of stability across market eras.
- **Feature and label assumptions:** feature windows use past rows, and the future log-return target is created with `lead`. Row-based windows do not account for the duration of data gaps. Avoid changing target horizons without rechecking split-boundary purging and feature/label alignment.
- **Metric caveats:** directional accuracy ignores zero actual/predicted values. Correlation is not profitability. MASE and naive-scaled error depend on their chosen naive scales. The Diebold–Mariano helper uses a HAC-free normal approximation and does not correct for serial correlation or multiple comparisons.
- **Volatility conventions:** rolling, range-based, and GARCH volatility estimates rely on different assumptions and annualization choices. They are not interchangeable measures of risk. The QLIKE-like score in the implementation should be interpreted as the code's diagnostic rather than assumed to be a fully specified inferential test.
- **Unsupervised outputs:** GMM/HMM states, Isolation Forest scores, Matrix Profile discords, and CUSUM breakpoints depend on features, parameters, sample, and random/model behavior. No anomaly or regime labels are ground truth without independent validation.
- **Model fitting is fallible:** optimizers can fail to converge; high-dimensional models can exhaust available memory; optional analyses can be skipped while a notebook continues. A successful notebook process exit alone does not prove that every model or export was produced.

## Observed validation gaps

The checked-in notebook outputs for one 800,000-row run show several optional modeling sections skipped in that environment:

| Analysis | Recorded outcome | Interpretation |
|:--|:--|:--|
| GARCH vs. realized-volatility comparison | Merge failed because the timestamp columns had incompatible timezone dtypes. A convergence/scaling warning was also reported during fitting. | The conditional-volatility artifact may exist, but the aligned comparison was not completed in that run. |
| GMM, HMM, Isolation Forest | Fitting was skipped after memory-allocation failures on the large training arrays. | Do not assume fresh regime or anomaly artifacts exist just because earlier exports are present. |
| Tree-model test predictions | Metrics were printed, then LightGBM/CatBoost prediction export reported a pandas index mismatch. | Forecast metrics may have been recorded while test-prediction CSVs were not produced or refreshed. |

These are environment- and run-specific recorded failures, not universal statements about all machines. Re-run the affected notebook cells after addressing timestamp normalization, prediction-index alignment, available memory, and GARCH convergence/scaling. Confirm the timestamp and modification time of each artifact before using it.

## Operational, compatibility, and security limits

- The research pipeline requires network access to the configured Hugging Face source and a compatible Java/Spark setup. PySpark 4.x supports Java 17 or 21; Java 25 is not supported by the configured PySpark release line.
- `requirements.txt` and `requirements-research.txt` specify minimum versions rather than a fully locked environment. Different dependency versions can change numerical behavior or APIs.
- Streamlit pages may render without optional exports, but this reduces available analyses. Use [`DEPLOYMENT.md`](DEPLOYMENT.md) for page-specific artifact requirements.
- Joblib/pickle artifacts must be trusted because loading untrusted serialized objects can execute code.
- The MIT license covers this repository's code; it does not grant rights to the external dataset, hosted services, or third-party packages.

## Responsible use

Use the results for research and education only. Independently validate data, assumptions, and model behavior before drawing conclusions. **This project is not investment, financial, or trading advice.**

## Related documentation

- [Project overview and quick start](README.md)
- [Implemented workflow and evaluation methods](methodology.md)
- [Dashboard deployment and required artifacts](DEPLOYMENT.md)

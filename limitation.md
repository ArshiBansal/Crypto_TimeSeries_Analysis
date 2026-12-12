# Limitations and interpretation

This project is an exploratory historical-data and model-evaluation workspace. Its charts and model outputs describe a particular dataset, feature set, implementation, and run; they do not establish a profitable strategy or predict future market behavior.

## Data limitations

- **External, mutable source:** the primary dataset is fetched from Hugging Face at run time, not vendored here. The configured revision defaults to the mutable `main` branch; set `HF_DATASET_REVISION` to a commit SHA or immutable tag when available. Changes to the remote dataset, schema, split, or access policy can change results or break ingestion.
- **Finite historical window:** notebook 01 uses a 50,000-row sample by default; `--full` requests the complete source split. A previously recorded 800,000-row run covers minute bars from August 2017 through May 2020; neither it nor the default sample represents current market conditions.
- **Missing intervals:** the recorded audit found 1,014 gaps longer than 60 seconds. Rolling features count rows/bars, not elapsed time, so bars separated by a gap are not necessarily equally spaced in clock time.
- **No tick/order-book data:** the recorded primary sample has candles and no tick-driven inputs. Microstructure analyses requiring trades, bids/asks, or order-book depth are out of scope unless new data is sourced and validated.
- **Provider fields and provenance:** the raw source includes precomputed indicators, but the feature notebook limits the modeling input to selected raw market fields. Verify upstream definitions, licensing, redistribution terms, and timestamp semantics before publishing or combining data.
- **No bundled generated data:** processed datasets, models, figures, and metrics are ignored by Git. A clean checkout needs a successful pipeline run to reproduce data-dependent views. `processed/run_manifest.json` records revision/version fingerprints and output metadata, but it does not archive the remote dataset or guarantee that a remote revision remains available.

## Modeling and statistical limitations

- **Noisy target:** one-bar returns are highly variable. Near-zero targets make sMAPE unstable, and small numerical differences in MAE/RMSE do not imply useful forecasts.
- **Single temporal holdout:** a chronological 70/15/15 split gives one regime-specific view of performance. The included walk-forward workflow is limited (primarily to ridge and a naive comparator); it is not broad evidence of stability across market eras.
- **Feature and label assumptions:** feature windows use past rows, and the target is `log(close[t + horizon] / close[t])`. Row-based windows do not account for the duration of data gaps. The splitter purges `target_horizon` rows from train and validation, but changing target definitions or split logic still requires new boundary tests and refreshed artifacts.
- **Metric caveats:** directional accuracy ignores zero actual/predicted values. Correlation is not profitability. MASE and naive-scaled error depend on their chosen naive scales. The Diebold–Mariano helper uses a HAC-free normal approximation and does not correct for serial correlation or multiple comparisons.
- **Volatility conventions:** rolling, range-based, and GARCH volatility estimates rely on different assumptions and annualization choices. They are not interchangeable measures of risk. The QLIKE-like score in the implementation should be interpreted as the code's diagnostic rather than assumed to be a fully specified inferential test.
- **Unsupervised outputs:** GMM/HMM states, Isolation Forest scores, Matrix Profile discords, and CUSUM breakpoints depend on features, parameters, sample, and random/model behavior. No anomaly or regime labels are ground truth without independent validation.
- **Model fitting is fallible:** optimizers can fail to converge and full-data runs can exhaust available memory. GARCH now scales its input and rejects non-converged fits; regime/anomaly fits use bounded training samples and full-data predictions are batched. Advanced diagnostic sections remain optional and can be skipped. The final notebook cell verifies required outputs and benchmark metrics, but a completed run still does not establish model validity.

## Observed validation gaps

An earlier recorded 800,000-row notebook run exposed several implementation and resource problems:

| Analysis | Recorded outcome | Interpretation |
|:--|:--|:--|
| GARCH vs. realized-volatility comparison | The merge failed on incompatible timezone dtypes; fitting also reported a convergence/scaling warning. | Timestamp normalization, return scaling, and convergence checks have been corrected in code; rerun before relying on new exports. |
| GMM, HMM, Isolation Forest | Large training arrays exceeded available memory. | Training is capped and scoring is batched; model outputs still require a successful fresh run. |
| Tree-model test predictions | LightGBM/CatBoost metrics were recorded, but prediction export hit a pandas index mismatch. | Prediction and timestamp export now use position-aligned arrays; the final notebook gate requires both prediction files and test metrics. |

These are environment- and run-specific historical failures, not universal statements about all machines. The fixes have not been verified by rerunning the remote-data notebooks in this change. A successful `prepare_data.py` run writes a manifest; the dashboard warns if its code/config fingerprints or output metadata no longer match. Optional sections can still fail due to package, memory, or convergence constraints.

## Operational, compatibility, and security limits

- The research pipeline requires network access to the configured Hugging Face source and a compatible Java/Spark setup. `JAVA_HOME` and Spark resource settings are environment-overridable; choose a Java version supported by the installed PySpark release.
- `requirements.txt` and `requirements-research.txt` specify minimum versions rather than a fully locked environment. The run manifest records installed versions of key packages and fingerprints both requirement files, but different environments can still change numerical behavior or APIs.
- Streamlit pages may render without optional exports, but this reduces available analyses. Use [`DEPLOYMENT.md`](DEPLOYMENT.md) for page-specific artifact requirements.
- Joblib/pickle artifacts must be trusted because loading untrusted serialized objects can execute code.
- The MIT license covers this repository's code; it does not grant rights to the external dataset, hosted services, or third-party packages.

## Responsible use

Use the results for research and education only. Independently validate data, assumptions, and model behavior before drawing conclusions. **This project is not investment, financial, or trading advice.**

## Related documentation

- [Project overview and quick start](README.md)
- [Implemented workflow and evaluation methods](methodology.md)
- [Dashboard deployment and required artifacts](DEPLOYMENT.md)

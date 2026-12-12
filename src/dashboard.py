"""Shared data loading, filters, and visual styling for Streamlit pages."""

from __future__ import annotations

import math
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from src.data.manifest import MANIFEST_NAME, validate_run_manifest

ROOT = Path(__file__).resolve().parents[1]


def _configured_dir(environment_name: str, default: str) -> Path:
    configured = Path(os.getenv(environment_name, default)).expanduser()
    return (configured if configured.is_absolute() else ROOT / configured).resolve()


PROCESSED_DIR = _configured_dir("PROCESSED_DIR", "processed")
ARTIFACTS_DIR = _configured_dir("ARTIFACTS_DIR", "artifacts")
REPORTS_DIR = _configured_dir("REPORTS_DIR", "reports")

REQUIRED_ARTIFACTS = {
    "prepared_dataset": {
        "directory": PROCESSED_DIR,
        "pattern": "*.parquet",
        "description": "At least one readable Parquet dataset with a timestamp column.",
    }
}
OPTIONAL_ARTIFACTS = {
    "forecast_metrics": {
        "path": REPORTS_DIR / "metrics" / "forecast_metrics.csv",
        "columns": ("model", "partition", "mae", "rmse"),
    },
    "garch_cond_vol": {
        "path": ARTIFACTS_DIR / "models" / "garch_cond_vol.csv",
        "columns": ("timestamp", "cond_vol"),
    },
    "anomaly_scores": {
        "path": ARTIFACTS_DIR / "models" / "anomaly_scores.csv",
        "columns": ("timestamp", "score"),
    },
    "changepoints": {
        "path": ARTIFACTS_DIR / "models" / "changepoints.csv",
        "columns": ("timestamp",),
    },
    "matrix_profile": {
        "path": ARTIFACTS_DIR / "models" / "matrix_profile.csv",
        "columns": ("timestamp", "matrix_profile"),
    },
}

ACCENT = "#6CB6AD"
BLUE = "#83A9D4"
PURPLE = "#A69AC8"
CORAL = "#D98E87"


def _file_cache_signature(
    path: str, allow_directory: bool = False
) -> tuple[int, int, int, int]:
    file_path = Path(path)
    if file_path.is_file():
        files = [file_path]
    elif allow_directory and file_path.is_dir():
        files = sorted(child for child in file_path.rglob("*") if child.is_file())
        if not files:
            raise FileNotFoundError(f"Artifact directory contains no files: {file_path}")
    else:
        raise FileNotFoundError(f"Artifact file does not exist: {file_path}")
    stats = [file.stat() for file in files]
    return (
        max(stat.st_mtime_ns for stat in stats),
        max(stat.st_ctime_ns for stat in stats),
        sum(stat.st_size for stat in stats),
        len(stats),
    )


@st.cache_data(show_spinner="Reading prepared market data…")
def _load_parquet_cached(
    path: str, modified_ns: int, changed_ns: int, size: int, file_count: int
) -> pd.DataFrame:
    return pd.read_parquet(path)


@st.cache_data(show_spinner="Reading exported market data…")
def _load_csv_cached(
    path: str, modified_ns: int, changed_ns: int, size: int, file_count: int
) -> pd.DataFrame:
    return pd.read_csv(path)


class ArtifactLoadError(ValueError):
    """Raised when an exported artifact cannot be read or does not match schema."""


def validate_frame_schema(
    frame: pd.DataFrame,
    required_columns: tuple[str, ...] | list[str],
    artifact_path: str | Path,
) -> None:
    """Raise a contextual error when an artifact omits its declared columns."""
    missing = sorted(set(required_columns).difference(frame.columns))
    if missing:
        raise ArtifactLoadError(
            f"Artifact `{artifact_path}` is missing required columns: {', '.join(missing)}."
        )


def load_parquet(
    path: str,
    required_columns: tuple[str, ...] | list[str] = (),
) -> pd.DataFrame:
    """Load and cache Parquet data, checking file presence and its declared schema."""
    try:
        frame = _load_parquet_cached(
            path, *_file_cache_signature(path, allow_directory=True)
        )
    except Exception as error:
        raise ArtifactLoadError(f"Could not read Parquet artifact `{path}`: {error}") from error
    validate_frame_schema(frame, required_columns, path)
    return frame


def load_csv(
    path: str,
    required_columns: tuple[str, ...] | list[str] = (),
) -> pd.DataFrame:
    """Load and cache CSV data, checking file presence and its declared schema."""
    try:
        frame = _load_csv_cached(path, *_file_cache_signature(path))
    except Exception as error:
        raise ArtifactLoadError(f"Could not read CSV artifact `{path}`: {error}") from error
    validate_frame_schema(frame, required_columns, path)
    return frame


def artifact_health() -> dict[str, object]:
    """Summarize declared dashboard inputs and run-manifest freshness."""
    parquet_files = sorted(PROCESSED_DIR.glob("*.parquet")) if PROCESSED_DIR.exists() else []
    manifest = validate_run_manifest(
        PROCESSED_DIR / MANIFEST_NAME,
        ROOT,
        ROOT / "configs" / "pipeline.yaml",
    )
    missing_optional = [
        name
        for name, declaration in OPTIONAL_ARTIFACTS.items()
        if not declaration["path"].is_file()
    ]
    return {
        "has_required_data": bool(parquet_files),
        "missing_optional": missing_optional,
        "manifest": manifest,
    }


def _show_artifact_health() -> None:
    health = artifact_health()
    manifest = health["manifest"]
    if manifest["status"] != "current":
        if manifest["status"] == "missing":
            st.warning(
                "No run manifest is available; artifact freshness and source "
                "provenance cannot be verified."
            )
        else:
            st.warning(
                "Generated artifacts are stale or the run manifest is invalid."
            )
        for warning in manifest["warnings"]:
            st.caption(warning)
    missing_optional = health["missing_optional"]
    if missing_optional:
        st.caption(
            "Optional exports not found: " + ", ".join(missing_optional) + "."
        )


def align_anomaly_scores(
    scores: pd.DataFrame,
    market: pd.DataFrame,
    score_timestamp: str,
    market_timestamp: str,
    resolution: str,
) -> pd.DataFrame:
    """Align score rows to displayed market bars without distant matches."""
    score_rows = scores.copy()
    market_rows = market.rename(columns={market_timestamp: "_market_timestamp"}).copy()
    score_rows["_score_timestamp"] = pd.to_datetime(
        score_rows[score_timestamp], errors="coerce", utc=True
    )
    market_rows["_market_timestamp"] = pd.to_datetime(
        market_rows["_market_timestamp"], errors="coerce", utc=True
    )
    score_rows = score_rows.dropna(subset=["_score_timestamp"])
    market_rows = market_rows.dropna(subset=["_market_timestamp"]).sort_values(
        "_market_timestamp"
    )

    if resolution == "Raw":
        intervals = market_rows["_market_timestamp"].drop_duplicates().diff().dropna()
        if intervals.empty:
            tolerance = pd.Timedelta(0)
        else:
            tolerance = intervals.median() / 2
        aligned = pd.merge_asof(
            score_rows.sort_values("_score_timestamp"),
            market_rows,
            left_on="_score_timestamp",
            right_on="_market_timestamp",
            direction="nearest",
            tolerance=tolerance,
            suffixes=("_score", ""),
        )
    else:
        score_rows["_join_timestamp"] = score_rows["_score_timestamp"].dt.floor(
            resolution
        )
        market_rows["_join_timestamp"] = market_rows["_market_timestamp"].dt.floor(
            resolution
        )
        aligned = score_rows.merge(
            market_rows,
            on="_join_timestamp",
            how="left",
            suffixes=("_score", ""),
        )

    aligned = aligned.dropna(subset=["_market_timestamp"]).copy()
    aligned["score_timestamp"] = aligned["_score_timestamp"]
    aligned["ts"] = aligned["_market_timestamp"]
    return aligned.drop(
        columns=[
            column
            for column in ("_score_timestamp", "_market_timestamp", "_join_timestamp")
            if column in aligned.columns
        ]
    )


def detect_timestamp_column(frame: pd.DataFrame) -> str | None:
    for candidate in ("timestamp", "datetime", "date", "time"):
        if candidate in frame.columns:
            return candidate

    return next(
        (
            column
            for column in frame.columns
            if pd.api.types.is_datetime64_any_dtype(frame[column])
        ),
        None,
    )


def _apply_date_preset() -> None:
    preset = st.session_state.get("date_preset", "All data")
    bounds = st.session_state.get("_date_bounds")
    if not bounds or preset == "Custom":
        return

    first, last = bounds
    if preset == "All data":
        start = first
    elif preset == "YTD":
        start = max(first, last.replace(month=1, day=1))
    else:
        days = {"1M": 30, "3M": 90, "6M": 180, "1Y": 365}.get(preset)
        if days is None:
            return
        start = max(first, (pd.Timestamp(last) - pd.Timedelta(days=days)).date())

    st.session_state["date_filter"] = (start, last)


def resample_frame(frame: pd.DataFrame, timestamp_column: str, rule: str) -> pd.DataFrame:
    if rule == "Raw":
        return frame

    aggregations: dict[str, str] = {}
    ohlcv_aggregations = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }

    for column in frame.columns:
        if column == timestamp_column:
            continue
        if column in ohlcv_aggregations:
            aggregations[column] = ohlcv_aggregations[column]
        elif column.startswith("target_"):
            aggregations[column] = "last"
        elif pd.api.types.is_numeric_dtype(frame[column]):
            aggregations[column] = "mean"
        else:
            aggregations[column] = "first"

    if not aggregations:
        return frame[[timestamp_column]].drop_duplicates().reset_index(drop=True)

    return (
        frame.set_index(timestamp_column)
        .resample(rule)
        .agg(aggregations)
        .dropna(how="all")
        .reset_index()
    )


def sample_for_chart(frame: pd.DataFrame, limit: int = 5000) -> pd.DataFrame:
    if len(frame) <= limit:
        return frame
    return frame.iloc[:: math.ceil(len(frame) / limit)]


def load_dashboard_data() -> tuple[pd.DataFrame, str]:
    """Render global controls and publish the selected frame to session state."""
    with st.sidebar:
        _show_artifact_health()

        parquet_files = (
            sorted(PROCESSED_DIR.glob("*.parquet"))
            if PROCESSED_DIR.exists()
            else []
        )
        if not parquet_files:
            st.session_state["df"] = None
            st.session_state["ts_col"] = "timestamp"
            st.info("No prepared Parquet data is available.")
            st.caption("Run notebooks 01 and 02 to create the dashboard datasets.")
            st.warning("Open Home after preparing data to see the workspace overview.")
            return None, "timestamp"

        file_names = [path.name for path in parquet_files]
        default_file = next(
            (name for name in file_names if "features" in name.lower()),
            file_names[0],
        )
        if st.session_state.get("dataset_file") not in file_names:
            st.session_state["dataset_file"] = default_file

        st.markdown("### Workspace")
        selected_file = st.selectbox(
            "Prepared dataset",
            file_names,
            key="dataset_file",
            label_visibility="collapsed",
        )
        try:
            raw_df = load_parquet(str(PROCESSED_DIR / selected_file))
        except ArtifactLoadError as error:
            st.error(f"Could not read `{selected_file}`.")
            st.exception(error)
            return None, "timestamp"

        timestamp_column = detect_timestamp_column(raw_df)
        if timestamp_column is None:
            st.error(f"`{selected_file}` does not contain a recognizable timestamp.")
            return None, "timestamp"

        raw_df[timestamp_column] = pd.to_datetime(
            raw_df[timestamp_column], errors="coerce", utc=True
        )
        invalid_timestamps = int(raw_df[timestamp_column].isna().sum())
        raw_df = (
            raw_df.dropna(subset=[timestamp_column])
            .sort_values(timestamp_column)
            .reset_index(drop=True)
        )
        if raw_df.empty:
            st.error(f"`{selected_file}` contains no valid timestamps.")
            return None, "timestamp"
        if invalid_timestamps:
            st.warning(f"Skipped {invalid_timestamps:,} rows with invalid timestamps.")

        earliest = raw_df[timestamp_column].min().date()
        latest = raw_df[timestamp_column].max().date()
        bounds = (earliest, latest)
        if (
            st.session_state.get("_filter_dataset") != selected_file
            or st.session_state.get("_date_bounds") != bounds
        ):
            st.session_state["_filter_dataset"] = selected_file
            st.session_state["_date_bounds"] = bounds
            st.session_state["date_preset"] = "All data"
            st.session_state["date_filter"] = bounds

        st.markdown("### Observation window")
        st.radio(
            "Quick range",
            ["All data", "1M", "3M", "6M", "1Y", "YTD", "Custom"],
            horizontal=True,
            key="date_preset",
            on_change=_apply_date_preset,
            label_visibility="collapsed",
        )
        date_range = st.date_input(
            "From / to",
            min_value=earliest,
            max_value=latest,
            key="date_filter",
        )

        st.markdown("### Resolution")
        resolution = st.selectbox(
            "Aggregate bars",
            ["Raw", "5min", "15min", "1h", "4h", "1D"],
            key="data_resolution",
        )
        max_points = st.slider(
            "Chart detail",
            min_value=1000,
            max_value=10000,
            value=5000,
            step=1000,
            key="chart_detail",
            help="Limits the number of plotted points; table and metrics use all filtered rows.",
        )
        st.divider()
        st.caption("No live feeds · No trade execution")

    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        start_date, end_date = date_range
        filtered_df = raw_df[
            (raw_df[timestamp_column].dt.date >= start_date)
            & (raw_df[timestamp_column].dt.date <= end_date)
        ]
    else:
        filtered_df = raw_df

    if filtered_df.empty:
        st.warning("No observations match the selected date range.")
        return None, "timestamp"

    frame = resample_frame(filtered_df, timestamp_column, resolution)
    if frame.empty:
        st.warning("No observations remain at this time resolution.")
        return None, "timestamp"

    st.session_state.update(
        {
            "df": frame,
            "df_raw": filtered_df,
            "ts_col": timestamp_column,
            "resolution": resolution,
            "max_pts": max_points,
            "_root": ROOT,
            "_selected_file": selected_file,
        }
    )
    return frame, timestamp_column


def apply_app_style() -> None:
    background = "#0D141C"
    panel = "#151F29"
    border = "#263441"
    text = "#E6EDF1"
    muted = "#9AABB5"
    hero_background = "linear-gradient(120deg, #1B2A36 0%, #17221F 100%)"

    st.markdown(
        f"""
        <style>
        .stApp {{ background: {background}; color: {text}; }}
        [data-testid="stSidebar"] {{
            background: {panel}; border-right: 1px solid {border};
        }}
        .block-container {{ padding-top: 2rem; padding-bottom: 3rem; }}
        .hero {{
            padding: 1.8rem 2rem; margin: 0.2rem 0 1.25rem;
            border: 1px solid {border}; border-radius: 22px;
            background: {hero_background};
        }}
        .hero-kicker {{
            color: {ACCENT}; font-size: .75rem; font-weight: 700;
            letter-spacing: .16em; text-transform: uppercase;
        }}
        .hero h1 {{ margin: .45rem 0 .4rem; font-size: 2.25rem; }}
        .hero p {{ color: {muted}; margin: 0; max-width: 760px; }}
        .eyebrow {{
            color: {muted}; font-size: .73rem; letter-spacing: .14em;
            text-transform: uppercase; font-weight: 700;
        }}
        div[data-testid="stMetric"] {{
            background: {panel}; border: 1px solid {border};
            padding: .8rem 1rem; border-radius: 15px;
        }}
        div[data-testid="stMetricLabel"] {{ color: {muted}; }}
        div[data-testid="stMetricValue"] {{ color: {text}; }}
        div[data-testid="stTabs"] button {{ font-weight: 600; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def chart_template() -> str:
    return "plotly_dark"

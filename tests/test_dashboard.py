import os
from pathlib import Path

import pandas as pd
import pytest

from src.dashboard import (
    OPTIONAL_ARTIFACTS,
    REQUIRED_ARTIFACTS,
    ArtifactLoadError,
    _load_csv_cached,
    _load_parquet_cached,
    align_anomaly_scores,
    artifact_health,
    load_csv,
    load_parquet,
    validate_frame_schema,
)


def test_csv_cache_refreshes_when_file_changes(tmp_path):
    path = tmp_path / "export.csv"
    path.write_text("value\n1\n", encoding="utf-8")
    _load_csv_cached.clear()
    try:
        assert load_csv(str(path))["value"].tolist() == [1]

        stat = path.stat()
        path.write_text("value\n2\n", encoding="utf-8")
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))

        assert load_csv(str(path))["value"].tolist() == [2]
    finally:
        _load_csv_cached.clear()


def test_parquet_cache_refreshes_when_file_changes(tmp_path, monkeypatch):
    path = tmp_path / "export.parquet"
    path.write_text("1", encoding="utf-8")
    monkeypatch.setattr(
        "src.dashboard.pd.read_parquet",
        lambda file_path: pd.DataFrame(
            {"value": [int(Path(file_path).read_text(encoding="utf-8"))]}
        ),
    )
    _load_parquet_cached.clear()
    try:
        assert load_parquet(str(path))["value"].tolist() == [1]

        stat = path.stat()
        path.write_text("2", encoding="utf-8")
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))

        assert load_parquet(str(path))["value"].tolist() == [2]
    finally:
        _load_parquet_cached.clear()


def test_parquet_cache_loads_spark_output_directories(tmp_path, monkeypatch):
    path = tmp_path / "market.parquet"
    path.mkdir()
    part = path / "part-00000.parquet"
    part.write_text("1", encoding="utf-8")
    monkeypatch.setattr(
        "src.dashboard.pd.read_parquet",
        lambda file_path: pd.DataFrame(
            {"value": [int((Path(file_path) / "part-00000.parquet").read_text())]}
        ),
    )
    _load_parquet_cached.clear()
    try:
        assert load_parquet(str(path))["value"].tolist() == [1]
        part.write_text("22", encoding="utf-8")
        assert load_parquet(str(path))["value"].tolist() == [22]
    finally:
        _load_parquet_cached.clear()


def test_raw_anomaly_alignment_leaves_distant_scores_unmatched():
    market = pd.DataFrame(
        {
            "time": pd.to_datetime(
                [
                    "2024-01-01T00:00:00Z",
                    "2024-01-01T01:00:00Z",
                    "2024-01-01T02:00:00Z",
                    "2024-01-04T00:00:00Z",
                    "2024-01-04T01:00:00Z",
                ]
            ),
            "close": [10, 11, 12, 13, 14],
        }
    )
    scores = pd.DataFrame(
        {
            "scored_at": pd.to_datetime(
                ["2024-01-01T00:10:00Z", "2024-01-02T00:00:00Z"]
            ),
            "score": [-0.8, -0.9],
        }
    )

    aligned = align_anomaly_scores(scores, market, "scored_at", "time", "Raw")

    assert aligned["score"].tolist() == [-0.8]
    assert aligned["ts"].iloc[0] == market["time"].iloc[0]
    assert aligned["score_timestamp"].iloc[0] == scores["scored_at"].iloc[0]


def test_aggregated_anomaly_alignment_uses_matching_resolution_bucket():
    market = pd.DataFrame(
        {
            "time": pd.to_datetime(
                ["2024-01-01T00:00:00Z", "2024-01-03T00:00:00Z"]
            ),
            "close": [10, 12],
        }
    )
    scores = pd.DataFrame(
        {
            "scored_at": pd.to_datetime(
                [
                    "2024-01-01T13:00:00Z",
                    "2024-01-02T13:00:00Z",
                    "2024-01-03T13:00:00Z",
                ]
            ),
            "score": [-0.8, -0.9, -1.0],
        }
    )

    aligned = align_anomaly_scores(scores, market, "scored_at", "time", "1D")

    assert aligned["score"].tolist() == [-0.8, -1.0]
    assert aligned["ts"].tolist() == [market["time"].iloc[0], market["time"].iloc[1]]


def test_artifact_schema_validation_reports_missing_columns(tmp_path):
    frame = pd.DataFrame({"timestamp": ["2024-01-01"]})

    with pytest.raises(ArtifactLoadError, match="score"):
        validate_frame_schema(frame, ("timestamp", "score"), tmp_path / "scores.csv")


def test_csv_loader_rejects_missing_file_and_invalid_schema(tmp_path):
    missing_path = tmp_path / "missing.csv"
    with pytest.raises(ArtifactLoadError, match="Could not read CSV"):
        load_csv(str(missing_path))

    path = tmp_path / "scores.csv"
    path.write_text("timestamp,value\n2024-01-01,1\n", encoding="utf-8")
    _load_csv_cached.clear()
    try:
        with pytest.raises(ArtifactLoadError, match="score"):
            load_csv(str(path), required_columns=("timestamp", "score"))
    finally:
        _load_csv_cached.clear()


def test_dashboard_declares_required_and_optional_artifacts():
    assert "prepared_dataset" in REQUIRED_ARTIFACTS
    assert REQUIRED_ARTIFACTS["prepared_dataset"]["pattern"] == "*.parquet"
    assert "forecast_metrics" in OPTIONAL_ARTIFACTS
    assert set(OPTIONAL_ARTIFACTS["forecast_metrics"]["columns"]) == {
        "model",
        "partition",
        "mae",
        "rmse",
    }


def test_dashboard_reports_missing_manifest_as_unverified(tmp_path, monkeypatch):
    monkeypatch.setattr("src.dashboard.PROCESSED_DIR", tmp_path)
    health = artifact_health()

    assert health["manifest"]["status"] == "missing"
    assert health["manifest"]["warnings"] == ["Run manifest is missing."]

"""
tests/test_splitter.py

Smoke tests for src/models/splitter.py chronological split logic.
Verifies: no shuffling, correct ratios, contiguous partitions.
"""

import os

import numpy as np
import pandas as pd
import pytest

from src.models.splitter import chronological_split


def _make_frame(n: int) -> pd.DataFrame:
    return pd.DataFrame({
        "timestamp": pd.date_range("2020-01-01", periods=n, freq="h"),
        "value": np.arange(n),
    })


def test_split_ratios():
    df = _make_frame(1000)
    train, val, test = chronological_split(df)
    assert len(train) == 699
    assert len(val) == 149
    assert len(test) == 150


def test_split_is_chronological():
    df = _make_frame(1000)
    train, val, test = chronological_split(df)
    assert train["timestamp"].max() < val["timestamp"].min()
    assert val["timestamp"].max() < test["timestamp"].min()


def test_split_no_shuffling():
    df = _make_frame(1000)
    train, _, _ = chronological_split(df)
    # Values should be monotonically increasing (no shuffle)
    assert (train["value"].diff().dropna() >= 0).all()


def test_split_small_frame():
    df = _make_frame(10)
    train, val, test = chronological_split(df, target_horizon=0)
    assert len(train) == 7
    assert len(val) == 1
    assert len(test) == 2


def test_split_small_frame_rejects_empty_purged_partition():
    with pytest.raises(ValueError, match="too small"):
        chronological_split(_make_frame(10))


def test_split_custom_ratios(tmp_path):
    """Verify that a custom config overrides defaults."""
    import yaml
    cfg = {
        "splits": {"train_ratio": 0.6, "val_ratio": 0.2, "test_ratio": 0.2},
        "features": {"target_horizon": 1},
    }
    cfg_path = tmp_path / "pipeline.yaml"
    cfg_path.write_text(yaml.dump(cfg))
    df = _make_frame(1000)
    train, val, test = chronological_split(df, config_path=str(cfg_path))
    assert len(train) == 599
    assert len(val) == 199
    assert len(test) == 200


def test_split_sorts_unsorted_frame():
    df = _make_frame(100).iloc[::-1].reset_index(drop=True)
    train, val, test = chronological_split(df)
    assert train["timestamp"].is_monotonic_increasing
    assert val["timestamp"].is_monotonic_increasing
    assert test["timestamp"].is_monotonic_increasing


def test_split_purges_horizon_rows_from_train_and_validation():
    frame = _make_frame(20)
    train, val, test = chronological_split(frame, target_horizon=2)

    assert train["value"].tolist() == list(range(12))
    assert val["value"].tolist() == [14]
    assert test["value"].tolist() == [17, 18, 19]
    assert train["timestamp"].max() < val["timestamp"].min()
    assert val["timestamp"].max() < test["timestamp"].min()


def test_split_rejects_duplicate_timestamps():
    frame = _make_frame(10)
    frame.loc[1, "timestamp"] = frame.loc[0, "timestamp"]

    with pytest.raises(ValueError, match="must be unique"):
        chronological_split(frame, target_horizon=0)


def test_spark_split_uses_exact_row_boundaries_and_horizon_purge():
    pytest.importorskip("pyspark")
    original_spark_home = os.environ.pop("SPARK_HOME", None)
    original_master = os.environ.get("SPARK_MASTER")
    os.environ["SPARK_MASTER"] = "local[1]"
    from src.data.spark_session import get_spark

    try:
        spark = get_spark()
    finally:
        if original_spark_home is not None:
            os.environ["SPARK_HOME"] = original_spark_home
        if original_master is None:
            os.environ.pop("SPARK_MASTER", None)
        else:
            os.environ["SPARK_MASTER"] = original_master
    frame = spark.createDataFrame(
        [
            (pd.Timestamp("2024-01-01", tz="UTC").to_pydatetime()
             + pd.Timedelta(hours=index).to_pytimedelta(), index)
            for index in range(1000)
        ],
        ["timestamp", "value"],
    )
    try:
        train, val, test = chronological_split(frame, target_horizon=1)
        assert (train.count(), val.count(), test.count()) == (699, 149, 150)
        assert train.agg({"value": "max"}).first()[0] == 698
        assert val.agg({"value": "min"}).first()[0] == 700
        assert val.agg({"value": "max"}).first()[0] == 848
        assert test.agg({"value": "min"}).first()[0] == 850
    finally:
        spark.stop()
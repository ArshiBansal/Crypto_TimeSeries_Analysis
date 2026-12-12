"""Functional tests for forward targets and past-only Spark features."""

import math
import os

import pandas as pd
import pytest


def _spark_session():
    pytest.importorskip("pyspark")
    original_spark_home = os.environ.pop("SPARK_HOME", None)
    original_master = os.environ.get("SPARK_MASTER")
    os.environ["SPARK_MASTER"] = "local[1]"
    from src.data.spark_session import get_spark

    try:
        return get_spark()
    finally:
        if original_spark_home is not None:
            os.environ["SPARK_HOME"] = original_spark_home
        if original_master is None:
            os.environ.pop("SPARK_MASTER", None)
        else:
            os.environ["SPARK_MASTER"] = original_master


def test_target_is_cumulative_return_to_configured_future_horizon(tmp_path):
    from src.features.pipeline import build_feature_pipeline

    spark = _spark_session()
    config_path = tmp_path / "pipeline.yaml"
    config_path.write_text(
        "features:\n"
        "  rolling_windows: [2]\n"
        "  return_lags: [1]\n"
        "  target_horizon: 2\n",
        encoding="utf-8",
    )
    closes = [100.0, 110.0, 121.0, 133.1, 146.41, 161.051]
    source = spark.createDataFrame(
        [
            (pd.Timestamp("2024-01-01", tz="UTC").to_pydatetime()
             + pd.Timedelta(hours=index).to_pytimedelta(), close)
            for index, close in enumerate(closes)
        ],
        ["timestamp", "close"],
    )

    try:
        result = build_feature_pipeline(source, config_path=str(config_path)).orderBy(
            "timestamp"
        )
        rows = result.select("close", "target_log_return_2").collect()
        assert len(rows) == len(closes) - 2
        assert [row["close"] for row in rows] == closes[:-2]
        assert [row["target_log_return_2"] for row in rows] == pytest.approx(
            [math.log(closes[index + 2] / closes[index]) for index in range(4)]
        )
    finally:
        spark.stop()


def test_rolling_features_do_not_change_when_only_future_prices_change(tmp_path):
    from src.features.pipeline import build_feature_pipeline

    spark = _spark_session()
    config_path = tmp_path / "pipeline.yaml"
    config_path.write_text(
        "features:\n"
        "  rolling_windows: [2]\n"
        "  return_lags: [1]\n"
        "  target_horizon: 1\n",
        encoding="utf-8",
    )
    timestamps = [
        pd.Timestamp("2024-01-01", tz="UTC").to_pydatetime()
        + pd.Timedelta(hours=index).to_pytimedelta()
        for index in range(6)
    ]

    def build(closes):
        source = spark.createDataFrame(
            list(zip(timestamps, closes)), ["timestamp", "close"]
        )
        return (
            build_feature_pipeline(source, config_path=str(config_path))
            .orderBy("timestamp")
            .select("rolling_return_2")
            .collect()[2][0]
        )

    try:
        original_feature = build([100.0, 101.0, 102.0, 103.0, 104.0, 105.0])
        changed_future_feature = build([100.0, 101.0, 102.0, 103.0, 104.0, 500.0])
        assert changed_future_feature == pytest.approx(original_feature)
    finally:
        spark.stop()

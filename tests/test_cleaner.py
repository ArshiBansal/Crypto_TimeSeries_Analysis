"""Timestamp normalization and deterministic duplicate-bar handling."""

import os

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


def test_spark_cleaning_normalizes_timezone_and_deduplicates_instants():
    from src.data.cleaner import clean_and_align, standardise_timestamps

    spark = _spark_session()
    source = spark.createDataFrame(
        [
            ("2024-01-01T00:00:00-05:00", 20.0),
            ("2024-01-01T05:00:00Z", 10.0),
            ("2024-01-01T06:00:00Z", 30.0),
        ],
        ["timestamp", "close"],
    )
    try:
        cleaned = clean_and_align(standardise_timestamps(source))
        from pyspark.sql import functions as F

        rows = cleaned.select(
            F.unix_timestamp("timestamp").alias("timestamp_epoch"), "close"
        ).collect()

        assert len(rows) == 2
        assert rows[0]["timestamp_epoch"] == 1_704_085_200
        assert [row["close"] for row in rows] == [10.0, 30.0]
    finally:
        spark.stop()


def test_timestamp_standardizer_rejects_unknown_epoch_unit():
    from src.data.cleaner import standardise_timestamps

    spark = _spark_session()
    try:
        source = spark.createDataFrame([(1,)], ["timestamp"])
        with pytest.raises(ValueError, match="unit must be"):
            standardise_timestamps(source, unit="minutes")
    finally:
        spark.stop()

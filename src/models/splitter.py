"""
src/models/splitter.py

Chronological train / validation / test split.

RULE: NO random shuffling of time-series data.
      Splits are contiguous in time.
"""
from __future__ import annotations

import math
from pathlib import Path as _Path

_PROJECT_ROOT   = _Path(__file__).resolve().parent.parent.parent
_DEFAULT_CONFIG = str(_PROJECT_ROOT / "configs" / "pipeline.yaml")


import pandas as pd
import yaml
from pyspark.sql import DataFrame


def chronological_split(
    df: DataFrame | pd.DataFrame,
    config_path: str = _DEFAULT_CONFIG,
    ts_col: str = "timestamp",
    target_horizon: int | None = None,
) -> tuple[DataFrame, DataFrame, DataFrame] | tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split a time-ordered DataFrame into (train, val, test) using
    ratios from pipeline.yaml.

    Works with both Spark DataFrames (returns Spark DFs) and
    pandas DataFrames (returns pandas DFs).

    Parameters
    ----------
    df : DataFrame | pd.DataFrame
        Must be sorted ascending by ts_col.
    config_path : str
    ts_col : str

    Returns
    -------
    (train, val, test) of the same type as ``df``.
    """
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
        cfg = config["splits"]

    train_ratio: float = cfg["train_ratio"]
    val_ratio: float   = cfg["val_ratio"]
    test_ratio: float  = cfg.get("test_ratio", 1.0 - train_ratio - val_ratio)

    ratios = (train_ratio, val_ratio, test_ratio)
    if any(
        isinstance(ratio, bool)
        or not isinstance(ratio, (int, float))
        or not math.isfinite(ratio)
        or not 0 <= ratio <= 1
        for ratio in ratios
    ):
        raise ValueError("Split ratios must be finite numbers between 0 and 1.")
    if not math.isclose(sum(ratios), 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("Split ratios must sum to 1.0.")
    if train_ratio <= 0 or val_ratio <= 0 or test_ratio <= 0:
        raise ValueError("Train, validation, and test ratios must all be positive.")
    if target_horizon is None:
        target_horizon = config.get("features", {}).get("target_horizon", 0)
    if (
        isinstance(target_horizon, bool)
        or not isinstance(target_horizon, int)
        or target_horizon < 0
    ):
        raise ValueError("target_horizon must be a non-negative integer.")

    if isinstance(df, pd.DataFrame):
        if ts_col not in df.columns:
            raise ValueError(f"Timestamp column '{ts_col}' is missing.")
        if df[ts_col].isna().any():
            raise ValueError(f"Timestamp column '{ts_col}' contains null values.")
        if df[ts_col].duplicated().any():
            raise ValueError(
                f"Timestamp column '{ts_col}' must be unique; clean duplicate bars before splitting."
            )
        df = df.sort_values(ts_col, kind="mergesort").reset_index(drop=True)
        n = len(df)
        train_end = int(n * train_ratio)
        val_end   = int(n * (train_ratio + val_ratio))
        if (
            train_end - target_horizon < 1
            or val_end - train_end - target_horizon < 1
            or val_end >= n
        ):
            raise ValueError(
                "The DataFrame is too small for the configured split ratios "
                f"and target horizon ({target_horizon})."
            )
        train = df.iloc[:train_end - target_horizon].copy()
        val   = df.iloc[train_end:val_end - target_horizon].copy()
        test  = df.iloc[val_end:].copy()
        print(f"  Train : {train[ts_col].min()} → {train[ts_col].max()}  ({len(train):,} rows)")
        print(f"  Val   : {val[ts_col].min()} → {val[ts_col].max()}  ({len(val):,} rows)")
        print(f"  Test  : {test[ts_col].min()} → {test[ts_col].max()}  ({len(test):,} rows)")
        return train, val, test

    # Keep boundary selection in Spark SQL; converting to an RDD starts Python
    # workers and collecting every timestamp would also needlessly use driver memory.
    from pyspark.sql import functions as F
    from pyspark.sql.window import Window

    if ts_col not in df.columns:
        raise ValueError(f"Timestamp column '{ts_col}' is missing.")
    if df.filter(F.col(ts_col).isNull()).limit(1).count():
        raise ValueError(f"Timestamp column '{ts_col}' contains null values.")
    if (
        df.groupBy(ts_col)
        .count()
        .filter(F.col("count") > 1)
        .limit(1)
        .count()
    ):
        raise ValueError(
            f"Timestamp column '{ts_col}' must be unique; clean duplicate bars before splitting."
        )
    n = df.count()
    if n == 0:
        raise ValueError("Cannot split an empty Spark DataFrame.")

    train_end_idx = int(n * train_ratio)
    val_end_idx = int(n * (train_ratio + val_ratio))
    if (
        train_end_idx - target_horizon < 1
        or val_end_idx - train_end_idx - target_horizon < 1
        or val_end_idx >= n
    ):
        raise ValueError(
            "The Spark DataFrame is too small for the configured split ratios "
            f"and target horizon ({target_horizon})."
        )

    row_number = "__chronological_split_row"
    ranked = df.withColumn(row_number, F.row_number().over(Window.orderBy(ts_col)))
    train = ranked.filter(F.col(row_number) <= train_end_idx - target_horizon)
    val = ranked.filter(
        (F.col(row_number) > train_end_idx)
        & (F.col(row_number) <= val_end_idx - target_horizon)
    )
    test = ranked.filter(F.col(row_number) > val_end_idx)
    return tuple(part.drop(row_number) for part in (train, val, test))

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


import yaml
import pandas as pd
from pyspark.sql import DataFrame


def chronological_split(
    df: DataFrame | pd.DataFrame,
    config_path: str = _DEFAULT_CONFIG,
    ts_col: str = "timestamp",
) -> tuple:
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
        cfg = yaml.safe_load(f)["splits"]

    train_ratio: float = cfg["train_ratio"]
    val_ratio: float   = cfg["val_ratio"]
    test_ratio: float  = cfg.get("test_ratio", 1.0 - train_ratio - val_ratio)

    ratios = (train_ratio, val_ratio, test_ratio)
    if any(not isinstance(ratio, (int, float)) or not 0 <= ratio <= 1 for ratio in ratios):
        raise ValueError("Split ratios must be finite numbers between 0 and 1.")
    if not math.isclose(sum(ratios), 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("Split ratios must sum to 1.0.")
    if train_ratio <= 0 or val_ratio <= 0 or test_ratio <= 0:
        raise ValueError("Train, validation, and test ratios must all be positive.")

    if isinstance(df, pd.DataFrame):
        if ts_col not in df.columns:
            raise ValueError(f"Timestamp column '{ts_col}' is missing.")
        df = df.sort_values(ts_col).reset_index(drop=True)
        n = len(df)
        train_end = int(n * train_ratio)
        val_end   = int(n * (train_ratio + val_ratio))
        train = df.iloc[:train_end].copy()
        val   = df.iloc[train_end:val_end].copy()
        test  = df.iloc[val_end:].copy()
        print(f"  Train : {train[ts_col].min()} → {train[ts_col].max()}  ({len(train):,} rows)")
        print(f"  Val   : {val[ts_col].min()} → {val[ts_col].max()}  ({len(val):,} rows)")
        print(f"  Test  : {test[ts_col].min()} → {test[ts_col].max()}  ({len(test):,} rows)")
        return train, val, test

    # Keep boundary selection in Spark SQL; converting to an RDD starts Python
    # workers and collecting every timestamp would also needlessly use driver memory.
    from pyspark.sql import functions as F
    n = df.count()
    if n == 0:
        raise ValueError("Cannot split an empty Spark DataFrame.")

    train_end_idx = int(n * train_ratio)
    val_end_idx = int(n * (train_ratio + val_ratio))
    if train_end_idx < 1 or val_end_idx <= train_end_idx or val_end_idx >= n:
        raise ValueError(
            "The Spark DataFrame is too small for the configured split ratios."
        )

    ordered_ts = df.select(ts_col).orderBy(ts_col)
    train_end_ts = ordered_ts.limit(train_end_idx).agg(F.max(ts_col)).first()[0]
    val_end_ts = ordered_ts.limit(val_end_idx).agg(F.max(ts_col)).first()[0]

    train = df.filter(F.col(ts_col) <= train_end_ts)
    val   = df.filter((F.col(ts_col) > train_end_ts) & (F.col(ts_col) <= val_end_ts))
    test  = df.filter(F.col(ts_col) > val_end_ts)
    return train, val, test

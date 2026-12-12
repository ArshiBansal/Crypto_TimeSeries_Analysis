"""
src/data/spark_session.py
Centralised PySpark session factory.
Reads Spark config from configs/pipeline.yaml.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path as _Path

_PROJECT_ROOT   = _Path(__file__).resolve().parent.parent.parent
_DEFAULT_CONFIG = str(_PROJECT_ROOT / "configs" / "pipeline.yaml")

import yaml
from pyspark.sql import SparkSession


def get_spark(config_path: str = _DEFAULT_CONFIG) -> SparkSession:
    """
    Build (or retrieve) a SparkSession using settings in pipeline.yaml.

    Java is resolved from the active ``JAVA_HOME`` first, then the optional
    ``spark.java_home`` config value, then the system PATH.

    Parameters
    ----------
    config_path : str
        Path to the pipeline config YAML.

    Returns
    -------
    SparkSession
    """
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)["spark"]
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

    java_home = os.environ.get("JAVA_HOME") or cfg.get("java_home")
    if java_home:
        java_home = str(java_home).strip()
        if not _Path(java_home).is_dir():
            raise FileNotFoundError(f"JAVA_HOME does not exist: {java_home}")
        os.environ.setdefault("JAVA_HOME", java_home)
        bin_dir = str(_Path(java_home) / "bin")
        path_entries = os.environ.get("PATH", "").split(os.pathsep)
        if bin_dir not in path_entries:
            os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
    else:
        # Warn if the active Java is not 17 or 21
        import re
        import subprocess
        try:
            result = subprocess.run(
                ["java", "-version"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            version_output = result.stderr or result.stdout
            match = re.search(r'version "(\d+)', version_output)
            if match:
                major = int(match.group(1))
                if major not in (17, 21):
                    print(
                        f"[spark_session] ⚠️  Java {major} detected — PySpark 4.x "
                        f"requires Java 17 or 21.  Set 'java_home' in configs/pipeline.yaml "
                        f"to point at your Java 17 / 21 installation."
                    )
        except (OSError, subprocess.TimeoutExpired) as error:
            print(
                f"[spark_session] Java version probe failed ({error}); "
                "Spark will report any Java startup issue."
            )

    spark_config = dict(cfg.get("config", {}))
    for env_name, config_name in (
        ("SPARK_DRIVER_MEMORY", "spark.driver.memory"),
        ("SPARK_EXECUTOR_MEMORY", "spark.executor.memory"),
        ("SPARK_SQL_SHUFFLE_PARTITIONS", "spark.sql.shuffle.partitions"),
    ):
        if os.getenv(env_name):
            spark_config[config_name] = os.environ[env_name]

    builder = (
        SparkSession.builder.appName(cfg["app_name"])
        .master(os.getenv("SPARK_MASTER", cfg["master"]))
    )
    for key, value in spark_config.items():
        builder = builder.config(key, value)

    spark = builder.getOrCreate()
    spark.conf.set("spark.sql.session.timeZone", "UTC")
    spark.sparkContext.setLogLevel("WARN")
    return spark

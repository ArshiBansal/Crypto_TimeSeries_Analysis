"""Reproducibility manifest schema and stale-artifact checks."""

import json

import yaml

from src.data.manifest import validate_run_manifest, write_run_manifest


def _project_fixture(root):
    (root / "configs").mkdir(parents=True)
    (root / "src").mkdir(parents=True)
    (root / "scripts").mkdir(parents=True)
    (root / "notebooks").mkdir(parents=True)
    config = {
        "datasets": {
            "primary": {
                "repo_id": "example/btc",
                "split": "train",
                "revision": "main",
            }
        },
        "artifacts": {
            "base_dir": "artifacts",
            "models_dir": "artifacts/models",
            "scalers_dir": "artifacts/scalers",
            "encoders_dir": "artifacts/encoders",
            "processed_dir": "processed",
        },
        "reports": {
            "base_dir": "reports",
            "figures_dir": "reports/figures",
            "metrics_dir": "reports/metrics",
        },
    }
    config_path = root / "configs" / "pipeline.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    (root / "src" / "pipeline.py").write_text("FEATURE_VERSION = 1\n", encoding="utf-8")
    (root / "notebooks" / "analysis.ipynb").write_text(
        json.dumps(
            {
                "cells": [
                    {"cell_type": "code", "source": ["value = 1\n"], "outputs": []}
                ]
            }
        ),
        encoding="utf-8",
    )
    (root / "processed").mkdir()
    (root / "artifacts" / "models").mkdir(parents=True)
    (root / "reports" / "metrics").mkdir(parents=True)
    return config_path


def test_manifest_is_current_until_an_output_changes(tmp_path, monkeypatch):
    monkeypatch.delenv("PROCESSED_DIR", raising=False)
    monkeypatch.delenv("ARTIFACTS_DIR", raising=False)
    monkeypatch.delenv("REPORTS_DIR", raising=False)
    config_path = _project_fixture(tmp_path)
    output = tmp_path / "processed" / "market.parquet"
    output.write_bytes(b"prepared")

    manifest_path = write_run_manifest(tmp_path, config_path)
    current = validate_run_manifest(manifest_path, tmp_path, config_path)
    assert current["status"] == "current"

    output.write_bytes(b"changed output")
    stale = validate_run_manifest(manifest_path, tmp_path, config_path)
    assert stale["status"] == "stale"
    assert any("processed files changed" in warning for warning in stale["warnings"])


def test_manifest_detects_code_and_configuration_changes(tmp_path, monkeypatch):
    monkeypatch.delenv("PROCESSED_DIR", raising=False)
    monkeypatch.delenv("ARTIFACTS_DIR", raising=False)
    monkeypatch.delenv("REPORTS_DIR", raising=False)
    config_path = _project_fixture(tmp_path)
    manifest_path = write_run_manifest(tmp_path, config_path)

    (tmp_path / "src" / "pipeline.py").write_text(
        "FEATURE_VERSION = 2\n", encoding="utf-8"
    )
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["datasets"]["primary"]["revision"] = "new-revision"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    stale = validate_run_manifest(manifest_path, tmp_path, config_path)
    assert stale["status"] == "stale"
    assert any("configuration changed" in warning for warning in stale["warnings"])
    assert any("source or notebook code changed" in warning for warning in stale["warnings"])


def test_manifest_rejects_malformed_schema(tmp_path):
    root = tmp_path / "project"
    config_path = _project_fixture(root)
    manifest_path = root / "processed" / "run_manifest.json"
    manifest_path.write_text('{"schema_version": 1}', encoding="utf-8")

    result = validate_run_manifest(manifest_path, root, config_path)

    assert result["status"] == "invalid"
    assert any("schema validation failed" in warning for warning in result["warnings"])

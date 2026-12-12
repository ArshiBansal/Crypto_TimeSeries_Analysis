"""Portable output path resolution."""

from src.paths import resolve_configured_path


def test_output_path_override_is_resolved_relative_to_project(tmp_path, monkeypatch):
    config = {
        "artifacts": {
            "base_dir": "artifacts",
            "models_dir": "artifacts/models",
            "processed_dir": "processed",
        }
    }
    monkeypatch.setenv("ARTIFACTS_DIR", "external-artifacts")
    monkeypatch.setenv("PROCESSED_DIR", "external-data")

    assert resolve_configured_path(
        config, "artifacts", "models_dir", tmp_path
    ) == tmp_path / "external-artifacts" / "models"
    assert resolve_configured_path(
        config, "artifacts", "processed_dir", tmp_path
    ) == tmp_path / "external-data"

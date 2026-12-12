"""Portable project output paths with optional environment overrides."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

_OVERRIDES = {
    ("artifacts", "base_dir"): "ARTIFACTS_DIR",
    ("artifacts", "models_dir"): "ARTIFACTS_DIR",
    ("artifacts", "scalers_dir"): "ARTIFACTS_DIR",
    ("artifacts", "encoders_dir"): "ARTIFACTS_DIR",
    ("artifacts", "processed_dir"): "PROCESSED_DIR",
    ("reports", "base_dir"): "REPORTS_DIR",
    ("reports", "figures_dir"): "REPORTS_DIR",
    ("reports", "metrics_dir"): "REPORTS_DIR",
}


def resolve_configured_path(
    config: dict[str, Any],
    section: str,
    key: str,
    project_root: str | Path,
) -> Path:
    """Resolve a configured output path, honoring portable directory overrides."""
    root = Path(project_root).expanduser().resolve()
    configured = Path(config[section][key])
    override_name = _OVERRIDES.get((section, key))
    override = os.getenv(override_name) if override_name else None
    if not override:
        return configured if configured.is_absolute() else root / configured

    override_path = Path(override).expanduser()
    if not override_path.is_absolute():
        override_path = root / override_path
    base_key = "base_dir"
    base_value = config[section].get(base_key)
    if (
        key == base_key
        or base_value is None
        or (section, key) == ("artifacts", "processed_dir")
    ):
        relative = Path()
    else:
        try:
            relative = configured.relative_to(Path(base_value))
        except ValueError:
            relative = Path(configured.name)
    return (override_path / relative).resolve()

"""Reproducibility metadata and stale-output checks for generated artifacts."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from src.paths import resolve_configured_path

MANIFEST_VERSION = 1
MANIFEST_NAME = "run_manifest.json"
_PACKAGE_NAMES = {
    "arch": "arch",
    "catboost": "catboost",
    "datasets": "datasets",
    "lightgbm": "lightgbm",
    "numpy": "numpy",
    "pandas": "pandas",
    "pyarrow": "pyarrow",
    "plotly": "plotly",
    "pyspark": "pyspark",
    "scikit-learn": "scikit-learn",
    "streamlit": "streamlit",
    "statsmodels": "statsmodels",
}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _config_fingerprint(config_path: Path) -> str:
    return _sha256(config_path.read_bytes())


def _dependency_fingerprint(project_root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(project_root.glob("requirements*.txt")):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def code_fingerprint(project_root: str | Path) -> str:
    """Hash implementation and notebook source, excluding saved cell outputs."""
    root = Path(project_root).resolve()
    digest = hashlib.sha256()
    source_files = sorted((root / "src").rglob("*.py"))
    source_files.extend(sorted((root / "scripts").rglob("*.py")))
    for path in source_files:
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(path.read_bytes())

    for path in sorted((root / "notebooks").glob("*.ipynb")):
        notebook = json.loads(path.read_text(encoding="utf-8"))
        cells = notebook.get("cells")
        if not isinstance(cells, list) or not all(
            isinstance(cell, dict) for cell in cells
        ):
            raise TypeError(f"Notebook has an invalid cells list: {path}")
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        for cell in cells:
            if cell.get("cell_type") == "code":
                source = cell.get("source", [])
                if isinstance(source, str):
                    source_text = source
                elif isinstance(source, list) and all(
                    isinstance(line, str) for line in source
                ):
                    source_text = "".join(source)
                else:
                    raise TypeError(f"Notebook contains invalid code source: {path}")
                digest.update(source_text.encode("utf-8"))
    return digest.hexdigest()


def _output_directories(config: dict[str, Any], root: Path) -> dict[str, Path]:
    return {
        "processed": resolve_configured_path(
            config, "artifacts", "processed_dir", root
        ),
        "artifacts": resolve_configured_path(config, "artifacts", "base_dir", root),
        "reports": resolve_configured_path(config, "reports", "base_dir", root),
    }


def _output_inventory(directories: dict[str, Path]) -> dict[str, list[dict[str, Any]]]:
    inventory: dict[str, list[dict[str, Any]]] = {}
    for group, directory in directories.items():
        files = []
        if directory.exists():
            for path in sorted(directory.rglob("*")):
                if (
                    not path.is_file()
                    or path.name == MANIFEST_NAME
                    or path.name == ".gitkeep"
                    or path.name.endswith(".crc")
                ):
                    continue
                stat = path.stat()
                files.append(
                    {
                        "path": path.relative_to(directory).as_posix(),
                        "size_bytes": stat.st_size,
                        "modified_ns": stat.st_mtime_ns,
                    }
                )
        inventory[group] = files
    return inventory


def build_run_manifest(
    project_root: str | Path,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    config_file = Path(config_path) if config_path else root / "configs" / "pipeline.yaml"
    if not config_file.is_absolute():
        config_file = root / config_file
    config = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    runtime_packages: dict[str, str | None] = {}
    for import_name, package_name in _PACKAGE_NAMES.items():
        try:
            runtime_packages[import_name] = importlib.metadata.version(package_name)
        except importlib.metadata.PackageNotFoundError:
            runtime_packages[import_name] = None

    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            check=True,
            text=True,
            timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        revision = None

    directories = _output_directories(config, root)
    primary_config = config.get("datasets", {}).get("primary", {})
    is_full_dataset = os.getenv("PIPELINE_FULL_DATASET") == "1"
    row_limit = (
        None
        if is_full_dataset
        else int(
            os.getenv("PIPELINE_SAMPLE_ROWS")
            or primary_config.get("max_rows", 50_000)
        )
    )
    audit_metadata_path = directories["processed"] / "audit_meta.yaml"
    audit_metadata = (
        yaml.safe_load(audit_metadata_path.read_text(encoding="utf-8"))
        if audit_metadata_path.is_file()
        else {}
    )
    rows_loaded = (
        audit_metadata.get("total_bars") if isinstance(audit_metadata, dict) else None
    )
    return {
        "schema_version": MANIFEST_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),  # noqa: UP017
        "git_revision": revision,
        "config_sha256": _config_fingerprint(config_file),
        "dependencies_sha256": _dependency_fingerprint(root),
        "code_sha256": code_fingerprint(root),
        "dataset": {
            "repo_id": primary_config.get("repo_id"),
            "split": primary_config.get("split", "train"),
            "revision": os.getenv("HF_DATASET_REVISION")
            or primary_config.get("revision"),
            "row_limit": row_limit,
            "rows_loaded": rows_loaded,
        },
        "runtime": {
            "python": platform.python_version(),
            "packages": runtime_packages,
        },
        "outputs": _output_inventory(directories),
    }


def write_run_manifest(
    project_root: str | Path,
    config_path: str | Path | None = None,
) -> Path:
    root = Path(project_root).resolve()
    config_file = Path(config_path) if config_path else root / "configs" / "pipeline.yaml"
    if not config_file.is_absolute():
        config_file = root / config_file
    config = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    manifest_path = (
        resolve_configured_path(config, "artifacts", "processed_dir", root)
        / MANIFEST_NAME
    )
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(build_run_manifest(root, config_file), indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest_path


def _manifest_schema_errors(manifest: Any) -> list[str]:
    if not isinstance(manifest, dict):
        return ["manifest must be a JSON object"]
    required_strings = (
        "created_at",
        "config_sha256",
        "dependencies_sha256",
        "code_sha256",
    )
    errors = [
        f"missing or invalid '{key}'"
        for key in required_strings
        if not isinstance(manifest.get(key), str) or not manifest[key]
    ]
    if manifest.get("schema_version") != MANIFEST_VERSION:
        errors.append(f"unsupported schema_version (expected {MANIFEST_VERSION})")
    if not isinstance(manifest.get("dataset"), dict):
        errors.append("missing or invalid 'dataset' object")
    if not isinstance(manifest.get("runtime"), dict):
        errors.append("missing or invalid 'runtime' object")
    else:
        runtime = manifest["runtime"]
        if not isinstance(runtime.get("python"), str) or not runtime["python"]:
            errors.append("missing or invalid runtime.python")
        packages = runtime.get("packages")
        if not isinstance(packages, dict) or any(
            not isinstance(name, str)
            or (version is not None and not isinstance(version, str))
            for name, version in (packages.items() if isinstance(packages, dict) else [])
        ):
            errors.append("missing or invalid runtime.packages mapping")
    dataset = manifest.get("dataset")
    if isinstance(dataset, dict):
        if not isinstance(dataset.get("repo_id"), str) or not dataset["repo_id"]:
            errors.append("missing or invalid dataset.repo_id")
        if not isinstance(dataset.get("split"), str) or not dataset["split"]:
            errors.append("missing or invalid dataset.split")
        revision = dataset.get("revision")
        if revision is not None and not isinstance(revision, str):
            errors.append("invalid dataset.revision")
        for key in ("row_limit", "rows_loaded"):
            value = dataset.get(key)
            if value is not None and (
                not isinstance(value, int) or isinstance(value, bool) or value < 1
            ):
                errors.append(f"invalid dataset.{key}")
    for key in ("config_sha256", "dependencies_sha256", "code_sha256"):
        value = manifest.get(key)
        if isinstance(value, str) and not re.fullmatch(r"[0-9a-f]{64}", value):
            errors.append(f"invalid {key} digest")
    try:
        datetime.fromisoformat(manifest.get("created_at", ""))
    except (TypeError, ValueError):
        errors.append("invalid created_at timestamp")
    revision = manifest.get("git_revision")
    if revision is not None and (
        not isinstance(revision, str)
        or not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", revision)
    ):
        errors.append("invalid git_revision")
    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict):
        errors.append("missing or invalid 'outputs' object")
    else:
        for group in ("processed", "artifacts", "reports"):
            entries = outputs.get(group)
            if not isinstance(entries, list):
                errors.append(f"missing or invalid outputs.{group} list")
                continue
            for index, entry in enumerate(entries):
                if not isinstance(entry, dict):
                    errors.append(f"outputs.{group}[{index}] must be an object")
                    continue
                if (
                    not isinstance(entry.get("path"), str)
                    or not isinstance(entry.get("size_bytes"), int)
                    or not isinstance(entry.get("modified_ns"), int)
                ):
                    errors.append(f"outputs.{group}[{index}] has invalid file metadata")
                elif (
                    Path(entry["path"]).is_absolute()
                    or ".." in Path(entry["path"]).parts
                    or entry["size_bytes"] < 0
                    or entry["modified_ns"] < 0
                ):
                    errors.append(f"outputs.{group}[{index}] contains unsafe metadata")
    return errors


def validate_run_manifest(
    manifest_path: str | Path,
    project_root: str | Path,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Validate manifest structure and detect changed configuration, code, or outputs."""
    path = Path(manifest_path)
    if not path.is_file():
        return {"status": "missing", "warnings": ["Run manifest is missing."]}
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return {
            "status": "invalid",
            "warnings": [f"Run manifest could not be read: {error}"],
        }

    schema_errors = _manifest_schema_errors(manifest)
    if schema_errors:
        return {
            "status": "invalid",
            "warnings": ["Run manifest schema validation failed: " + "; ".join(schema_errors)],
            "manifest": manifest,
        }

    root = Path(project_root).resolve()
    config_file = Path(config_path) if config_path else root / "configs" / "pipeline.yaml"
    if not config_file.is_absolute():
        config_file = root / config_file
    try:
        config = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        return {
            "status": "invalid",
            "warnings": [f"Pipeline configuration could not be read: {error}"],
            "manifest": manifest,
        }
    if not isinstance(config, dict):
        return {
            "status": "invalid",
            "warnings": ["Pipeline configuration must be a YAML object."],
            "manifest": manifest,
        }
    warnings = []
    try:
        if manifest["config_sha256"] != _config_fingerprint(config_file):
            warnings.append("Pipeline configuration changed since artifacts were generated.")
        if manifest["dependencies_sha256"] != _dependency_fingerprint(root):
            warnings.append("Dependency specifications changed since artifacts were generated.")
        if manifest["code_sha256"] != code_fingerprint(root):
            warnings.append("Pipeline source or notebook code changed since artifacts were generated.")
        current_outputs = _output_inventory(_output_directories(config, root))
    except (OSError, ValueError, yaml.YAMLError) as error:
        return {
            "status": "invalid",
            "warnings": [f"Run freshness could not be checked: {error}"],
            "manifest": manifest,
        }
    for group in ("processed", "artifacts", "reports"):
        expected = {
            entry["path"]: (entry["size_bytes"], entry["modified_ns"])
            for entry in manifest["outputs"][group]
        }
        current = {
            entry["path"]: (entry["size_bytes"], entry["modified_ns"])
            for entry in current_outputs[group]
        }
        if expected != current:
            warnings.append(f"Generated {group} files changed since the manifest was written.")
    return {
        "status": "stale" if warnings else "current",
        "warnings": warnings,
        "manifest": manifest,
    }

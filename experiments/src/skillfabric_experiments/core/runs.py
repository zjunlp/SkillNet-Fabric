from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tomllib
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import skillfabric

import skillfabric_experiments
from skillfabric_experiments.core.artifacts import atomic_write_json, read_json_object
from skillfabric_experiments.core.config import ConfigError, ensure_no_secrets
from skillfabric_experiments.paths import EXPERIMENT_ROOT

MANIFEST_NAME = "run_manifest.json"
SCHEMA_VERSION = 1
_TRANSITIONS = {
    "created": frozenset({"created", "running", "failed", "complete"}),
    "running": frozenset({"running", "failed", "complete"}),
    "failed": frozenset({"failed", "running"}),
    "complete": frozenset({"complete"}),
}


class RunManifestError(ValueError):
    """Raised when a run manifest is unsafe or incompatible."""


def create_run_manifest(
    run_root: str | Path,
    *,
    run_id: str,
    benchmark: str,
    method: str,
    condition: str,
    config: Mapping[str, Any],
    dataset: Mapping[str, Any],
    graph: Mapping[str, Any] | None,
    expected_tasks: int,
) -> Path:
    _require_text("run_id", run_id)
    _require_text("benchmark", benchmark)
    _require_text("method", method)
    _require_text("condition", condition)
    _require_count("expected_tasks", expected_tasks)
    resolved_config = _json_object(config, "config")
    resolved_dataset = _json_object(dataset, "dataset")
    resolved_graph = None if graph is None else _json_object(graph, "graph")
    try:
        ensure_no_secrets(resolved_config)
        ensure_no_secrets(resolved_dataset)
        ensure_no_secrets(resolved_graph)
    except ConfigError as error:
        raise RunManifestError(str(error)) from error

    root = Path(run_root)
    path = root / MANIFEST_NAME
    immutable = {
        "run": {
            "id": run_id,
            "benchmark": benchmark,
            "method": method,
            "condition": condition,
        },
        "config": resolved_config,
        "dataset": resolved_dataset,
        "graph": resolved_graph,
        "provenance": build_run_provenance(resolved_config),
    }
    if path.exists():
        existing = read_run_manifest(root)
        expected = {
            **immutable,
            "expected_tasks": expected_tasks,
        }
        actual = {
            "run": existing.get("run"),
            "config": existing.get("config"),
            "dataset": existing.get("dataset"),
            "graph": existing.get("graph"),
            "provenance": existing.get("provenance"),
            "expected_tasks": existing.get("status", {}).get("expected_tasks"),
        }
        if actual != expected:
            raise RunManifestError("existing run manifest has an incompatible configuration")
        if "source" in existing:
            existing.pop("source")
            atomic_write_json(path, existing)
        return path

    now = _timestamp()
    payload = {
        "schema_version": SCHEMA_VERSION,
        **immutable,
        "status": {
            "state": "created",
            "expected_tasks": expected_tasks,
            "completed_tasks": 0,
        },
        "artifacts": {},
        "created_at": now,
        "updated_at": now,
    }
    root.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, payload)
    return path


def read_run_manifest(run_root: str | Path) -> dict[str, Any]:
    path = Path(run_root) / MANIFEST_NAME
    if not path.is_file():
        raise RunManifestError(f"run manifest is not a regular file: {path}")
    try:
        payload = read_json_object(path, label="run manifest")
    except ValueError as error:
        raise RunManifestError(f"cannot read run manifest {path}: {error}") from error
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise RunManifestError("unsupported run manifest schema version")
    return payload


def update_run_status(
    run_root: str | Path,
    *,
    state: str,
    completed_tasks: int,
    artifacts: Mapping[str, str] | None = None,
) -> None:
    manifest = read_run_manifest(run_root)
    status = manifest.get("status")
    if not isinstance(status, dict):
        raise RunManifestError("run manifest status must be an object")
    current_state = status.get("state")
    if current_state not in _TRANSITIONS or state not in _TRANSITIONS[current_state]:
        raise RunManifestError(f"invalid run status transition: {current_state!r} -> {state!r}")

    expected_tasks = status.get("expected_tasks")
    _require_count("expected_tasks", expected_tasks)
    _require_count("completed_tasks", completed_tasks)
    if completed_tasks > expected_tasks:
        raise RunManifestError("completed_tasks cannot exceed expected_tasks")
    if state == "complete" and completed_tasks != expected_tasks:
        raise RunManifestError("a complete run must contain every expected task")

    status["state"] = state
    status["completed_tasks"] = completed_tasks
    if artifacts is not None:
        if not all(
            isinstance(key, str) and isinstance(value, str) for key, value in artifacts.items()
        ):
            raise RunManifestError("run artifacts must map strings to strings")
        manifest["artifacts"] = dict(artifacts)
    manifest["updated_at"] = _timestamp()
    atomic_write_json(Path(run_root) / MANIFEST_NAME, manifest)


def _timestamp() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _json_object(value: Mapping[str, Any], label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise RunManifestError(f"{label} must be a JSON object")
    return {key: _json_value(item, label) for key, item in value.items()}


def _json_value(value: Any, label: str) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Mapping):
        return _json_object(value, label)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_json_value(item, label) for item in value]
    raise RunManifestError(f"{label} contains a non-JSON value: {type(value).__name__}")


def build_run_provenance(config: Mapping[str, Any]) -> dict[str, Any]:
    """Build immutable source, configuration, artifact, and model provenance."""

    canonical = json.dumps(
        dict(config),
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return {
        "git_commit": _git_commit(),
        "software_versions": {
            "skillnet-fabric": _source_version("pyproject.toml", skillfabric.__version__),
            "skillfabric-experiments": _source_version(
                "experiments/pyproject.toml",
                skillfabric_experiments.__version__,
            ),
        },
        "config_sha256": "sha256:" + hashlib.sha256(canonical).hexdigest(),
        "model_ids": sorted(_model_ids(config)),
    }


def _git_commit() -> str:
    supplied = os.environ.get("SKILLFABRIC_GIT_COMMIT")
    if supplied:
        if not re.fullmatch(r"[0-9a-f]{40}", supplied):
            raise RunManifestError(
                "SKILLFABRIC_GIT_COMMIT must be a full 40-character lowercase SHA"
            )
        return supplied
    repository = EXPERIMENT_ROOT.parent
    if not (repository / ".git").exists():
        raise RunManifestError(
            "For a source archive or wheel, set SKILLFABRIC_GIT_COMMIT to its source commit"
        )
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repository,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RunManifestError(
            "cannot determine Git commit; set SKILLFABRIC_GIT_COMMIT explicitly"
        ) from exc
    commit = completed.stdout.strip()
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise RunManifestError("Git commit must be a full 40-character lowercase SHA")
    return commit


def _source_version(relative_path: str, fallback: str) -> str:
    path = EXPERIMENT_ROOT.parent / relative_path
    try:
        with path.open("rb") as handle:
            project = tomllib.load(handle).get("project")
    except (OSError, tomllib.TOMLDecodeError):
        return fallback
    version = project.get("version") if isinstance(project, dict) else None
    return version if isinstance(version, str) and version else fallback


def _model_ids(value: Any) -> set[str]:
    results: set[str] = set()
    if isinstance(value, Mapping):
        for child_key, child in value.items():
            name = str(child_key)
            if (
                isinstance(child, str)
                and child.strip()
                and (name == "model" or name.endswith(("_model", "_model_id")))
            ):
                results.add(child.strip())
            else:
                results.update(_model_ids(child))
    elif isinstance(value, (list, tuple)):
        for child in value:
            results.update(_model_ids(child))
    return results


def _require_text(name: str, value: Any) -> None:
    if not isinstance(value, str) or not value.strip():
        raise RunManifestError(f"{name} must be a non-empty string")


def _require_count(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise RunManifestError(f"{name} must be a non-negative integer")


__all__ = [
    "MANIFEST_NAME",
    "RunManifestError",
    "build_run_provenance",
    "create_run_manifest",
    "read_run_manifest",
    "update_run_status",
]

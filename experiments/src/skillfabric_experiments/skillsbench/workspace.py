from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from datetime import datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any

from skillfabric_experiments.core.artifacts import is_sha256_digest, read_json_object
from skillfabric_experiments.paths import EXPERIMENT_ROOT
from skillfabric_experiments.skillsbench.config import (
    DEFAULT_EXECUTE_PARALLEL,
    DEFAULT_ROUTE_PARALLEL,
    ROUTING_LIMITS,
    RUN_MANIFEST_SCHEMA_VERSION,
    RUN_MANIFEST_SUPPORTED_FIELD_SETS,
    SERVER_RPM_CAPACITY,
    TRIAL_SLOTS,
    condition_spec,
)

_SAFE_ID = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._:-]*[A-Za-z0-9])?")


class ResumeMismatchError(RuntimeError):
    """An existing run cannot be resumed with the requested configuration."""


def freeze_json_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping")
    frozen = _freeze_json_value(value, label)
    assert isinstance(frozen, Mapping)
    return frozen


def _freeze_json_value(value: Any, label: str) -> Any:
    if isinstance(value, Mapping):
        items: dict[str, Any] = {}
        keys = tuple(value)
        for key in keys:
            if not isinstance(key, str) or not key or key != key.strip():
                raise ValueError(f"{label} keys must be non-empty trimmed strings")
        for key in sorted(keys):
            items[key] = _freeze_json_value(value[key], f"{label}.{key}")
        return MappingProxyType(items)
    if isinstance(value, (list, tuple)):
        return tuple(
            _freeze_json_value(item, f"{label}[{index}]") for index, item in enumerate(value)
        )
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and value == value and value not in {float("inf"), float("-inf")}:
        return value
    raise ValueError(f"{label} must contain only finite JSON values")


def thaw_json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: thaw_json_value(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [thaw_json_value(item) for item in value]
    return value


@dataclass(frozen=True, slots=True)
class RunSpec:
    run_id: str
    run_root: Path
    model: str
    reasoning_effort: str
    method_id: str
    benchmark_roster_sha256: str
    graph_build_id: str | None = None
    embedding_model_id: str | None = None
    embedding_dimension: int | None = None
    candidate_corpus_sha256: str | None = None
    method_metadata: Mapping[str, Any] = dataclass_field(default_factory=dict)
    graph_workspace: Path | None = dataclass_field(
        default=None,
        repr=False,
        compare=False,
    )
    parent_run_id: str | None = None
    trial_slots: tuple[int, ...] = TRIAL_SLOTS
    route_parallel: int = DEFAULT_ROUTE_PARALLEL
    execute_parallel: int = DEFAULT_EXECUTE_PARALLEL
    server_rpm: int = SERVER_RPM_CAPACITY
    max_selected_skills: int = ROUTING_LIMITS.max_selected_skills
    seed_limit: int = ROUTING_LIMITS.seed_limit
    expanded_limit: int = ROUTING_LIMITS.expanded_limit
    max_depth: int = ROUTING_LIMITS.max_depth

    def __post_init__(self) -> None:
        for name in ("run_id", "method_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or _SAFE_ID.fullmatch(value) is None:
                raise ValueError(f"{name} must be a safe identifier")
        condition = condition_spec(self.method_id)
        if self.parent_run_id is not None and _SAFE_ID.fullmatch(self.parent_run_id) is None:
            raise ValueError("parent_run_id must be null or a safe identifier")
        for name in ("model", "reasoning_effort"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip() or value != value.strip():
                raise ValueError(f"{name} must be a non-empty trimmed string")
        if not is_sha256_digest(self.benchmark_roster_sha256):
            raise ValueError("benchmark_roster_sha256 must be a sha256: digest")

        candidate_digest = self.candidate_corpus_sha256
        if condition.requires_corpus:
            if not is_sha256_digest(candidate_digest):
                raise ValueError(f"{self.method_id} requires a candidate corpus sha256 digest")
        elif candidate_digest is not None:
            raise ValueError(f"{self.method_id} does not use a candidate corpus")

        graph_values = {
            "graph_build_id": self.graph_build_id,
            "graph_workspace": str(self.graph_workspace)
            if self.graph_workspace is not None
            else None,
            "embedding_model_id": self.embedding_model_id,
            "embedding_dimension": self.embedding_dimension,
        }
        if not condition.requires_graph:
            present = sorted(name for name, value in graph_values.items() if value is not None)
            if present:
                raise ValueError(
                    f"{self.method_id} does not use a graph; unexpected fields: {', '.join(present)}"
                )
        else:
            if (
                not isinstance(self.graph_build_id, str)
                or _SAFE_ID.fullmatch(self.graph_build_id) is None
            ):
                raise ValueError(f"{self.method_id} requires graph_build_id as a safe identifier")
            if self.graph_workspace is None:
                raise ValueError(f"{self.method_id} requires graph_workspace")
            if (
                not isinstance(self.embedding_model_id, str)
                or not self.embedding_model_id.strip()
                or self.embedding_model_id != self.embedding_model_id.strip()
            ):
                raise ValueError("embedding_model_id must be a non-empty trimmed string")
            if type(self.embedding_dimension) is not int or self.embedding_dimension < 1:
                raise ValueError("embedding_dimension must be a positive integer")
        if condition.requires_graph:
            graph_workspace = Path(self.graph_workspace).expanduser()
            if not graph_workspace.is_absolute():
                graph_workspace = EXPERIMENT_ROOT / graph_workspace
            object.__setattr__(
                self,
                "graph_workspace",
                graph_workspace.resolve(),
            )
        elif self.graph_workspace is not None:
            raise ValueError(f"{self.method_id} does not use a graph workspace")

        object.__setattr__(
            self,
            "method_metadata",
            freeze_json_mapping(self.method_metadata, "method_metadata"),
        )
        trial_slots = tuple(self.trial_slots)
        if (
            not trial_slots
            or any(type(value) is not int or value < 1 for value in trial_slots)
            or len(set(trial_slots)) != len(trial_slots)
        ):
            raise ValueError("trial_slots must contain unique positive integers")
        object.__setattr__(self, "trial_slots", trial_slots)
        for name in (
            "route_parallel",
            "execute_parallel",
            "server_rpm",
            "max_selected_skills",
            "seed_limit",
            "expanded_limit",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.max_depth) is not int or self.max_depth < 0:
            raise ValueError("max_depth must be a non-negative integer")
        if self.expanded_limit < self.seed_limit:
            raise ValueError("expanded_limit must be at least seed_limit")
        object.__setattr__(self, "run_root", Path(self.run_root).expanduser().resolve())

    def identity(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "method_id": self.method_id,
            "condition": condition_spec(self.method_id).to_dict(),
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "candidate_corpus_sha256": self.candidate_corpus_sha256,
            "method_metadata": thaw_json_value(self.method_metadata),
            "graph_build_id": self.graph_build_id,
            "graph_workspace": (
                _manifest_path(self.graph_workspace) if self.graph_workspace is not None else None
            ),
            "benchmark_roster_sha256": self.benchmark_roster_sha256,
            "embedding": (
                {
                    "model_id": self.embedding_model_id,
                    "dimension": self.embedding_dimension,
                }
                if self.embedding_model_id is not None
                else None
            ),
            "trials": list(self.trial_slots),
            "max_selected_skills": self.max_selected_skills,
            "routing": {
                "seed_limit": self.seed_limit,
                "expanded_limit": self.expanded_limit,
                "max_depth": self.max_depth,
            },
            "parallelism": {
                "route": self.route_parallel,
                "execute": self.execute_parallel,
                "server_rpm": self.server_rpm,
            },
        }


def _manifest_path(path: Path) -> str:
    try:
        return path.relative_to(EXPERIMENT_ROOT).as_posix()
    except ValueError:
        return str(path)


def load_run_spec(run_root: str | Path) -> RunSpec:
    raw_root = Path(run_root).expanduser()
    if raw_root.is_symlink() or not raw_root.is_dir():
        raise ResumeMismatchError(f"run root is missing or invalid: {raw_root}")
    root = raw_root.resolve()
    try:
        payload = read_json_object(root / "run_manifest.json", label="run manifest")
        if (
            frozenset(payload) not in RUN_MANIFEST_SUPPORTED_FIELD_SETS
            or payload["schema_version"] != RUN_MANIFEST_SCHEMA_VERSION
        ):
            raise ValueError("run manifest must use canonical top-level fields")
        created_at = payload["created_at"]
        if not isinstance(created_at, str) or datetime.fromisoformat(created_at).tzinfo is None:
            raise ValueError("run manifest created_at must be timezone-aware")

        identity = payload["identity"]
        identity_fields = {
            "run_id",
            "method_id",
            "condition",
            "model",
            "reasoning_effort",
            "candidate_corpus_sha256",
            "method_metadata",
            "graph_build_id",
            "graph_workspace",
            "benchmark_roster_sha256",
            "embedding",
            "trials",
            "max_selected_skills",
            "routing",
            "parallelism",
        }
        if not isinstance(identity, dict) or set(identity) != identity_fields:
            raise ValueError("run manifest identity must use canonical fields")
        parallelism = identity["parallelism"]
        if not isinstance(parallelism, dict) or set(parallelism) != {
            "route",
            "execute",
            "server_rpm",
        }:
            raise ValueError("run manifest parallelism must use canonical fields")
        routing = identity["routing"]
        if not isinstance(routing, dict) or set(routing) != {
            "seed_limit",
            "expanded_limit",
            "max_depth",
        }:
            raise ValueError("run manifest routing must use canonical fields")
        embedding = identity["embedding"]
        if embedding is not None and (
            not isinstance(embedding, dict) or set(embedding) != {"model_id", "dimension"}
        ):
            raise ValueError("run manifest embedding identity must use canonical fields")
        lineage = payload["lineage"]
        if not isinstance(lineage, dict) or set(lineage) != {"parent_run_id"}:
            raise ValueError("run manifest lineage must use canonical fields")

        tasks = payload["tasks"]
        if not isinstance(tasks, list) or not tasks:
            raise ValueError("run manifest tasks must be a non-empty list")
        task_ids: list[str] = []
        for item in tasks:
            if not isinstance(item, dict) or set(item) != {"task_id", "digest", "difficulty"}:
                raise ValueError("run manifest task must use canonical fields")
            task_id = item["task_id"]
            if not isinstance(task_id, str) or _SAFE_ID.fullmatch(task_id) is None:
                raise ValueError("run manifest task ID is invalid")
            if not is_sha256_digest(item["digest"]):
                raise ValueError("run manifest task digest is invalid")
            if item["difficulty"] not in {"easy", "medium", "hard"}:
                raise ValueError("run manifest task difficulty is invalid")
            task_ids.append(task_id)
        if task_ids != sorted(set(task_ids)):
            raise ValueError("run manifest tasks must be unique and sorted")
        spec = RunSpec(
            run_id=identity["run_id"],
            run_root=root,
            model=identity["model"],
            reasoning_effort=identity["reasoning_effort"],
            method_id=identity["method_id"],
            candidate_corpus_sha256=identity["candidate_corpus_sha256"],
            method_metadata=identity["method_metadata"],
            graph_build_id=identity["graph_build_id"],
            graph_workspace=identity["graph_workspace"],
            benchmark_roster_sha256=identity["benchmark_roster_sha256"],
            embedding_model_id=embedding["model_id"] if embedding is not None else None,
            embedding_dimension=embedding["dimension"] if embedding is not None else None,
            parent_run_id=lineage["parent_run_id"],
            trial_slots=tuple(identity["trials"]),
            route_parallel=parallelism["route"],
            execute_parallel=parallelism["execute"],
            server_rpm=parallelism["server_rpm"],
            max_selected_skills=identity["max_selected_skills"],
            seed_limit=routing["seed_limit"],
            expanded_limit=routing["expanded_limit"],
            max_depth=routing["max_depth"],
        )
        if spec.identity() != identity:
            raise ValueError("run manifest identity differs from the resolved configuration")
    except (KeyError, TypeError, ValueError) as exc:
        raise ResumeMismatchError(f"run manifest is invalid: {root}") from exc
    return spec


__all__ = [
    "ResumeMismatchError",
    "RunSpec",
    "freeze_json_mapping",
    "load_run_spec",
    "thaw_json_value",
]

"""Strict JSON contracts shared by SkillRouter experiment stages."""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from types import MappingProxyType
from typing import Any, Literal, TypeAlias

SCHEMA_VERSION = 1

JsonScalar: TypeAlias = bool | int | float | str | None
JsonValue: TypeAlias = JsonScalar | tuple["JsonValue", ...] | Mapping[str, "JsonValue"]
JsonObject: TypeAlias = Mapping[str, JsonValue]
AttemptStatus = Literal["completed", "failed"]
TerminalStatus = Literal["completed_nonempty", "completed_empty", "route_failed"]
ArtifactKind = Literal["file", "directory"]

_SAFE_ID = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._:-]*[A-Za-z0-9])?")
_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True, slots=True)
class BenchmarkTask:
    """The route-visible subset of one benchmark task."""

    task_id: str
    instruction_text: str

    def __post_init__(self) -> None:
        _require_safe_id("task_id", self.task_id)
        _require_text("instruction_text", self.instruction_text)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "task_id": self.task_id,
            "instruction_text": self.instruction_text,
        }

    @classmethod
    def from_dict(cls, payload: Any) -> BenchmarkTask:
        record = _require_record(
            payload,
            {"schema_version", "task_id", "instruction_text"},
            "BenchmarkTask",
        )
        return cls(
            task_id=_require_text("task_id", record["task_id"]),
            instruction_text=_require_text(
                "instruction_text",
                record["instruction_text"],
            ),
        )


@dataclass(frozen=True, slots=True)
class RouteRequest:
    """One label-free request sent to a routing method."""

    run_id: str
    trace_id: str
    task: BenchmarkTask
    budget: int

    def __post_init__(self) -> None:
        _require_safe_id("run_id", self.run_id)
        _require_safe_id("trace_id", self.trace_id)
        if not isinstance(self.task, BenchmarkTask):
            raise ValueError("task must be a BenchmarkTask")
        _require_budget(self.budget)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "trace_id": self.trace_id,
            "task": self.task.to_dict(),
            "budget": self.budget,
        }

    @classmethod
    def from_dict(cls, payload: Any) -> RouteRequest:
        record = _require_record(
            payload,
            {"schema_version", "run_id", "trace_id", "task", "budget"},
            "RouteRequest",
        )
        return cls(
            run_id=_require_text("run_id", record["run_id"]),
            trace_id=_require_text("trace_id", record["trace_id"]),
            task=BenchmarkTask.from_dict(record["task"]),
            budget=_require_budget(record["budget"]),
        )


@dataclass(frozen=True, slots=True)
class MethodMetadata:
    """Publishable identity and protocol metadata for one routing method."""

    method: str
    model: str
    reasoning_effort: str
    details: JsonObject = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_safe_id("method", self.method)
        _require_text("model", self.model)
        _require_text("reasoning_effort", self.reasoning_effort)
        object.__setattr__(self, "details", freeze_json_object(self.details, "details"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "method": self.method,
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "details": copy_json_object(self.details, "details"),
        }

    @classmethod
    def from_dict(cls, payload: Any) -> MethodMetadata:
        record = _require_record(
            payload,
            {"schema_version", "method", "model", "reasoning_effort", "details"},
            "MethodMetadata",
        )
        return cls(
            method=_require_text("method", record["method"]),
            model=_require_text("model", record["model"]),
            reasoning_effort=_require_text(
                "reasoning_effort",
                record["reasoning_effort"],
            ),
            details=copy_json_object(record["details"], "details"),
        )


@dataclass(frozen=True, slots=True)
class CapabilityBlocker:
    """One fail-closed reason a routing method cannot run."""

    code: str
    message: str
    details: JsonObject = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_safe_id("code", self.code)
        _require_text("message", self.message)
        object.__setattr__(self, "details", freeze_json_object(self.details, "details"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "code": self.code,
            "message": self.message,
            "details": copy_json_object(self.details, "details"),
        }

    @classmethod
    def from_dict(cls, payload: Any) -> CapabilityBlocker:
        record = _require_record(
            payload,
            {"schema_version", "code", "message", "details"},
            "CapabilityBlocker",
        )
        return cls(
            code=_require_text("code", record["code"]),
            message=_require_text("message", record["message"]),
            details=copy_json_object(record["details"], "details"),
        )


@dataclass(frozen=True, slots=True)
class CapabilityReport:
    """Preflight outcome for a routing method."""

    capable: bool
    blockers: tuple[CapabilityBlocker, ...] = ()
    details: JsonObject = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.capable, bool):
            raise ValueError("capable must be a boolean")
        _require_instances("blockers", self.blockers, CapabilityBlocker)
        if self.capable and self.blockers:
            raise ValueError("capable reports must not contain blockers")
        if not self.capable and not self.blockers:
            raise ValueError("incapable reports require at least one blocker")
        _require_unique(tuple(blocker.code for blocker in self.blockers), "blocker codes")
        object.__setattr__(self, "details", freeze_json_object(self.details, "details"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "capable": self.capable,
            "blockers": [blocker.to_dict() for blocker in self.blockers],
            "details": copy_json_object(self.details, "details"),
        }

    @classmethod
    def from_dict(cls, payload: Any) -> CapabilityReport:
        record = _require_record(
            payload,
            {"schema_version", "capable", "blockers", "details"},
            "CapabilityReport",
        )
        if not isinstance(record["blockers"], list):
            raise ValueError("CapabilityReport blockers must be a JSON array")
        return cls(
            capable=_require_boolean("capable", record["capable"]),
            blockers=tuple(CapabilityBlocker.from_dict(item) for item in record["blockers"]),
            details=copy_json_object(record["details"], "details"),
        )


@dataclass(frozen=True, slots=True)
class AttemptRecord:
    """Observable accounting and failure data for one routing attempt."""

    attempt: int
    status: AttemptStatus
    duration_seconds: float
    usage: JsonObject = field(default_factory=dict)
    cost: float | None = None
    error_class: str | None = None
    sanitized_error: str | None = None
    artifact_paths: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_integer("attempt", self.attempt, minimum=1)
        if not isinstance(self.status, str) or self.status not in {"completed", "failed"}:
            raise ValueError("attempt status must be 'completed' or 'failed'")
        object.__setattr__(
            self,
            "duration_seconds",
            _require_number("duration_seconds", self.duration_seconds, minimum=0),
        )
        object.__setattr__(self, "usage", freeze_json_object(self.usage, "usage"))
        object.__setattr__(self, "cost", _optional_number("cost", self.cost, minimum=0))
        _validate_error_fields(
            failed=self.status == "failed",
            error_class=self.error_class,
            sanitized_error=self.sanitized_error,
            label="failed attempts",
        )
        _require_relative_paths("artifact_paths", self.artifact_paths)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "attempt": self.attempt,
            "status": self.status,
            "duration_seconds": self.duration_seconds,
            "usage": copy_json_object(self.usage, "usage"),
            "cost": self.cost,
            "error_class": self.error_class,
            "sanitized_error": self.sanitized_error,
            "artifact_paths": list(self.artifact_paths),
        }

    @classmethod
    def from_dict(cls, payload: Any) -> AttemptRecord:
        record = _require_record(
            payload,
            {
                "schema_version",
                "attempt",
                "status",
                "duration_seconds",
                "usage",
                "cost",
                "error_class",
                "sanitized_error",
                "artifact_paths",
            },
            "AttemptRecord",
        )
        status = record["status"]
        if not isinstance(status, str) or status not in {"completed", "failed"}:
            raise ValueError("attempt status must be 'completed' or 'failed'")
        return cls(
            attempt=_require_integer("attempt", record["attempt"], minimum=1),
            status=status,
            duration_seconds=_require_number(
                "duration_seconds",
                record["duration_seconds"],
                minimum=0,
            ),
            usage=copy_json_object(record["usage"], "usage"),
            cost=_optional_number("cost", record["cost"], minimum=0),
            error_class=_optional_text("error_class", record["error_class"]),
            sanitized_error=_optional_text(
                "sanitized_error",
                record["sanitized_error"],
            ),
            artifact_paths=_string_tuple("artifact_paths", record["artifact_paths"]),
        )


@dataclass(frozen=True, slots=True)
class MethodRouteResult:
    """One routing method's terminal native selection."""

    method: str
    budget: int
    status: TerminalStatus
    raw_items: tuple[str, ...]
    native_items: tuple[str, ...]
    graph_skill_ids: tuple[str, ...]
    invalid_items: tuple[str, ...]
    selected_count: int
    attempts: tuple[AttemptRecord, ...]
    latency: float
    usage: JsonObject
    cost: float | None
    error_class: str | None = None
    sanitized_error: str | None = None
    method_artifacts: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_safe_id("method", self.method)
        _validate_route_outcome(
            budget=self.budget,
            status=self.status,
            raw_items=self.raw_items,
            native_items=self.native_items,
            graph_skill_ids=self.graph_skill_ids,
            invalid_items=self.invalid_items,
            selected_count=self.selected_count,
            attempts=self.attempts,
            error_class=self.error_class,
            sanitized_error=self.sanitized_error,
        )
        object.__setattr__(
            self,
            "latency",
            _require_number("latency", self.latency, minimum=0),
        )
        object.__setattr__(self, "usage", freeze_json_object(self.usage, "usage"))
        object.__setattr__(self, "cost", _optional_number("cost", self.cost, minimum=0))
        _require_relative_paths("method_artifacts", self.method_artifacts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "method": self.method,
            "budget": self.budget,
            "status": self.status,
            "raw_items": list(self.raw_items),
            "native_items": list(self.native_items),
            "graph_skill_ids": list(self.graph_skill_ids),
            "invalid_items": list(self.invalid_items),
            "selected_count": self.selected_count,
            "attempts": [attempt.to_dict() for attempt in self.attempts],
            "latency": self.latency,
            "usage": copy_json_object(self.usage, "usage"),
            "cost": self.cost,
            "error_class": self.error_class,
            "sanitized_error": self.sanitized_error,
            "method_artifacts": list(self.method_artifacts),
        }

    @classmethod
    def from_dict(cls, payload: Any) -> MethodRouteResult:
        record = _require_record(payload, _ROUTE_RESULT_FIELDS, "MethodRouteResult")
        return cls(
            method=_require_text("method", record["method"]),
            budget=_require_budget(record["budget"]),
            status=_terminal_status(record["status"]),
            raw_items=_string_tuple("raw_items", record["raw_items"]),
            native_items=_string_tuple("native_items", record["native_items"]),
            graph_skill_ids=_string_tuple(
                "graph_skill_ids",
                record["graph_skill_ids"],
            ),
            invalid_items=_string_tuple("invalid_items", record["invalid_items"]),
            selected_count=_require_integer(
                "selected_count",
                record["selected_count"],
                minimum=0,
            ),
            attempts=_attempt_tuple(record["attempts"]),
            latency=_require_number("latency", record["latency"], minimum=0),
            usage=copy_json_object(record["usage"], "usage"),
            cost=_optional_number("cost", record["cost"], minimum=0),
            error_class=_optional_text("error_class", record["error_class"]),
            sanitized_error=_optional_text(
                "sanitized_error",
                record["sanitized_error"],
            ),
            method_artifacts=_string_tuple(
                "method_artifacts",
                record["method_artifacts"],
            ),
        )


@dataclass(frozen=True, slots=True)
class ArtifactManifestEntry:
    """Immutable byte identity for one declared method artifact root."""

    path: str
    kind: ArtifactKind
    size_bytes: int
    sha256: str

    def __post_init__(self) -> None:
        _require_relative_paths("artifact manifest path", (self.path,))
        if self.kind not in {"file", "directory"}:
            raise ValueError("artifact manifest kind must be 'file' or 'directory'")
        _require_integer("artifact manifest size_bytes", self.size_bytes, minimum=0)
        if not isinstance(self.sha256, str) or _SHA256.fullmatch(self.sha256) is None:
            raise ValueError("artifact manifest sha256 must be a lowercase SHA-256 digest")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "path": self.path,
            "kind": self.kind,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
        }

    @classmethod
    def from_dict(cls, payload: Any) -> ArtifactManifestEntry:
        record = _require_record(
            payload,
            {"schema_version", "path", "kind", "size_bytes", "sha256"},
            "ArtifactManifestEntry",
        )
        kind = record["kind"]
        if kind not in {"file", "directory"}:
            raise ValueError("artifact manifest kind must be 'file' or 'directory'")
        return cls(
            path=_require_text("artifact manifest path", record["path"]),
            kind=kind,
            size_bytes=_require_integer(
                "artifact manifest size_bytes",
                record["size_bytes"],
                minimum=0,
            ),
            sha256=_require_text("artifact manifest sha256", record["sha256"]),
        )


@dataclass(frozen=True, slots=True)
class TerminalResult:
    """Strict, self-contained result used for checkpoint resume."""

    run_id: str
    trace_id: str
    task_id: str
    method_metadata: MethodMetadata
    capability: CapabilityReport
    budget: int
    status: TerminalStatus
    raw_items: tuple[str, ...]
    native_items: tuple[str, ...]
    graph_skill_ids: tuple[str, ...]
    prediction_ids: tuple[str, ...]
    invalid_items: tuple[str, ...]
    selected_count: int
    attempts: tuple[AttemptRecord, ...]
    latency: float
    usage: JsonObject
    cost: float | None
    error_class: str | None = None
    sanitized_error: str | None = None
    method_artifacts: tuple[str, ...] = ()
    artifact_manifest: tuple[ArtifactManifestEntry, ...] = ()

    def __post_init__(self) -> None:
        _require_safe_id("run_id", self.run_id)
        _require_safe_id("trace_id", self.trace_id)
        _require_safe_id("task_id", self.task_id)
        if not isinstance(self.method_metadata, MethodMetadata):
            raise ValueError("method_metadata must be MethodMetadata")
        if not isinstance(self.capability, CapabilityReport):
            raise ValueError("capability must be CapabilityReport")
        _validate_route_outcome(
            budget=self.budget,
            status=self.status,
            raw_items=self.raw_items,
            native_items=self.native_items,
            graph_skill_ids=self.graph_skill_ids,
            invalid_items=self.invalid_items,
            selected_count=self.selected_count,
            attempts=self.attempts,
            error_class=self.error_class,
            sanitized_error=self.sanitized_error,
        )
        _require_text_tuple("prediction_ids", self.prediction_ids)
        _require_unique(self.prediction_ids, "prediction_ids")
        if len(self.prediction_ids) != len(self.graph_skill_ids):
            raise ValueError("prediction_ids must correspond one-to-one with graph_skill_ids")
        if self.status == "route_failed" and self.prediction_ids:
            raise ValueError("route_failed results require empty prediction_ids")
        object.__setattr__(
            self,
            "latency",
            _require_number("latency", self.latency, minimum=0),
        )
        object.__setattr__(self, "usage", freeze_json_object(self.usage, "usage"))
        object.__setattr__(self, "cost", _optional_number("cost", self.cost, minimum=0))
        if not self.capability.capable and self.status != "route_failed":
            raise ValueError("an incapable capability report requires route_failed status")
        _require_relative_paths("method_artifacts", self.method_artifacts)
        _require_instances("artifact_manifest", self.artifact_manifest, ArtifactManifestEntry)
        manifest_paths = tuple(entry.path for entry in self.artifact_manifest)
        _require_unique(manifest_paths, "artifact manifest paths")
        declared_paths = tuple(
            sorted(
                {
                    *self.method_artifacts,
                    *(path for attempt in self.attempts for path in attempt.artifact_paths),
                }
            )
        )
        if manifest_paths != declared_paths:
            raise ValueError("artifact manifest paths must exactly match declared artifacts")

    @classmethod
    def from_method_result(
        cls,
        *,
        request: RouteRequest,
        method_metadata: MethodMetadata,
        capability: CapabilityReport,
        result: MethodRouteResult,
        prediction_ids: tuple[str, ...],
        artifact_manifest: tuple[ArtifactManifestEntry, ...] = (),
    ) -> TerminalResult:
        if result.method != method_metadata.method:
            raise ValueError("method result does not match method metadata")
        if result.budget != request.budget:
            raise ValueError("method result budget does not match route request")
        if not capability.capable and result.status != "route_failed":
            raise ValueError("capability blocker requires a route_failed method result")
        return cls(
            run_id=request.run_id,
            trace_id=request.trace_id,
            task_id=request.task.task_id,
            method_metadata=method_metadata,
            capability=capability,
            budget=result.budget,
            status=result.status,
            raw_items=result.raw_items,
            native_items=result.native_items,
            graph_skill_ids=result.graph_skill_ids,
            prediction_ids=prediction_ids,
            invalid_items=result.invalid_items,
            selected_count=result.selected_count,
            attempts=result.attempts,
            latency=result.latency,
            usage=result.usage,
            cost=result.cost,
            error_class=result.error_class,
            sanitized_error=result.sanitized_error,
            method_artifacts=result.method_artifacts,
            artifact_manifest=artifact_manifest,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "trace_id": self.trace_id,
            "task_id": self.task_id,
            "method_metadata": self.method_metadata.to_dict(),
            "capability": self.capability.to_dict(),
            "budget": self.budget,
            "status": self.status,
            "raw_items": list(self.raw_items),
            "native_items": list(self.native_items),
            "graph_skill_ids": list(self.graph_skill_ids),
            "prediction_ids": list(self.prediction_ids),
            "invalid_items": list(self.invalid_items),
            "selected_count": self.selected_count,
            "attempts": [attempt.to_dict() for attempt in self.attempts],
            "latency": self.latency,
            "usage": copy_json_object(self.usage, "usage"),
            "cost": self.cost,
            "error_class": self.error_class,
            "sanitized_error": self.sanitized_error,
            "method_artifacts": list(self.method_artifacts),
            "artifact_manifest": [entry.to_dict() for entry in self.artifact_manifest],
        }

    @classmethod
    def from_dict(cls, payload: Any) -> TerminalResult:
        record = _require_record(payload, _TERMINAL_RESULT_FIELDS, "TerminalResult")
        return cls(
            run_id=_require_text("run_id", record["run_id"]),
            trace_id=_require_text("trace_id", record["trace_id"]),
            task_id=_require_text("task_id", record["task_id"]),
            method_metadata=MethodMetadata.from_dict(record["method_metadata"]),
            capability=CapabilityReport.from_dict(record["capability"]),
            budget=_require_budget(record["budget"]),
            status=_terminal_status(record["status"]),
            raw_items=_string_tuple("raw_items", record["raw_items"]),
            native_items=_string_tuple("native_items", record["native_items"]),
            graph_skill_ids=_string_tuple(
                "graph_skill_ids",
                record["graph_skill_ids"],
            ),
            prediction_ids=_string_tuple(
                "prediction_ids",
                record["prediction_ids"],
            ),
            invalid_items=_string_tuple("invalid_items", record["invalid_items"]),
            selected_count=_require_integer(
                "selected_count",
                record["selected_count"],
                minimum=0,
            ),
            attempts=_attempt_tuple(record["attempts"]),
            latency=_require_number("latency", record["latency"], minimum=0),
            usage=copy_json_object(record["usage"], "usage"),
            cost=_optional_number("cost", record["cost"], minimum=0),
            error_class=_optional_text("error_class", record["error_class"]),
            sanitized_error=_optional_text(
                "sanitized_error",
                record["sanitized_error"],
            ),
            method_artifacts=_string_tuple(
                "method_artifacts",
                record["method_artifacts"],
            ),
            artifact_manifest=_artifact_manifest_tuple(record["artifact_manifest"]),
        )


_ROUTE_RESULT_FIELDS = {
    "schema_version",
    "method",
    "budget",
    "status",
    "raw_items",
    "native_items",
    "graph_skill_ids",
    "invalid_items",
    "selected_count",
    "attempts",
    "latency",
    "usage",
    "cost",
    "error_class",
    "sanitized_error",
    "method_artifacts",
}

_TERMINAL_RESULT_FIELDS = {
    "schema_version",
    "run_id",
    "trace_id",
    "task_id",
    "method_metadata",
    "capability",
    "budget",
    "status",
    "raw_items",
    "native_items",
    "graph_skill_ids",
    "prediction_ids",
    "invalid_items",
    "selected_count",
    "attempts",
    "latency",
    "usage",
    "cost",
    "error_class",
    "sanitized_error",
    "method_artifacts",
    "artifact_manifest",
}


def _require_record(payload: Any, fields: set[str], label: str) -> dict[str, Any]:
    if not isinstance(payload, dict) or set(payload) != fields:
        raise ValueError(f"{label} must use the canonical fields")
    version = payload["schema_version"]
    if type(version) is not int or version != SCHEMA_VERSION:
        raise ValueError(f"{label} schema_version must be {SCHEMA_VERSION}")
    return payload


def _validate_route_outcome(
    *,
    budget: Any,
    status: Any,
    raw_items: Any,
    native_items: Any,
    graph_skill_ids: Any,
    invalid_items: Any,
    selected_count: Any,
    attempts: Any,
    error_class: Any,
    sanitized_error: Any,
) -> None:
    checked_budget = _require_budget(budget)
    checked_status = _terminal_status(status)
    for name, values in (
        ("raw_items", raw_items),
        ("native_items", native_items),
        ("graph_skill_ids", graph_skill_ids),
        ("invalid_items", invalid_items),
    ):
        _require_text_tuple(name, values)
        _require_unique(values, name)
    if not set(invalid_items).issubset(set(native_items)):
        raise ValueError("invalid_items must be a subset of native_items")
    count = _require_integer("selected_count", selected_count, minimum=0)
    if count != len(native_items):
        raise ValueError("selected_count must equal the number of native_items")
    if count > checked_budget:
        raise ValueError("selected_count must not exceed budget")
    _validate_attempts(attempts, checked_status)

    failed = checked_status == "route_failed"
    _validate_error_fields(
        failed=failed,
        error_class=error_class,
        sanitized_error=sanitized_error,
        label="route_failed results",
    )
    if checked_status == "completed_nonempty" and not native_items:
        raise ValueError("completed_nonempty results require native_items")
    if checked_status in {"completed_empty", "route_failed"} and native_items:
        raise ValueError(f"{checked_status} results require empty native_items")
    if checked_status == "route_failed" and graph_skill_ids:
        raise ValueError("route_failed results require empty graph_skill_ids")
    if checked_status == "route_failed" and invalid_items:
        raise ValueError("route_failed results require empty invalid_items")
    if len(graph_skill_ids) + len(invalid_items) != count:
        raise ValueError("graph_skill_ids and invalid_items must account for selected_count")


def _validate_attempts(attempts: Any, terminal_status: TerminalStatus) -> None:
    _require_instances("attempts", attempts, AttemptRecord)
    expected = tuple(range(1, len(attempts) + 1))
    if tuple(item.attempt for item in attempts) != expected:
        raise ValueError("attempt numbers must be contiguous starting at 1")
    if not attempts:
        if terminal_status != "route_failed":
            raise ValueError("successful results require a completed attempt")
        return
    statuses = tuple(item.status for item in attempts)
    if terminal_status == "route_failed":
        if any(status != "failed" for status in statuses):
            raise ValueError("route_failed results require all attempts to be failed")
        return
    if statuses[-1] != "completed":
        raise ValueError(f"last attempt must be completed for {terminal_status}")
    if any(status != "failed" for status in statuses[:-1]):
        raise ValueError("successful results require preceding attempts to be failed")


def _validate_error_fields(
    *,
    failed: bool,
    error_class: Any,
    sanitized_error: Any,
    label: str,
) -> None:
    if failed:
        if not _is_text(error_class) or not _is_text(sanitized_error):
            raise ValueError(f"{label} require error_class and sanitized_error")
        return
    if error_class is not None or sanitized_error is not None:
        raise ValueError("successful outcomes require null error_class and sanitized_error")


def _require_relative_paths(name: str, values: Any) -> None:
    _require_text_tuple(name, values)
    _require_unique(values, name)
    for value in values:
        path = PurePosixPath(value)
        valid = (
            not path.is_absolute()
            and "\\" not in value
            and ".." not in path.parts
            and value not in {".", ""}
            and path.as_posix() == value
            and not any(unicodedata.category(character) in {"Cc", "Cf"} for character in value)
        )
        if not valid:
            raise ValueError(f"{name} must contain normalized relative paths")


def _attempt_tuple(value: Any) -> tuple[AttemptRecord, ...]:
    if not isinstance(value, list):
        raise ValueError("attempts must be a JSON array")
    return tuple(AttemptRecord.from_dict(item) for item in value)


def _artifact_manifest_tuple(value: Any) -> tuple[ArtifactManifestEntry, ...]:
    if not isinstance(value, list):
        raise ValueError("artifact_manifest must be a JSON array")
    return tuple(ArtifactManifestEntry.from_dict(item) for item in value)


def _string_tuple(name: str, value: Any) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a JSON array")
    result = tuple(_require_text(name, item) for item in value)
    _require_unique(result, name)
    return result


def _terminal_status(value: Any) -> TerminalStatus:
    if not isinstance(value, str) or value not in {
        "completed_nonempty",
        "completed_empty",
        "route_failed",
    }:
        raise ValueError("status must be a canonical terminal status")
    return value


def _require_budget(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("budget must be a positive integer")
    return value


def _require_safe_id(name: str, value: Any) -> str:
    text = _require_text(name, value)
    if _SAFE_ID.fullmatch(text) is None:
        raise ValueError(f"{name} must be a safe identifier")
    return text


def _is_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value) and value == value.strip()


def _require_text(name: str, value: Any) -> str:
    if not _is_text(value):
        raise ValueError(f"{name} must be a non-empty, trimmed string")
    return value


def _optional_text(name: str, value: Any) -> str | None:
    return None if value is None else _require_text(name, value)


def _require_boolean(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")
    return value


def _require_integer(name: str, value: Any, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")
    return value


def _require_number(name: str, value: Any, *, minimum: float) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < minimum
    ):
        raise ValueError(f"{name} must be a finite number of at least {minimum}")
    return float(value)


def _optional_number(name: str, value: Any, *, minimum: float) -> float | None:
    return None if value is None else _require_number(name, value, minimum=minimum)


def _require_text_tuple(name: str, value: Any) -> None:
    if not isinstance(value, tuple):
        raise ValueError(f"{name} must be a tuple")
    for item in value:
        _require_text(name, item)


def _require_instances(name: str, value: Any, item_type: type[Any]) -> None:
    if not isinstance(value, tuple) or any(not isinstance(item, item_type) for item in value):
        raise ValueError(f"{name} must be a tuple of {item_type.__name__} values")


def _require_unique(values: tuple[Any, ...], name: str) -> None:
    if len(values) != len(set(values)):
        raise ValueError(f"{name} must not contain duplicates")


def freeze_json_object(value: Any, name: str) -> JsonObject:
    """Validate, defensively copy, and recursively freeze one JSON object."""

    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{name} must be a JSON-safe object")
    return MappingProxyType({key: freeze_json_value(item, name) for key, item in value.items()})


def freeze_json_value(value: Any, name: str) -> JsonValue:
    """Validate, defensively copy, and recursively freeze one JSON value."""

    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be JSON-safe")
        return value
    if isinstance(value, (list, tuple)):
        return tuple(freeze_json_value(item, name) for item in value)
    if isinstance(value, Mapping) and all(isinstance(key, str) for key in value):
        return MappingProxyType({key: freeze_json_value(item, name) for key, item in value.items()})
    raise ValueError(f"{name} must be JSON-safe")


def copy_json_object(value: Any, name: str) -> dict[str, Any]:
    """Validate and return a detached mutable JSON-object copy."""

    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{name} must be a JSON-safe object")
    return {key: copy_json_value(item, name) for key, item in value.items()}


def copy_json_value(value: Any, name: str) -> JsonValue:
    """Validate and return a detached mutable JSON-value copy."""

    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be JSON-safe")
        return value
    if isinstance(value, (list, tuple)):
        return [copy_json_value(item, name) for item in value]
    if isinstance(value, Mapping) and all(isinstance(key, str) for key in value):
        return {key: copy_json_value(item, name) for key, item in value.items()}
    raise ValueError(f"{name} must be JSON-safe")

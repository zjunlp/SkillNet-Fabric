"""Strict, JSON-safe contracts shared by all SkillsBench experiment stages."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, ClassVar

from skillfabric_experiments.core.artifacts import bytes_sha256, is_sha256_digest
from skillfabric_experiments.skillsbench.config import condition_spec
from skillfabric_experiments.skillsbench.identity import validate_canonical_id

SCHEMA_VERSION = 1
TERMINAL_STATUSES = frozenset(
    {
        "completed",
        "route_failed",
        "planning_failed",
        "package_resolution_failed",
        "execution_failed",
        "verifier_failed",
    }
)
NONTERMINAL_STATUSES = frozenset(
    {
        "pending",
        "preparing",
        "prepared",
        "awaiting_materialization",
        "executing",
    }
)

_SAFE_COMPONENT = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._:-]*[A-Za-z0-9])?")


@dataclass(frozen=True, slots=True)
class TrialKey:
    """Stable identity of one independent task trial."""

    task_id: str
    trial: int
    method_id: str

    def __post_init__(self) -> None:
        _safe_component(self.task_id, "task_id")
        _integer(self.trial, "trial", minimum=1)
        _safe_component(self.method_id, "method_id")
        condition_spec(self.method_id)

    @property
    def trial_name(self) -> str:
        return f"trial-{self.trial:02d}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "trial": self.trial,
            "method_id": self.method_id,
        }

    @classmethod
    def from_dict(cls, payload: Any) -> TrialKey:
        record = _record(payload, {"task_id", "trial", "method_id"}, "TrialKey")
        return cls(
            task_id=_text(record["task_id"], "task_id"),
            trial=record["trial"],
            method_id=_text(record["method_id"], "method_id"),
        )


@dataclass(frozen=True, slots=True)
class TaskPreparationKey:
    """Stable identity of one task-level Route and Planner preparation."""

    task_id: str
    method_id: str

    def __post_init__(self) -> None:
        _safe_component(self.task_id, "task_id")
        _safe_component(self.method_id, "method_id")
        condition_spec(self.method_id)

    def to_dict(self) -> dict[str, str]:
        return {
            "task_id": self.task_id,
            "method_id": self.method_id,
        }

    @classmethod
    def from_dict(cls, payload: Any) -> TaskPreparationKey:
        record = _record(payload, {"task_id", "method_id"}, "TaskPreparationKey")
        return cls(
            task_id=_text(record["task_id"], "task_id"),
            method_id=_text(record["method_id"], "method_id"),
        )


@dataclass(frozen=True, slots=True)
class TrialContext:
    """Route-visible input. Harness-private labels are deliberately absent."""

    run_id: str
    key: TrialKey
    task_digest: str
    task_query: str
    model: str
    reasoning_effort: str
    artifact_root: Path
    graph_build_id: str | None

    def __post_init__(self) -> None:
        _safe_component(self.run_id, "run_id")
        if not isinstance(self.key, TrialKey):
            raise ValueError("key must be a TrialKey")
        _digest(self.task_digest, "task_digest")
        _text(self.task_query, "task_query")
        _text(self.model, "model")
        _text(self.reasoning_effort, "reasoning_effort")
        _condition_graph_build_id(self.key, self.graph_build_id)
        object.__setattr__(self, "artifact_root", Path(self.artifact_root).expanduser().resolve())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "key": self.key.to_dict(),
            "task_digest": self.task_digest,
            "task_query": self.task_query,
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "graph_build_id": self.graph_build_id,
        }

    @classmethod
    def from_dict(cls, payload: Any, *, artifact_root: str | Path) -> TrialContext:
        record = _versioned_record(
            payload,
            {
                "schema_version",
                "run_id",
                "key",
                "task_digest",
                "task_query",
                "model",
                "reasoning_effort",
                "graph_build_id",
            },
            "TrialContext",
        )
        return cls(
            run_id=_text(record["run_id"], "run_id"),
            key=TrialKey.from_dict(record["key"]),
            task_digest=_text(record["task_digest"], "task_digest"),
            task_query=_text(record["task_query"], "task_query"),
            model=_text(record["model"], "model"),
            reasoning_effort=_text(record["reasoning_effort"], "reasoning_effort"),
            artifact_root=Path(artifact_root),
            graph_build_id=record["graph_build_id"],
        )


@dataclass(frozen=True, slots=True)
class StageUsage:
    """Token telemetry for one stage, with price left unknown when unavailable."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_write_input_tokens: int = 0
    attempts: int = 0
    cost_usd: float | None = None

    def __post_init__(self) -> None:
        for name in (
            "input_tokens",
            "output_tokens",
            "cache_read_input_tokens",
            "cache_write_input_tokens",
            "attempts",
        ):
            _integer(getattr(self, name), name, minimum=0)
        if self.cost_usd is not None:
            _number(self.cost_usd, "cost_usd", minimum=0)

    @classmethod
    def combine(cls, items: Sequence[StageUsage]) -> StageUsage:
        """Only report a cost when all contributing stages have a known price."""
        costs = [item.cost_usd for item in items if item.cost_usd is not None]
        return cls(
            input_tokens=sum(item.input_tokens for item in items),
            output_tokens=sum(item.output_tokens for item in items),
            cache_read_input_tokens=sum(item.cache_read_input_tokens for item in items),
            cache_write_input_tokens=sum(item.cache_write_input_tokens for item in items),
            attempts=sum(item.attempts for item in items),
            cost_usd=sum(costs) if costs and len(costs) == len(items) else None,
        )

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_input_tokens": self.cache_read_input_tokens,
            "cache_write_input_tokens": self.cache_write_input_tokens,
            "total_tokens": self.total_tokens,
            "attempts": self.attempts,
            "cost_usd": self.cost_usd,
        }

    @classmethod
    def from_dict(cls, payload: Any) -> StageUsage:
        record = _record(
            payload,
            {
                "input_tokens",
                "output_tokens",
                "cache_read_input_tokens",
                "cache_write_input_tokens",
                "total_tokens",
                "attempts",
                "cost_usd",
            },
            "StageUsage",
        )
        usage = cls(
            input_tokens=record["input_tokens"],
            output_tokens=record["output_tokens"],
            cache_read_input_tokens=record["cache_read_input_tokens"],
            cache_write_input_tokens=record["cache_write_input_tokens"],
            attempts=record["attempts"],
            cost_usd=record["cost_usd"],
        )
        if record["total_tokens"] != usage.total_tokens:
            raise ValueError("StageUsage total_tokens does not match input and output")
        return usage


@dataclass(frozen=True, slots=True)
class PreparedTrial:
    """Immutable output of route and Planner, before packages are materialized."""

    key: TrialKey
    task_digest: str
    model: str
    reasoning_effort: str
    graph_build_id: str | None
    selected_canonical_ids: tuple[str, ...]
    method_prompt: str
    prompt_sha256: str
    route_usage: StageUsage
    planner_usage: StageUsage
    artifact_paths: tuple[str, ...] = ()

    MAX_SELECTED: ClassVar[int] = 10

    def __post_init__(self) -> None:
        if not isinstance(self.key, TrialKey):
            raise ValueError("key must be a TrialKey")
        _digest(self.task_digest, "task_digest")
        _text(self.model, "model")
        _text(self.reasoning_effort, "reasoning_effort")
        _condition_graph_build_id(self.key, self.graph_build_id)
        _nonempty_string(self.method_prompt, "method_prompt")
        _digest(self.prompt_sha256, "prompt_sha256")
        if self.prompt_sha256 != sha256_text(self.method_prompt):
            raise ValueError("prompt digest does not match method_prompt")
        if len(self.selected_canonical_ids) > self.MAX_SELECTED:
            raise ValueError(f"selected_canonical_ids must contain at most {self.MAX_SELECTED} IDs")
        for canonical_id in self.selected_canonical_ids:
            validate_canonical_id(canonical_id, label="selected canonical ID")
        if len(set(self.selected_canonical_ids)) != len(self.selected_canonical_ids):
            raise ValueError("selected_canonical_ids contains duplicates")
        if not isinstance(self.route_usage, StageUsage):
            raise ValueError("route_usage must be StageUsage")
        if not isinstance(self.planner_usage, StageUsage):
            raise ValueError("planner_usage must be StageUsage")
        _relative_paths(self.artifact_paths)

    @classmethod
    def create(
        cls,
        *,
        key: TrialKey,
        task_digest: str,
        model: str,
        reasoning_effort: str,
        graph_build_id: str | None,
        selected_canonical_ids: tuple[str, ...],
        method_prompt: str,
        route_usage: StageUsage,
        planner_usage: StageUsage,
        artifact_paths: tuple[str, ...],
    ) -> PreparedTrial:
        return cls(
            key=key,
            task_digest=task_digest,
            model=model,
            reasoning_effort=reasoning_effort,
            graph_build_id=graph_build_id,
            selected_canonical_ids=tuple(selected_canonical_ids),
            method_prompt=method_prompt,
            prompt_sha256=sha256_text(method_prompt),
            route_usage=route_usage,
            planner_usage=planner_usage,
            artifact_paths=tuple(artifact_paths),
        )

    def to_dict(self) -> dict[str, Any]:
        return _preparation_to_dict(self)

    @classmethod
    def from_dict(cls, payload: Any) -> PreparedTrial:
        record = _versioned_record(
            payload,
            {
                "schema_version",
                "key",
                "task_digest",
                "model",
                "reasoning_effort",
                "graph_build_id",
                "selected_canonical_ids",
                "method_prompt",
                "prompt_sha256",
                "route_usage",
                "planner_usage",
                "artifact_paths",
            },
            "PreparedTrial",
        )
        return cls(
            key=TrialKey.from_dict(record["key"]),
            task_digest=_text(record["task_digest"], "task_digest"),
            model=_text(record["model"], "model"),
            reasoning_effort=_text(record["reasoning_effort"], "reasoning_effort"),
            graph_build_id=record["graph_build_id"],
            selected_canonical_ids=tuple(
                _string_list(record["selected_canonical_ids"], "selected_canonical_ids")
            ),
            method_prompt=_nonempty_string(record["method_prompt"], "method_prompt"),
            prompt_sha256=_text(record["prompt_sha256"], "prompt_sha256"),
            route_usage=StageUsage.from_dict(record["route_usage"]),
            planner_usage=StageUsage.from_dict(record["planner_usage"]),
            artifact_paths=tuple(_string_list(record["artifact_paths"], "artifact_paths")),
        )


@dataclass(frozen=True, slots=True)
class TaskPreparation:
    """Immutable task-level Route and Planner output shared by execution trials."""

    key: TaskPreparationKey
    task_digest: str
    model: str
    reasoning_effort: str
    graph_build_id: str
    selected_canonical_ids: tuple[str, ...]
    method_prompt: str
    prompt_sha256: str
    route_usage: StageUsage
    planner_usage: StageUsage
    artifact_paths: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.key, TaskPreparationKey):
            raise ValueError("key must be a TaskPreparationKey")
        _digest(self.task_digest, "task_digest")
        _text(self.model, "model")
        _text(self.reasoning_effort, "reasoning_effort")
        _text(self.graph_build_id, "graph_build_id")
        _nonempty_string(self.method_prompt, "method_prompt")
        _digest(self.prompt_sha256, "prompt_sha256")
        if self.prompt_sha256 != sha256_text(self.method_prompt):
            raise ValueError("prompt digest does not match method_prompt")
        if len(self.selected_canonical_ids) > PreparedTrial.MAX_SELECTED:
            raise ValueError(
                f"selected_canonical_ids must contain at most {PreparedTrial.MAX_SELECTED} IDs"
            )
        for canonical_id in self.selected_canonical_ids:
            validate_canonical_id(canonical_id, label="selected canonical ID")
        if len(set(self.selected_canonical_ids)) != len(self.selected_canonical_ids):
            raise ValueError("selected_canonical_ids contains duplicates")
        if not isinstance(self.route_usage, StageUsage):
            raise ValueError("route_usage must be StageUsage")
        if not isinstance(self.planner_usage, StageUsage):
            raise ValueError("planner_usage must be StageUsage")
        _relative_paths(self.artifact_paths)

    @classmethod
    def from_prepared_trial(cls, prepared: PreparedTrial) -> TaskPreparation:
        if not isinstance(prepared, PreparedTrial):
            raise TypeError("prepared must be a PreparedTrial")
        return cls(
            key=TaskPreparationKey(prepared.key.task_id, prepared.key.method_id),
            task_digest=prepared.task_digest,
            model=prepared.model,
            reasoning_effort=prepared.reasoning_effort,
            graph_build_id=_text(prepared.graph_build_id, "graph_build_id"),
            selected_canonical_ids=prepared.selected_canonical_ids,
            method_prompt=prepared.method_prompt,
            prompt_sha256=prepared.prompt_sha256,
            route_usage=prepared.route_usage,
            planner_usage=prepared.planner_usage,
            artifact_paths=prepared.artifact_paths,
        )

    def to_dict(self) -> dict[str, Any]:
        return _preparation_to_dict(self)

    @classmethod
    def from_dict(cls, payload: Any) -> TaskPreparation:
        record = _versioned_record(
            payload,
            {
                "schema_version",
                "key",
                "task_digest",
                "model",
                "reasoning_effort",
                "graph_build_id",
                "selected_canonical_ids",
                "method_prompt",
                "prompt_sha256",
                "route_usage",
                "planner_usage",
                "artifact_paths",
            },
            "TaskPreparation",
        )
        return cls(
            key=TaskPreparationKey.from_dict(record["key"]),
            task_digest=_text(record["task_digest"], "task_digest"),
            model=_text(record["model"], "model"),
            reasoning_effort=_text(record["reasoning_effort"], "reasoning_effort"),
            graph_build_id=_text(record["graph_build_id"], "graph_build_id"),
            selected_canonical_ids=tuple(
                _string_list(record["selected_canonical_ids"], "selected_canonical_ids")
            ),
            method_prompt=_nonempty_string(record["method_prompt"], "method_prompt"),
            prompt_sha256=_text(record["prompt_sha256"], "prompt_sha256"),
            route_usage=StageUsage.from_dict(record["route_usage"]),
            planner_usage=StageUsage.from_dict(record["planner_usage"]),
            artifact_paths=tuple(_string_list(record["artifact_paths"], "artifact_paths")),
        )


def _preparation_to_dict(value: PreparedTrial | TaskPreparation) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "key": value.key.to_dict(),
        "task_digest": value.task_digest,
        "model": value.model,
        "reasoning_effort": value.reasoning_effort,
        "graph_build_id": value.graph_build_id,
        "selected_canonical_ids": list(value.selected_canonical_ids),
        "method_prompt": value.method_prompt,
        "prompt_sha256": value.prompt_sha256,
        "route_usage": value.route_usage.to_dict(),
        "planner_usage": value.planner_usage.to_dict(),
        "artifact_paths": list(value.artifact_paths),
    }


@dataclass(frozen=True, slots=True)
class AttemptRecord:
    """One actual execution attempt, including failed attempts and telemetry."""

    attempt: int
    status: str
    artifact_paths: tuple[str, ...]
    usage: StageUsage
    error: str | None = None

    def __post_init__(self) -> None:
        _integer(self.attempt, "attempt", minimum=1)
        if self.status not in {"completed", "failed"}:
            raise ValueError("attempt status must be completed or failed")
        _relative_paths(self.artifact_paths)
        if not isinstance(self.usage, StageUsage):
            raise ValueError("usage must be StageUsage")
        if self.usage.attempts < 1:
            raise ValueError("attempt token telemetry must identify at least one actual attempt")
        if self.status == "completed" and self.error is not None:
            raise ValueError("completed attempt must not have error")
        if self.status == "failed":
            _text(self.error, "failed attempt error")

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempt": self.attempt,
            "status": self.status,
            "artifact_paths": list(self.artifact_paths),
            "usage": self.usage.to_dict(),
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, payload: Any) -> AttemptRecord:
        record = _record(
            payload,
            {"attempt", "status", "artifact_paths", "usage", "error"},
            "AttemptRecord",
        )
        return cls(
            attempt=record["attempt"],
            status=_text(record["status"], "attempt status"),
            artifact_paths=tuple(_string_list(record["artifact_paths"], "artifact_paths")),
            usage=StageUsage.from_dict(record["usage"]),
            error=record["error"],
        )


@dataclass(frozen=True, slots=True)
class TrialRecord:
    """Persistent state of one slot. Terminal records are never retried in place."""

    key: TrialKey
    model: str
    reasoning_effort: str
    task_digest: str
    prompt_sha256: str
    graph_build_id: str | None
    status: str
    reward: float | None = None
    error: str | None = None
    verifier_error: str | None = None
    selected_canonical_ids: tuple[str, ...] = ()
    attempts: tuple[AttemptRecord, ...] = ()
    artifact_paths: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.key, TrialKey):
            raise ValueError("key must be a TrialKey")
        _text(self.model, "model")
        _text(self.reasoning_effort, "reasoning_effort")
        _digest(self.task_digest, "task_digest")
        _digest(self.prompt_sha256, "prompt_sha256")
        _condition_graph_build_id(self.key, self.graph_build_id)
        if self.status not in TERMINAL_STATUSES | NONTERMINAL_STATUSES:
            raise ValueError(f"unsupported trial status: {self.status}")
        if self.status == "completed":
            _number(self.reward, "completed reward", minimum=0, maximum=1)
            if self.error is not None or self.verifier_error is not None:
                raise ValueError("completed trial must have null errors")
        elif self.reward is not None:
            raise ValueError(f"{self.status} must not have reward")
        if self.status in TERMINAL_STATUSES - {"completed"} and not (
            self.error or self.verifier_error
        ):
            raise ValueError(f"{self.status} requires an error")
        for canonical_id in self.selected_canonical_ids:
            validate_canonical_id(canonical_id, label="selected canonical ID")
        if len(set(self.selected_canonical_ids)) != len(self.selected_canonical_ids):
            raise ValueError("selected_canonical_ids contains duplicates")
        attempt_numbers = tuple(item.attempt for item in self.attempts)
        if attempt_numbers != tuple(range(1, len(self.attempts) + 1)):
            raise ValueError("attempt numbers must be contiguous from one")
        if self.status == "completed":
            if not self.attempts:
                raise ValueError("completed trial requires a completed attempt")
            if self.attempts[-1].status != "completed":
                raise ValueError("completed trial requires the final attempt to be completed")
            if any(item.status != "failed" for item in self.attempts[:-1]):
                raise ValueError("only the final attempt may be completed")
            if not any(
                PurePosixPath(path).name == "result.json"
                for path in self.attempts[-1].artifact_paths
            ):
                raise ValueError("completed trial requires a native result artifact")
        _relative_paths(self.artifact_paths)

    @property
    def is_terminal(self) -> bool:
        return self.status in TERMINAL_STATUSES

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "key": self.key.to_dict(),
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "task_digest": self.task_digest,
            "prompt_sha256": self.prompt_sha256,
            "graph_build_id": self.graph_build_id,
            "status": self.status,
            "reward": self.reward,
            "error": self.error,
            "verifier_error": self.verifier_error,
            "selected_canonical_ids": list(self.selected_canonical_ids),
            "attempts": [item.to_dict() for item in self.attempts],
            "artifact_paths": list(self.artifact_paths),
        }

    @classmethod
    def from_dict(cls, payload: Any) -> TrialRecord:
        record = _versioned_record(
            payload,
            {
                "schema_version",
                "key",
                "model",
                "reasoning_effort",
                "task_digest",
                "prompt_sha256",
                "graph_build_id",
                "status",
                "reward",
                "error",
                "verifier_error",
                "selected_canonical_ids",
                "attempts",
                "artifact_paths",
            },
            "TrialRecord",
        )
        attempts = record["attempts"]
        if not isinstance(attempts, list):
            raise ValueError("TrialRecord attempts must be a list")
        return cls(
            key=TrialKey.from_dict(record["key"]),
            model=_text(record["model"], "model"),
            reasoning_effort=_text(record["reasoning_effort"], "reasoning_effort"),
            task_digest=_text(record["task_digest"], "task_digest"),
            prompt_sha256=_text(record["prompt_sha256"], "prompt_sha256"),
            graph_build_id=record["graph_build_id"],
            status=_text(record["status"], "status"),
            reward=record["reward"],
            error=record["error"],
            verifier_error=record["verifier_error"],
            selected_canonical_ids=tuple(
                _string_list(record["selected_canonical_ids"], "selected_canonical_ids")
            ),
            attempts=tuple(AttemptRecord.from_dict(item) for item in attempts),
            artifact_paths=tuple(_string_list(record["artifact_paths"], "artifact_paths")),
        )


def sha256_text(text: str) -> str:
    return bytes_sha256(text.encode("utf-8"))


def _condition_graph_build_id(key: TrialKey, value: Any) -> str | None:
    condition = condition_spec(key.method_id)
    if condition.requires_graph:
        return _text(value, "graph_build_id")
    if value is not None:
        raise ValueError(f"{key.method_id} does not use graph_build_id")
    return None


def _versioned_record(payload: Any, fields: set[str], label: str) -> dict[str, Any]:
    record = _record(payload, fields, label)
    if type(record["schema_version"]) is not int or record["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"{label} schema_version must be {SCHEMA_VERSION}")
    return record


def _record(payload: Any, fields: set[str], label: str) -> dict[str, Any]:
    if not isinstance(payload, dict) or set(payload) != fields:
        raise ValueError(f"{label} must use canonical fields: {', '.join(sorted(fields))}")
    return payload


def _safe_component(value: Any, label: str) -> str:
    text = _text(value, label)
    if _SAFE_COMPONENT.fullmatch(text) is None:
        raise ValueError(f"{label} must be a safe identifier")
    return text


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{label} must be a non-empty, trimmed string")
    return value


def _nonempty_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _digest(value: Any, label: str) -> str:
    text = _text(value, label)
    if not is_sha256_digest(text):
        raise ValueError(f"{label} must be a sha256: digest")
    return text


def _integer(
    value: Any,
    label: str,
    *,
    minimum: int,
    maximum: int | None = None,
) -> int:
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        suffix = "" if maximum is None else f" and at most {maximum}"
        raise ValueError(f"{label} must be an integer of at least {minimum}{suffix}")
    return value


def _number(
    value: Any,
    label: str,
    *,
    minimum: float,
    maximum: float | None = None,
) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < minimum
        or (maximum is not None and value > maximum)
    ):
        raise ValueError(f"{label} must be finite and in the allowed range")
    return float(value)


def _string_list(value: Any, label: str) -> list[str]:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be a list")
    return [_text(item, f"{label} item") for item in value]


def _relative_paths(paths: tuple[str, ...]) -> None:
    for value in paths:
        _text(value, "artifact path")
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts or value != path.as_posix():
            raise ValueError(f"artifact path must be a normalized relative path: {value}")


__all__ = [
    "NONTERMINAL_STATUSES",
    "SCHEMA_VERSION",
    "TERMINAL_STATUSES",
    "AttemptRecord",
    "PreparedTrial",
    "StageUsage",
    "TaskPreparation",
    "TaskPreparationKey",
    "TrialContext",
    "TrialKey",
    "TrialRecord",
    "sha256_text",
]

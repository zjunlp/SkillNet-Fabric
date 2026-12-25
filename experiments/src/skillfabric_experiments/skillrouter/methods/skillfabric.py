"""SkillFabric route-only adapter for the SkillRouter experiment."""

from __future__ import annotations

import json
import math
import re
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from skillfabric.indexing.embeddings import default_embedding_provider

from skillfabric_experiments.skillrouter.artifacts import (
    atomic_write_json,
    atomic_write_jsonl,
    read_regular_bytes,
    sanitize_json,
    sanitize_text,
)
from skillfabric_experiments.skillrouter.config import RunConfig
from skillfabric_experiments.skillrouter.data import strict_json_loads
from skillfabric_experiments.skillrouter.methods.base import MethodContext
from skillfabric_experiments.skillrouter.models import (
    AttemptRecord,
    CapabilityBlocker,
    CapabilityReport,
    MethodMetadata,
    MethodRouteResult,
    RouteRequest,
)
from skillfabric_experiments.skillrouter.skillfabric_prompt import SKILLROUTER_PROMPT_ID


def _default_fabric_factory(**kwargs: Any) -> Any:
    from skillfabric_experiments.core.fabric import ExperimentFabric

    return ExperimentFabric(**kwargs)


def _default_backend_factory(**kwargs: Any) -> Any:
    from skillfabric_experiments.skillrouter.skillfabric_backend import (
        SkillRouterCodexWikiExplorerBackend,
    )

    return SkillRouterCodexWikiExplorerBackend(**kwargs)


class RouteDomainError(RuntimeError):
    """A routing or SDK error recorded as a failed attempt."""

    def __init__(self, cause: Exception) -> None:
        if not isinstance(cause, Exception):
            raise TypeError("route domain errors require an exception")
        super().__init__(str(cause))
        self.cause = cause


class _OperationalEmptyError(RuntimeError):
    """The Explorer trace does not confirm a completed empty selection."""


class _OperationalClosureError(RuntimeError):
    """The route lists skills but the Explorer trace lacks a completion record."""


class SkillFabricMethod:
    """Run one SkillFabric route per request and collect its trace and usage."""

    def __init__(
        self,
        config: RunConfig,
        *,
        fabric_factory: Callable[..., Any] | None = None,
        backend_factory: Callable[..., Any] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not isinstance(config, RunConfig):
            raise ValueError("config must be a RunConfig")
        self.config = config
        self.fabric_factory = fabric_factory or _default_fabric_factory
        self.backend_factory = backend_factory or _default_backend_factory
        self.clock = clock

    def metadata(self) -> MethodMetadata:
        return MethodMetadata(
            method=self.config.method,
            model=self.config.model,
            reasoning_effort=self.config.reasoning_effort,
            details={
                "adapter": "SkillFabricMethod",
                "requires_graph": True,
                "max_selected_skills": self.config.budget,
                "seed_limit": self.config.seed_limit,
                "expanded_limit": self.config.expanded_limit,
                "max_depth": self.config.max_depth,
                "explorer_model": self.config.model,
                "explorer_timeout_seconds": self.config.timeout_seconds,
                "explorer_max_attempts": self.config.max_attempts,
                "explorer_retry_delay_seconds": self.config.retry_delay_seconds,
                "explorer_backend": "SkillRouterCodexWikiExplorerBackend",
                "prompt_id": SKILLROUTER_PROMPT_ID,
            },
        )

    def preflight(self, context: MethodContext) -> CapabilityReport:
        if not isinstance(context, MethodContext):
            raise ValueError("context must be a MethodContext")
        capability = context.preflight_report.capability
        if context.config == self.config:
            return CapabilityReport(
                capable=capability.capable,
                blockers=capability.blockers,
                details=capability.details,
            )
        blockers = (
            *(
                blocker
                for blocker in capability.blockers
                if blocker.code != "method-config-mismatch"
            ),
            CapabilityBlocker(
                code="method-config-mismatch",
                message="Method context does not match the adapter configuration.",
            ),
        )
        return CapabilityReport(
            capable=False,
            blockers=blockers,
            details=capability.details,
        )

    def route(self, request: RouteRequest, artifact_root: Path) -> MethodRouteResult:
        _validate_request(request, self.config)
        started = self.clock()
        attempt_root = Path(artifact_root) / "attempts" / "attempt-01"
        artifact_paths: list[str] = []
        selected: tuple[str, ...] = ()
        usage: dict[str, Any] = {}
        cost: float | None = None
        failure: RouteDomainError | None = None
        trace_source = self.config.graph_workspace / "runs" / request.trace_id
        trace_target = attempt_root / "route_trace"
        redaction_roots = tuple(
            path
            for path in (
                Path(artifact_root),
                self.config.graph_workspace,
                self.config.env_file,
                self.config.runs_root,
                _PROJECT_ROOT,
            )
            if path is not None
        )

        backend = self.backend_factory(
            env_file=self.config.env_file,
            max_selected_skills=request.budget,
            required_selected_skills=request.budget,
            model=self.config.model,
            reasoning_effort=self.config.reasoning_effort,
            execution_timeout_seconds=self.config.timeout_seconds,
            codex_bin=self.config.codex_bin,
        )
        fabric = self.fabric_factory(
            workspace=self.config.graph_workspace,
            env_file=self.config.env_file,
        )
        # Prepared Wikis already contain the ranked candidates.
        retrieval = {}
        if self.config.condition == "main":
            retrieval["embedding_provider"] = default_embedding_provider(
                env_path=self.config.env_file
            )
        try:
            route = fabric.route(
                query=request.task.instruction_text,
                trace_id=request.trace_id,
                max_selected_skills=request.budget,
                required_selected_skills=request.budget,
                seed_limit=self.config.seed_limit,
                expanded_limit=self.config.expanded_limit,
                max_depth=self.config.max_depth,
                explorer_model=self.config.model,
                explorer_timeout_seconds=self.config.timeout_seconds,
                explorer_max_attempts=self.config.max_attempts,
                explorer_retry_delay_seconds=self.config.retry_delay_seconds,
                explorer_backend=backend,
                env_file=self.config.env_file,
                **retrieval,
            )
        except Exception as exc:
            if not _is_recoverable_route_failure(exc, trace_source):
                raise
            failure = RouteDomainError(exc)
            route = None

        route_payload: dict[str, Any] | None = None
        if route is not None:
            candidate_payload = route.to_dict()
            if not isinstance(candidate_payload, dict):
                raise ValueError("SkillFabric route.to_dict() must return a JSON object")
            sanitized_payload = sanitize_json(candidate_payload, roots=redaction_roots)
            if not isinstance(sanitized_payload, dict):
                raise ValueError("SkillFabric route.to_dict() must return a JSON object")
            route_payload = sanitized_payload
            selected = _selected_ids(route.selected_skill_ids, budget=request.budget)

        if route_payload is not None and failure is None:
            route_path = attempt_root / "route.json"
            atomic_write_json(route_path, route_payload)
            artifact_paths.append("attempts/attempt-01/route.json")

        if _copy_trace(
            trace_source,
            trace_target,
            runs_root=self.config.graph_workspace / "runs",
            redaction_roots=redaction_roots,
        ):
            artifact_paths.append("attempts/attempt-01/route_trace")
        usage, cost = _read_usage(trace_target)
        closure_outcome = _trace_closure_outcome(trace_target)
        if failure is None:
            if closure_outcome is None:
                error = (
                    _OperationalClosureError(
                        "non-empty SkillFabric route lacks a validated explorer closure"
                    )
                    if selected
                    else _OperationalEmptyError(
                        "empty SkillFabric route lacks a validated semantic-empty closure"
                    )
                )
                failure = RouteDomainError(error)
            elif selected and closure_outcome != "completed_nonempty":
                raise ValueError("explorer closure outcome contradicts a non-empty route")
            elif not selected and closure_outcome != "completed_empty":
                raise ValueError("explorer closure outcome contradicts an empty route")
        latency = float(self.clock() - started)
        if not math.isfinite(latency) or latency < 0:
            raise ValueError("clock must produce a finite non-negative duration")
        trace_attempts = _trace_attempt_records(
            trace_target,
            fallback_status="failed" if failure is not None else "completed",
            fallback_latency=latency,
            fallback_usage=usage,
            fallback_cost=cost,
            fallback_error=failure,
            fallback_artifacts=tuple(artifact_paths),
        )

        if failure is not None:
            return self._failed_result(
                request,
                artifact_root=Path(artifact_root),
                failure=failure.cause,
                latency=latency,
                usage=usage,
                cost=cost,
                artifact_paths=tuple(artifact_paths),
                attempts=trace_attempts,
            )

        status = "completed_nonempty" if selected else "completed_empty"
        return MethodRouteResult(
            method=self.config.method,
            budget=request.budget,
            status=status,
            raw_items=selected,
            native_items=selected,
            graph_skill_ids=selected,
            invalid_items=(),
            selected_count=len(selected),
            attempts=trace_attempts,
            latency=latency,
            usage=usage,
            cost=cost,
            method_artifacts=tuple(artifact_paths),
        )

    def _failed_result(
        self,
        request: RouteRequest,
        *,
        artifact_root: Path,
        failure: Exception,
        latency: float,
        usage: dict[str, Any],
        cost: float | None,
        artifact_paths: tuple[str, ...],
        attempts: tuple[AttemptRecord, ...] = (),
    ) -> MethodRouteResult:
        error_class = type(failure).__name__
        sanitized_error = _sanitize_error(
            failure,
            roots=tuple(
                path
                for path in (
                    artifact_root,
                    self.config.graph_workspace,
                    self.config.env_file,
                    self.config.runs_root,
                )
                if path is not None
            ),
        )
        if not attempts:
            attempts = (
                AttemptRecord(
                    attempt=1,
                    status="failed",
                    duration_seconds=latency,
                    usage=usage,
                    cost=cost,
                    error_class=error_class,
                    sanitized_error=sanitized_error,
                    artifact_paths=artifact_paths,
                ),
            )
        return MethodRouteResult(
            method=self.config.method,
            budget=request.budget,
            status="route_failed",
            raw_items=(f"{error_class}: {sanitized_error}",),
            native_items=(),
            graph_skill_ids=(),
            invalid_items=(),
            selected_count=0,
            attempts=attempts,
            latency=latency,
            usage=usage,
            cost=cost,
            error_class=error_class,
            sanitized_error=sanitized_error,
            method_artifacts=artifact_paths,
        )


_USAGE_ALIASES = {
    "input_tokens": ("input_tokens", "prompt_tokens"),
    "output_tokens": ("output_tokens", "completion_tokens"),
    "cache_read_input_tokens": ("cache_read_input_tokens", "cached_prompt_tokens"),
    "cache_write_input_tokens": (
        "cache_write_input_tokens",
        "cache_creation_input_tokens",
        "cache_write_prompt_tokens",
    ),
    "billable_input_tokens": ("billable_input_tokens", "billable_prompt_tokens"),
    "reasoning_output_tokens": ("reasoning_output_tokens",),
    "total_tokens": ("total_tokens",),
    "duration_ms": ("duration_ms",),
    "num_turns": ("num_turns",),
    "total_calls": ("total_calls",),
    "attempts": ("attempts",),
}

_INTEGER_USAGE_FIELDS = {
    "input_tokens",
    "output_tokens",
    "cache_read_input_tokens",
    "cache_write_input_tokens",
    "billable_input_tokens",
    "reasoning_output_tokens",
    "total_tokens",
    "num_turns",
    "total_calls",
    "attempts",
}
_PROJECT_ROOT = Path(__file__).resolve().parents[4]
_NAMED_SECRET = re.compile(
    r"\b([A-Za-z0-9_]*(?:KEY|TOKEN|PASSWORD)[A-Za-z0-9_]*)"
    r"\s*(?:=|:|\s)\s*([^\s,;]+)",
    re.IGNORECASE,
)


def _validate_request(request: RouteRequest, config: RunConfig) -> None:
    if not isinstance(request, RouteRequest):
        raise ValueError("request must be a RouteRequest")
    if request.run_id != config.run_id or request.budget != config.budget:
        raise ValueError("route request does not match the adapter configuration")


def _selected_ids(value: Any, *, budget: int) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise ValueError("selected_skill_ids must be a list or tuple")
    selected: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item or item != item.strip():
            raise ValueError("selected_skill_ids must contain non-empty trimmed strings")
        selected.append(item)
    if len(selected) != len(set(selected)):
        raise ValueError("selected_skill_ids must not contain duplicates")
    if len(selected) > budget:
        raise ValueError("selected_skill_ids must not exceed the route budget")
    return tuple(selected)


def _is_recoverable_route_failure(exc: Exception, trace_root: Path) -> bool:
    marker = getattr(exc, "__skillfabric_recoverable_route_failure__", False)
    if marker is True:
        return True
    if not isinstance(exc, (TimeoutError, RuntimeError, ValueError)):
        return False
    explorer_root = trace_root / "explorer"
    error = _optional_trace_object(explorer_root / "error.json", label="explorer error")
    if error is not None:
        error_type = error.get("error_type")
        message = error.get("error")
        if not isinstance(error_type, str) or not error_type.strip():
            raise ValueError("explorer error artifact requires error_type")
        if not isinstance(message, str) or not message.strip():
            raise ValueError("explorer error artifact requires error")
        return True
    validation = _optional_trace_object(
        explorer_root / "validation.json",
        label="explorer validation",
    )
    if validation is None:
        return False
    if set(validation) != {"valid", "errors"}:
        raise ValueError("explorer validation artifact must use canonical fields")
    valid = validation["valid"]
    errors = validation["errors"]
    if not isinstance(valid, bool):
        raise ValueError("explorer validation valid must be boolean")
    if not isinstance(errors, list) or any(
        not isinstance(item, str) or not item.strip() for item in errors
    ):
        raise ValueError("explorer validation errors must be non-empty strings")
    if valid and errors:
        raise ValueError("valid explorer validation may not contain errors")
    if not valid and not errors:
        raise ValueError("invalid explorer validation requires errors")
    return not valid


def _optional_trace_object(path: Path, *, label: str) -> dict[str, Any] | None:
    if not path.exists() and not path.is_symlink():
        return None
    content = read_regular_bytes(path, label=label)
    try:
        text = content.decode("utf-8")
    except UnicodeError as exc:
        raise ValueError(f"{label} must contain UTF-8 JSON") from exc
    payload = strict_json_loads(text, label=label)
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must contain a JSON object")
    return payload


def _copy_trace(
    source: Path,
    target: Path,
    *,
    runs_root: Path,
    redaction_roots: tuple[Path, ...],
) -> bool:
    if source.is_symlink():
        raise ValueError("route trace must not be a symlink")
    if not source.exists():
        return False
    if source.parent != runs_root:
        raise ValueError("route trace must be an immediate child of the graph runs root")
    if not source.is_dir():
        raise ValueError("route trace must be a directory")
    if target.is_symlink() or target.exists():
        raise ValueError("route trace artifact target must not already exist")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.mkdir()
    try:
        _copy_trace_entries(source, target, redaction_roots=redaction_roots)
    except Exception:
        shutil.rmtree(target)
        raise
    shutil.rmtree(source)
    return True


def _copy_trace_entries(
    source: Path,
    target: Path,
    *,
    redaction_roots: tuple[Path, ...],
) -> None:
    for child in sorted(source.iterdir(), key=lambda path: path.name):
        if child.is_symlink():
            raise ValueError("route trace must not contain symlinks")
        destination = target / child.name
        if child.is_dir():
            destination.mkdir()
            _copy_trace_entries(child, destination, redaction_roots=redaction_roots)
        elif child.is_file():
            _copy_sanitized_trace_file(
                child,
                destination,
                redaction_roots=redaction_roots,
            )
        else:
            raise ValueError("route trace must contain only regular files and directories")


def _copy_sanitized_trace_file(
    source: Path,
    target: Path,
    *,
    redaction_roots: tuple[Path, ...],
) -> None:
    try:
        text = source.read_bytes().decode("utf-8")
    except UnicodeError:
        raise ValueError("route trace files must be UTF-8 text") from None
    suffix = source.suffix.casefold()
    if suffix == ".json":
        payload = strict_json_loads(text, label=f"route trace {source.name}")
        atomic_write_json(target, sanitize_json(payload, roots=redaction_roots))
        return
    if suffix == ".jsonl":
        records = [
            sanitize_json(
                strict_json_loads(line, label=f"route trace {source.name}"),
                roots=redaction_roots,
            )
            for line in text.splitlines()
            if line.strip()
        ]
        atomic_write_jsonl(target, records)
        return
    target.write_text(sanitize_text(text, roots=redaction_roots), encoding="utf-8")


def _read_usage(trace_root: Path) -> tuple[dict[str, Any], float | None]:
    path = trace_root / "explorer" / "usage.json"
    if not path.is_file():
        return {}, None
    payload = strict_json_loads(path.read_text(encoding="utf-8"), label="explorer usage")
    if not isinstance(payload, dict):
        raise ValueError("explorer usage must be a JSON object")
    try:
        json.dumps(payload, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("explorer usage must be JSON-safe") from exc
    rows, internal_attempts = _usage_rows(payload)
    usage: dict[str, Any] = {}
    for field, aliases in _USAGE_ALIASES.items():
        values: list[int | float] = []
        for metrics, _wrapper in rows:
            value = _aliased_value(metrics, aliases)
            if value is not None:
                values.append(_usage_number(value, field=field))
        if values:
            usage[field] = sum(values)
    if internal_attempts is not None:
        usage["attempts"] = internal_attempts
    cost = _aggregate_cost(payload, rows)
    return usage, cost


def _trace_attempt_records(
    trace_root: Path,
    *,
    fallback_status: str,
    fallback_latency: float,
    fallback_usage: dict[str, Any],
    fallback_cost: float | None,
    fallback_error: Exception | None,
    fallback_artifacts: tuple[str, ...],
) -> tuple[AttemptRecord, ...]:
    closure_path = trace_root / "explorer" / "closure.json"
    if not closure_path.is_file():
        error_class = type(fallback_error).__name__ if fallback_error is not None else None
        error_text = (
            _sanitize_error(
                fallback_error,
                roots=(trace_root,),
            )
            if fallback_error is not None
            else None
        )
        return (
            AttemptRecord(
                attempt=1,
                status=fallback_status,  # type: ignore[arg-type]
                duration_seconds=fallback_latency,
                usage=fallback_usage,
                cost=fallback_cost,
                error_class=error_class,
                sanitized_error=error_text,
                artifact_paths=fallback_artifacts,
            ),
        )
    payload = strict_json_loads(closure_path.read_text(encoding="utf-8"), label="explorer closure")
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("explorer closure must use schema_version=1")
    rows = payload.get("attempts")
    if not isinstance(rows, list) or not rows:
        raise ValueError("explorer closure must contain attempts")
    records: list[AttemptRecord] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("explorer closure attempts must contain objects")
        status = row.get("status")
        if status not in {"completed", "failed"}:
            raise ValueError("explorer closure attempt status is invalid")
        usage = row.get("usage")
        if not isinstance(usage, dict):
            usage = {}
        artifact_paths = row.get("artifact_paths", [])
        if not isinstance(artifact_paths, list) or any(
            not isinstance(item, str) for item in artifact_paths
        ):
            raise ValueError("explorer closure artifact paths are invalid")
        projected_artifacts = tuple(
            _project_trace_artifact_path(trace_root, item) for item in artifact_paths
        )
        records.append(
            AttemptRecord(
                attempt=row.get("attempt", len(records) + 1),
                status=status,
                duration_seconds=row.get("duration_seconds", 0.0),
                usage=usage,
                cost=row.get("cost_usd"),
                error_class=row.get("error_class"),
                sanitized_error=row.get("sanitized_error"),
                artifact_paths=projected_artifacts,
            )
        )
    return tuple(records)


def _project_trace_artifact_path(trace_root: Path, value: str) -> str:
    relative = Path(value)
    if not value or relative.is_absolute() or ".." in relative.parts:
        raise ValueError("explorer closure artifact path must stay inside the route trace")
    source = trace_root / relative
    if source.is_symlink() or not source.is_file():
        raise ValueError("explorer closure artifact path does not identify a regular trace file")
    return str(Path("attempts") / "attempt-01" / "route_trace" / relative)


def _trace_closure_outcome(trace_root: Path) -> str | None:
    path = trace_root / "explorer" / "closure.json"
    if not path.is_file():
        return None
    payload = strict_json_loads(path.read_text(encoding="utf-8"), label="explorer closure")
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("explorer closure must use schema_version=1")
    status = payload.get("status")
    outcome = payload.get("outcome")
    if outcome not in {"completed_nonempty", "completed_empty", "route_failed"}:
        raise ValueError("explorer closure outcome is invalid")
    attempts = payload.get("attempts")
    if not isinstance(attempts, list) or not attempts:
        raise ValueError("explorer closure must contain attempts")
    attempt_statuses = [row.get("status") if isinstance(row, dict) else None for row in attempts]
    attempt_numbers = [row.get("attempt") if isinstance(row, dict) else None for row in attempts]
    if attempt_numbers != list(range(1, len(attempts) + 1)):
        raise ValueError("explorer closure attempt numbers must be contiguous")
    winning_attempt = payload.get("winning_attempt")
    if status == "completed":
        if outcome not in {"completed_nonempty", "completed_empty"}:
            raise ValueError("explorer closure status contradicts its outcome")
        if winning_attempt != len(attempts) or attempt_statuses[-1] != "completed":
            raise ValueError("explorer closure winning attempt is inconsistent")
        if any(item != "failed" for item in attempt_statuses[:-1]):
            raise ValueError("explorer closure attempts are inconsistent")
    elif status == "route_failed":
        if outcome != "route_failed":
            raise ValueError("explorer closure status contradicts its outcome")
        if winning_attempt is not None or any(item != "failed" for item in attempt_statuses):
            raise ValueError("explorer route_failed closure attempts are inconsistent")
    else:
        raise ValueError("explorer closure status is invalid")
    return outcome


def _usage_rows(
    payload: dict[str, Any],
) -> tuple[list[tuple[dict[str, Any], dict[str, Any]]], int | None]:
    attempts = payload.get("attempts")
    if isinstance(attempts, list):
        rows: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for attempt in attempts:
            if not isinstance(attempt, dict):
                raise ValueError("explorer usage attempts must contain JSON objects")
            metrics = attempt.get("usage", attempt)
            if not isinstance(metrics, dict):
                raise ValueError("explorer usage attempt metrics must be a JSON object")
            rows.append((metrics, attempt))
        return rows, len(rows)
    metrics = payload.get("usage", payload)
    if not isinstance(metrics, dict):
        raise ValueError("explorer usage metrics must be a JSON object")
    return [(metrics, payload)], None


def _aliased_value(metrics: dict[str, Any], aliases: tuple[str, ...]) -> Any:
    for alias in aliases:
        if alias in metrics:
            return metrics[alias]
    return None


def _usage_number(value: Any, *, field: str) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"explorer usage {field} must be numeric")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"explorer usage {field} must be finite and non-negative")
    if field in _INTEGER_USAGE_FIELDS and not isinstance(value, int):
        raise ValueError(f"explorer usage {field} must be an integer")
    return value


def _aggregate_cost(
    payload: dict[str, Any],
    rows: list[tuple[dict[str, Any], dict[str, Any]]],
) -> float | None:
    top_level = _cost_value(payload)
    if top_level is not None and isinstance(payload.get("attempts"), list):
        return float(top_level)
    costs: list[float] = []
    for metrics, wrapper in rows:
        value = _cost_value(metrics)
        if value is None and wrapper is not metrics:
            value = _cost_value(wrapper)
        if value is None:
            return None
        costs.append(float(value))
    return round(sum(costs), 10) if costs else None


def _cost_value(payload: dict[str, Any]) -> int | float | None:
    for key in ("total_cost_usd", "cost_usd"):
        if key in payload:
            value = payload[key]
            if value is None:
                return None
            return _usage_number(value, field="cost")
    return None


def _sanitize_error(exc: Exception, *, roots: tuple[Path, ...]) -> str:
    text = sanitize_text(str(exc), roots=(*roots, _PROJECT_ROOT))
    text = _NAMED_SECRET.sub(lambda match: f"{match.group(1)}=[REDACTED]", text)
    text = re.sub(r"[\x00-\x20\x7f]+", " ", text).strip()
    return (text or "routing failed")[:1000]


__all__ = ["RouteDomainError", "SkillFabricMethod"]

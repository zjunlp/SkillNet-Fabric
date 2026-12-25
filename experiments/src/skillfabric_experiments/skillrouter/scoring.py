"""Score completed SkillRouter route runs."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from skillfabric_experiments.core.runs import read_run_manifest, update_run_status
from skillfabric_experiments.skillrouter.artifacts import (
    append_log_line,
    atomic_write_json,
    atomic_write_jsonl,
    load_terminal_result,
)
from skillfabric_experiments.skillrouter.config import DATA_ROOT
from skillfabric_experiments.skillrouter.data import ScoringLabel, load_scoring_labels
from skillfabric_experiments.skillrouter.identity import IdentityMap, load_identity_map
from skillfabric_experiments.skillrouter.models import (
    TerminalResult,
    copy_json_object,
    freeze_json_object,
)

SCORING_SCHEMA_VERSION = 1
_TERMINAL_STATUSES = ("completed_empty", "completed_nonempty", "route_failed")


@dataclass(frozen=True, slots=True)
class PerTaskMetric:
    task_id: str
    group: str
    status: str
    budget: int
    prediction_ids: tuple[str, ...]
    selected_count: int
    recall: float
    full_coverage: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCORING_SCHEMA_VERSION,
            "task_id": self.task_id,
            "group": self.group,
            "status": self.status,
            "budget": self.budget,
            "prediction_ids": list(self.prediction_ids),
            "selected_count": self.selected_count,
            "recall": self.recall,
            "full_coverage": self.full_coverage,
        }


@dataclass(frozen=True, slots=True)
class TaskDiagnostics:
    task_id: str
    status: str
    selected_count: int
    latency_seconds: float
    cost: float | None
    failure_type: str | None
    usage: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "usage", freeze_json_object(self.usage, "usage"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCORING_SCHEMA_VERSION,
            "task_id": self.task_id,
            "status": self.status,
            "selected_count": self.selected_count,
            "latency_seconds": self.latency_seconds,
            "cost": self.cost,
            "failure_type": self.failure_type,
            "usage": copy_json_object(self.usage, "usage"),
        }


@dataclass(frozen=True, slots=True)
class ScoreOutcome:
    run_root: Path
    per_task: tuple[PerTaskMetric, ...]
    summary: Mapping[str, Any]
    diagnostics: tuple[TaskDiagnostics, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "summary", freeze_json_object(self.summary, "summary"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_root": str(self.run_root),
            "per_task": [item.to_dict() for item in self.per_task],
            "diagnostics": [item.to_dict() for item in self.diagnostics],
            "summary": copy_json_object(self.summary, "summary"),
        }


def score_run(
    run_root: str | Path,
    *,
    data_root: str | Path = DATA_ROOT,
    identity_loader: Callable[[], IdentityMap] | None = None,
    progress_callback: Callable[[str], None] | None = None,
) -> ScoreOutcome:
    """Compute recall and full coverage from retained terminal results."""

    run_path = Path(run_root).expanduser().absolute()
    if run_path.is_symlink():
        raise ValueError("run_root must be a regular directory")
    root = run_path.resolve()
    if not root.is_dir():
        raise ValueError("run_root must be a regular directory")
    _progress(root, "score phase started", progress_callback)
    try:
        outcome = _score(
            root,
            data_root=Path(data_root).expanduser().resolve(),
            identity_loader=identity_loader,
        )
    except Exception as error:
        with suppress(Exception):
            _progress(
                root,
                f"score phase aborted error_class={type(error).__name__} error={error}",
                progress_callback,
            )
        raise
    _progress(
        root,
        f"score phase completed tasks={len(outcome.per_task)}",
        progress_callback,
    )
    return outcome


def _score(
    root: Path,
    *,
    data_root: Path,
    identity_loader: Callable[[], IdentityMap] | None,
) -> ScoreOutcome:
    manifest = read_run_manifest(root)
    run = _object(manifest.get("run"), "run identity")
    config = _object(manifest.get("config"), "run config")
    dataset = _object(manifest.get("dataset"), "dataset")
    method = _text(run.get("method"), "run method")
    run_id = _text(run.get("id"), "run id")
    budget = _positive_integer(config.get("budget"), "budget")
    repetition = _positive_integer(config.get("repetition"), "repetition")
    task_ids = _string_list(dataset.get("task_ids"), "dataset task_ids")

    all_labels = load_scoring_labels(data_root).records
    labels_by_task = {
        label.task_id: label for label in all_labels if label.task_type != "generic_only"
    }
    try:
        labels = {task_id: labels_by_task[task_id] for task_id in task_ids}
    except KeyError as error:
        raise ValueError(f"run contains an unknown scored task: {error.args[0]}") from None
    if any(not label.core_gt_ids for label in labels.values()):
        raise ValueError("every scored task must have non-empty core gold")

    identities = (
        load_identity_map(data_root=data_root) if identity_loader is None else identity_loader()
    )
    if not isinstance(identities, IdentityMap):
        raise ValueError("identity loader must return IdentityMap")
    predictions = _load_predictions(root / "predictions.json", task_ids, budget)
    for task_id, values in predictions.items():
        unknown = [value for value in values if value not in identities.source_to_graph]
        if unknown:
            raise ValueError(f"prediction for {task_id} contains unknown skill IDs")

    terminals = tuple(
        load_terminal_result(
            root / "tasks" / task_id / "result.json",
            expected_task_id=task_id,
            expected_method=method,
            expected_budget=budget,
            expected_run_id=run_id,
        )
        for task_id in task_ids
    )
    for terminal in terminals:
        if terminal.prediction_ids != predictions[terminal.task_id]:
            raise ValueError(
                f"prediction artifact does not match terminal result for {terminal.task_id}"
            )

    metrics, diagnostics, summary = score_terminals(terminals, labels, method, budget, repetition)
    atomic_write_jsonl(root / "per_task_metrics.jsonl", (item.to_dict() for item in metrics))
    atomic_write_jsonl(root / "diagnostics.jsonl", (item.to_dict() for item in diagnostics))
    atomic_write_json(root / "summary.json", summary)
    update_run_status(
        root,
        state="complete",
        completed_tasks=len(task_ids),
        artifacts={
            **manifest.get("artifacts", {}),
            "per_task_metrics": "per_task_metrics.jsonl",
            "diagnostics": "diagnostics.jsonl",
            "summary": "summary.json",
        },
    )
    return ScoreOutcome(root, metrics, summary, diagnostics)


def score_terminals(
    terminals: tuple[TerminalResult, ...],
    labels: dict[str, ScoringLabel],
    method: str,
    budget: int,
    repetition: int,
) -> tuple:
    metrics = tuple(
        _score_terminal(terminal, labels[terminal.task_id], budget) for terminal in terminals
    )
    diagnostics = tuple(_diagnostics(terminal) for terminal in terminals)
    summary = _summary(
        metrics,
        diagnostics,
        method=method,
        budget=budget,
        repetition=repetition,
    )
    return metrics, diagnostics, summary


def _score_terminal(
    terminal: TerminalResult,
    label: ScoringLabel,
    budget: int,
) -> PerTaskMetric:
    gold = set(label.core_gt_ids)
    predicted = set(terminal.prediction_ids[:budget])
    return PerTaskMetric(
        task_id=terminal.task_id,
        group="single" if len(gold) == 1 else "multi",
        status=terminal.status,
        budget=budget,
        prediction_ids=terminal.prediction_ids,
        selected_count=terminal.selected_count,
        recall=len(predicted & gold) / len(gold),
        full_coverage=1.0 if gold.issubset(predicted) else 0.0,
    )


def _diagnostics(terminal: TerminalResult) -> TaskDiagnostics:
    return TaskDiagnostics(
        task_id=terminal.task_id,
        status=terminal.status,
        selected_count=terminal.selected_count,
        latency_seconds=terminal.latency,
        cost=terminal.cost,
        failure_type=terminal.error_class,
        usage=terminal.usage,
    )


def _summary(
    metrics: tuple[PerTaskMetric, ...],
    diagnostics: tuple[TaskDiagnostics, ...],
    *,
    method: str,
    budget: int,
    repetition: int,
) -> dict[str, Any]:
    groups = {
        "all": metrics,
        "single": tuple(item for item in metrics if item.group == "single"),
        "multi": tuple(item for item in metrics if item.group == "multi"),
    }
    return {
        "schema_version": SCORING_SCHEMA_VERSION,
        "phase": "score",
        "method": method,
        "budget": budget,
        "repetition": repetition,
        "task_count": len(metrics),
        "status_counts": {
            status: sum(item.status == status for item in metrics) for status in _TERMINAL_STATUSES
        },
        "groups": {name: _group_summary(items) for name, items in groups.items()},
        "diagnostics": _diagnostic_summary(diagnostics),
    }


def _group_summary(metrics: tuple[PerTaskMetric, ...]) -> dict[str, Any]:
    if not metrics:
        return {
            "count": 0,
            "recall_mean": None,
            "full_coverage_mean": None,
            "avg_selected": None,
        }
    count = len(metrics)
    return {
        "count": count,
        "recall_mean": sum(item.recall for item in metrics) / count,
        "full_coverage_mean": sum(item.full_coverage for item in metrics) / count,
        "avg_selected": sum(item.selected_count for item in metrics) / count,
    }


def _diagnostic_summary(diagnostics: tuple[TaskDiagnostics, ...]) -> dict[str, Any]:
    latencies = [item.latency_seconds for item in diagnostics]
    failures: dict[str, int] = {}
    usage: dict[str, float] = {}
    costs: list[float] = []
    for item in diagnostics:
        if item.failure_type:
            failures[item.failure_type] = failures.get(item.failure_type, 0) + 1
        for key, value in item.usage.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                usage[key] = usage.get(key, 0.0) + float(value)
        if item.cost is not None:
            costs.append(item.cost)
    return {
        "failures": {"count": sum(failures.values()), "types": dict(sorted(failures.items()))},
        "latency_seconds": {
            "count": len(latencies),
            "mean": sum(latencies) / len(latencies) if latencies else None,
            "min": min(latencies) if latencies else None,
            "max": max(latencies) if latencies else None,
        },
        "usage": {
            "available_tasks": sum(bool(item.usage) for item in diagnostics),
            "totals": usage,
        },
        "cost_usd": {
            "available_tasks": len(costs),
            "total": round(sum(costs), 10) if costs else None,
        },
    }


def _load_predictions(
    path: Path,
    task_ids: tuple[str, ...],
    budget: int,
) -> dict[str, tuple[str, ...]]:
    try:
        import json

        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("cannot read predictions.json") from error
    if not isinstance(payload, dict) or set(payload) != set(task_ids):
        raise ValueError("predictions must contain exactly the run task roster")
    result: dict[str, tuple[str, ...]] = {}
    for task_id in task_ids:
        values = payload[task_id]
        if (
            not isinstance(values, list)
            or len(values) > budget
            or len(values) != len(set(values))
            or any(not isinstance(value, str) or not value for value in values)
        ):
            raise ValueError(f"prediction for {task_id} is invalid")
        result[task_id] = tuple(values)
    return result


def _object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _positive_integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _string_list(value: Any, label: str) -> tuple[str, ...]:
    if (
        not isinstance(value, list)
        or not value
        or len(value) != len(set(value))
        or any(not isinstance(item, str) or not item for item in value)
    ):
        raise ValueError(f"{label} must contain unique non-empty strings")
    return tuple(value)


def _progress(
    root: Path,
    message: str,
    callback: Callable[[str], None] | None,
) -> None:
    timestamp = datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
    line = f"[{timestamp}] {message}"
    append_log_line(root / "run.log", line)
    if callback is not None:
        with suppress(Exception):
            callback(line)


__all__ = [
    "SCORING_SCHEMA_VERSION",
    "PerTaskMetric",
    "ScoreOutcome",
    "TaskDiagnostics",
    "score_run",
]

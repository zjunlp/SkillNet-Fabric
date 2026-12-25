"""Aggregate one or more completed SkillRouter runs."""

from __future__ import annotations

import json
import statistics
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from skillfabric_experiments.core.runs import read_run_manifest
from skillfabric_experiments.skillrouter.artifacts import atomic_write_json

_METRICS = ("recall_mean", "full_coverage_mean", "avg_selected")


def aggregate_runs(
    budget_root: str | Path,
    output_path: str | Path | None = None,
    *,
    run_roots: Sequence[str | Path] | None = None,
) -> dict[str, Any]:
    """Aggregate selected completed runs, or every manifested run under one budget."""

    unresolved_root = Path(budget_root).expanduser()
    if unresolved_root.is_symlink():
        raise ValueError(f"budget root must be a regular directory: {unresolved_root}")
    root = unresolved_root.resolve()
    if not root.is_dir():
        raise ValueError(f"budget root must be a regular directory: {root}")
    selected_roots = (
        _validated_run_roots(root, run_roots)
        if run_roots is not None
        else tuple(
            path
            for path in sorted(root.iterdir())
            if path.is_dir()
            and not path.is_symlink()
            and (path / "run_manifest.json").is_file()
            and not (path / "run_manifest.json").is_symlink()
        )
    )
    if not selected_roots:
        raise ValueError("budget root contains no completed run directories")

    summaries: list[dict[str, Any]] = []
    run_ids: list[str] = []
    method: str | None = None
    budget: int | None = None
    repetitions: list[int] = []
    for run_root in selected_roots:
        manifest = read_run_manifest(run_root)
        _validate_completed_manifest(manifest, run_root)
        identity = _object(manifest.get("run"), "run identity")
        config = _object(manifest.get("config"), "run config")
        current_method = _text(identity.get("method"), "method")
        current_budget = _integer(config.get("budget"), "budget")
        repetition = _integer(config.get("repetition"), "repetition")
        if method is None:
            method = current_method
            budget = current_budget
        elif (current_method, current_budget) != (method, budget):
            raise ValueError("runs use different methods or budgets")
        summary = _read_summary(run_root / "summary.json")
        if (
            summary.get("method") != current_method
            or summary.get("budget") != current_budget
            or summary.get("repetition") != repetition
        ):
            raise ValueError(f"summary does not match run manifest: {run_root.name}")
        summaries.append(summary)
        run_ids.append(_text(identity.get("id"), "run id"))
        repetitions.append(repetition)
    if len(repetitions) != len(set(repetitions)):
        raise ValueError("run repetitions must be unique")
    assert method is not None and budget is not None

    report = summarize_runs(summaries, run_ids)
    target = root / "aggregate.json" if output_path is None else Path(output_path)
    target = target.expanduser().resolve()
    if any(target.is_relative_to(run_root) for run_root in selected_roots):
        raise ValueError("aggregate output may not be inside a run directory")
    atomic_write_json(target, report)
    return report


def summarize_runs(summaries: list[dict], run_ids: list[str]) -> dict:
    method = summaries[0]["method"]
    budget = summaries[0]["budget"]
    repetitions = [row["repetition"] for row in summaries]
    group_names = tuple(summaries[0]["groups"])
    if any(tuple(summary["groups"]) != group_names for summary in summaries):
        raise ValueError("run summaries use different metric groups")
    groups: dict[str, Any] = {}
    for group in group_names:
        counts = [summary["groups"][group]["count"] for summary in summaries]
        if len(set(counts)) != 1:
            raise ValueError(f"run summaries disagree on {group} task count")
        metrics: dict[str, Any] = {}
        for metric in _METRICS:
            values = [summary["groups"][group][metric] for summary in summaries]
            if any(not isinstance(value, (int, float)) for value in values):
                raise ValueError(f"run summary {group}.{metric} must be numeric")
            numeric = [float(value) for value in values]
            metrics[metric] = {
                "mean": statistics.mean(numeric),
                "sample_std": statistics.stdev(numeric) if len(numeric) > 1 else 0.0,
                "values": [
                    {"run_id": run_id, "value": value}
                    for run_id, value in zip(run_ids, numeric, strict=True)
                ],
            }
        groups[group] = {"count": counts[0], "metrics": metrics}

    overall = groups["all"]["metrics"]
    return {
        "schema_version": 1,
        "phase": "aggregate",
        "method": method,
        "budget": budget,
        "repetitions": repetitions,
        "groups": groups,
        "status_counts_by_run": {
            run_id: summary["status_counts"]
            for run_id, summary in zip(run_ids, summaries, strict=True)
        },
        "diagnostics_by_run": {
            run_id: summary.get("diagnostics", {})
            for run_id, summary in zip(run_ids, summaries, strict=True)
        },
        "main_table": {
            "method": method,
            "budget": budget,
            "units": {
                "recall_at_b": "percent",
                "full_coverage_at_b": "percent",
                "avg_selected": "skills",
            },
            "recall_at_b_mean": 100 * overall["recall_mean"]["mean"],
            "recall_at_b_std": 100 * overall["recall_mean"]["sample_std"],
            "full_coverage_at_b_mean": 100 * overall["full_coverage_mean"]["mean"],
            "full_coverage_at_b_std": 100 * overall["full_coverage_mean"]["sample_std"],
            "avg_selected_mean": overall["avg_selected"]["mean"],
            "avg_selected_std": overall["avg_selected"]["sample_std"],
        },
    }


def _validated_run_roots(
    budget_root: Path,
    values: Sequence[str | Path],
) -> tuple[Path, ...]:
    candidates = tuple(Path(value).expanduser() for value in values)
    if any(candidate.is_symlink() for candidate in candidates):
        raise ValueError("run roots must be regular non-symlink directories")
    roots = tuple(candidate.resolve() for candidate in candidates)
    if not roots:
        raise ValueError("run_roots must contain at least one run")
    if len(roots) != len(set(roots)):
        raise ValueError("run_roots must not contain duplicates")
    for root in roots:
        if root.parent != budget_root or root.is_symlink() or not root.is_dir():
            raise ValueError(f"run root must be an immediate directory under {budget_root}: {root}")
        manifest = root / "run_manifest.json"
        if manifest.is_symlink() or not manifest.is_file():
            raise ValueError(f"run root has no regular manifest: {root}")
    return roots


def _read_summary(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read score summary: {path}") from error
    return _object(payload, "score summary")


def _validate_completed_manifest(manifest: dict[str, Any], run_root: Path) -> None:
    status = _object(manifest.get("status"), "run status")
    expected = _integer(status.get("expected_tasks"), "expected task count")
    completed = _integer(status.get("completed_tasks"), "completed task count")
    if status.get("state") != "complete" or completed != expected:
        raise ValueError(f"run is not complete: {run_root.name}")


def _object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return value


__all__ = ["aggregate_runs"]

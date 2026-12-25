"""Paired aggregation for the SkillRouter localization-exploration analysis."""

from __future__ import annotations

import csv
import io
import math
import os
import secrets
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from skillfabric_experiments.core.runs import read_run_manifest
from skillfabric_experiments.skillrouter.artifacts import atomic_write_json, read_regular_bytes
from skillfabric_experiments.skillrouter.data import (
    ScoringLabels,
    canonical_json_sha256,
    strict_json_loads,
)
from skillfabric_experiments.skillrouter.identity import IdentityMap
from skillfabric_experiments.skillrouter.localization_analysis.protocol import (
    PAPER_ANALYSIS_PROTOCOL,
    LocalizationAnalysisProtocol,
)
from skillfabric_experiments.skillrouter.localization_analysis.ranking import (
    TaskLocalizationRanking,
)
from skillfabric_experiments.skillrouter.localization_analysis.store import LocalizationStore

_TERMINAL_STATUSES = {"completed_nonempty", "completed_empty", "route_failed"}
_USAGE_METRICS = (
    "input_tokens",
    "output_tokens",
    "reasoning_output_tokens",
    "cache_read_input_tokens",
    "total_tokens",
)


@dataclass(frozen=True, slots=True)
class AnalysisTaskScore:
    """One task row parsed from committed score artifacts."""

    task_id: str
    status: str
    recall: float
    full_coverage: float
    selected_count: int
    usage: Mapping[str, int | float]
    latency_seconds: float

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str) or not self.task_id.strip():
            raise ValueError("analysis task score requires a task ID")
        if self.status not in _TERMINAL_STATUSES:
            raise ValueError("analysis task score status is not terminal")
        for name in ("recall", "full_coverage"):
            value = getattr(self, name)
            if not _number(value) or not 0 <= value <= 1:
                raise ValueError(f"analysis task score {name} must be within [0, 1]")
        if type(self.selected_count) is not int or self.selected_count < 0:
            raise ValueError("analysis selected_count must be non-negative")
        if self.status == "route_failed" and self.selected_count != 0:
            raise ValueError("failed analysis routes must select zero skills")
        usage = dict(self.usage)
        if any(
            not isinstance(name, str) or not name or not _number(value) or value < 0
            for name, value in usage.items()
        ):
            raise ValueError("analysis task usage must contain non-negative numeric values")
        object.__setattr__(self, "usage", MappingProxyType(usage))
        if not _number(self.latency_seconds) or self.latency_seconds < 0:
            raise ValueError("analysis latency must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class AnalysisRunScores:
    """One repetition loaded from the current run and score artifacts."""

    model: str
    condition: str
    repetition: int
    task_scores: tuple[AnalysisTaskScore, ...]
    cost_available_tasks: int
    cost_total_usd: float | None
    run_identity: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("analysis score run requires a model")
        if not isinstance(self.condition, str) or not self.condition.strip():
            raise ValueError("analysis score run requires a condition")
        if type(self.repetition) is not int or self.repetition < 1:
            raise ValueError("analysis score run repetition must be positive")
        if not self.task_scores or any(
            not isinstance(row, AnalysisTaskScore) for row in self.task_scores
        ):
            raise ValueError("analysis score run requires task score rows")
        task_ids = tuple(row.task_id for row in self.task_scores)
        if task_ids != tuple(sorted(task_ids)) or len(task_ids) != len(set(task_ids)):
            raise ValueError("analysis score run task rows must be sorted and unique")
        if type(self.cost_available_tasks) is not int or not 0 <= self.cost_available_tasks <= len(
            self.task_scores
        ):
            raise ValueError("analysis cost availability is invalid")
        if (self.cost_available_tasks == 0) != (self.cost_total_usd is None):
            raise ValueError("analysis cost total does not match its availability")
        if self.cost_total_usd is not None and (
            not _number(self.cost_total_usd) or self.cost_total_usd < 0
        ):
            raise ValueError("analysis cost total must be non-negative")
        if not isinstance(self.run_identity, Mapping):
            raise ValueError("analysis score run identity must be a mapping")
        object.__setattr__(self, "run_identity", MappingProxyType(dict(self.run_identity)))


def load_analysis_score_run(
    run_root: str | Path,
    *,
    model: str,
    condition: str,
    repetition: int,
    task_ids: Sequence[str],
    graph_build_id: str,
    protocol: LocalizationAnalysisProtocol = PAPER_ANALYSIS_PROTOCOL,
) -> AnalysisRunScores:
    """Load one scored analysis run from the current manifest format."""

    root = Path(run_root).expanduser().absolute()
    expected_tasks = _task_roster(task_ids)
    expected_run_id = f"run-{repetition:02d}"
    expected_suffix = (
        model,
        "skillfabric",
        f"B{protocol.selection_budget}",
        condition,
        expected_run_id,
    )
    if tuple(root.parts[-5:]) != expected_suffix:
        raise ValueError("analysis model/condition path does not match the requested run")

    manifest = read_run_manifest(root)
    _validate_current_run_manifest(
        manifest,
        model=model,
        condition=condition,
        repetition=repetition,
        task_ids=expected_tasks,
        graph_build_id=graph_build_id,
        protocol=protocol,
    )
    summary = _json_object(
        read_regular_bytes(root / "summary.json", label="score summary"),
        "score summary",
    )
    metrics = _jsonl_objects(
        read_regular_bytes(
            root / "per_task_metrics.jsonl",
            label="per-task metrics",
        ),
        "per-task metrics",
    )
    diagnostics = _jsonl_objects(
        read_regular_bytes(
            root / "diagnostics.jsonl",
            label="task diagnostics",
        ),
        "task diagnostics",
    )
    metric_ids = tuple(_text(row.get("task_id"), "metric task ID") for row in metrics)
    diagnostic_ids = tuple(_text(row.get("task_id"), "diagnostic task ID") for row in diagnostics)
    if metric_ids != expected_tasks or diagnostic_ids != expected_tasks:
        raise ValueError("score artifact task roster mismatch")
    diagnostic_by_task = {
        _text(row.get("task_id"), "diagnostic task ID"): row for row in diagnostics
    }
    task_scores: list[AnalysisTaskScore] = []
    for metric in metrics:
        task_id = _text(metric.get("task_id"), "metric task ID")
        diagnostic = diagnostic_by_task[task_id]
        status = _text(metric.get("status"), "metric status")
        selected_count = _integer(metric.get("selected_count"), "selected count", minimum=0)
        if (
            diagnostic.get("status") != status
            or diagnostic.get("selected_count") != selected_count
            or metric.get("budget") != protocol.selection_budget
            or selected_count > protocol.selection_budget
        ):
            raise ValueError("per-task metrics and diagnostics disagree")
        task_scores.append(
            AnalysisTaskScore(
                task_id=task_id,
                status=status,
                recall=_unit_interval(metric.get("recall"), "recall"),
                full_coverage=_unit_interval(
                    metric.get("full_coverage"),
                    "full coverage",
                ),
                selected_count=selected_count,
                usage=_numeric_mapping(diagnostic.get("usage"), "usage"),
                latency_seconds=_nonnegative_number(
                    diagnostic.get("latency_seconds"),
                    "latency",
                ),
            )
        )
    _cross_check_current_summary(
        summary,
        tuple(task_scores),
        model,
        condition,
        repetition,
        protocol,
    )
    cost = _mapping(
        _mapping(summary.get("diagnostics"), "summary diagnostics").get("cost_usd"),
        "cost summary",
    )
    return AnalysisRunScores(
        model=model,
        condition=condition,
        repetition=repetition,
        task_scores=tuple(task_scores),
        cost_available_tasks=_integer(
            cost.get("available_tasks"),
            "cost available tasks",
            minimum=0,
        ),
        cost_total_usd=_optional_nonnegative_number(cost.get("total"), "cost total"),
        run_identity={
            "run_id": expected_run_id,
            "model": model,
            "condition": condition,
            "repetition": repetition,
            "graph_build_id": graph_build_id,
        },
    )


def validate_analysis_runs(runs: Sequence[AnalysisRunScores]) -> None:
    """Validate that the run matrix shares one graph and task roster."""

    rows = tuple(runs)
    if not rows:
        raise ValueError("analysis validation requires runs")
    task_ids = tuple(row.task_id for row in rows[0].task_scores)
    graph_build_id = rows[0].run_identity.get("graph_build_id")
    for run in rows[1:]:
        if tuple(row.task_id for row in run.task_scores) != task_ids:
            raise ValueError("analysis task roster drift")
        if run.run_identity.get("graph_build_id") != graph_build_id:
            raise ValueError("analysis graph build drift")


def aggregate_localization_analysis(
    *,
    runs_root: str | Path,
    output_root: str | Path,
    store: LocalizationStore,
    labels: ScoringLabels,
    identities: IdentityMap,
    bootstrap_samples: int = 10_000,
    bootstrap_seed: int = 20_270_727,
    protocol: LocalizationAnalysisProtocol | None = None,
) -> dict[str, Any]:
    """Aggregate paired metrics across models, localization budgets, and repetitions."""

    if not isinstance(store, LocalizationStore):
        raise ValueError("aggregate requires a validated LocalizationStore")
    resolved_protocol = store.protocol if protocol is None else protocol
    if not isinstance(labels, ScoringLabels):
        raise ValueError("aggregate requires canonical SkillRouter scoring labels")
    if not isinstance(identities, IdentityMap):
        raise ValueError("aggregate requires a validated SkillRouter identity map")
    task_ids = store.manifest.task_ids
    if labels.task_ids != task_ids:
        raise ValueError("scoring labels do not match the prepared store task roster")
    if len(task_ids) != resolved_protocol.scored_task_count:
        raise ValueError("prepared store task count does not match the configured protocol")
    graph_sources = identities.graph_to_source
    all_sources = frozenset(graph_sources.values())
    if (
        len(graph_sources) != resolved_protocol.full_pool_size
        or len(all_sources) != resolved_protocol.full_pool_size
    ):
        raise ValueError("identity map does not cover the configured full pool")
    gold_by_task = {label.task_id: frozenset(label.core_gt_ids) for label in labels.records}
    unknown_gold = sorted(
        {skill_id for values in gold_by_task.values() for skill_id in values} - all_sources
    )
    if unknown_gold:
        raise ValueError("official gold labels contain IDs outside the identity map")

    finite_conditions = tuple(
        resolved_protocol.condition_label(budget) for budget in resolved_protocol.finite_budgets
    )
    conditions = (*finite_conditions, "FULL")
    candidate_counts = {
        **{
            resolved_protocol.condition_label(budget): budget
            for budget in resolved_protocol.finite_budgets
        },
        "FULL": resolved_protocol.full_pool_size,
    }
    candidates: dict[str, dict[str, frozenset[str]]] = {condition: {} for condition in conditions}
    for task_id in task_ids:
        reference = store.manifest.rankings[task_id]
        payload = _json_object(
            read_regular_bytes(
                store.root / reference["relative_path"],
                label="localization ranking",
            ),
            "localization ranking",
        )
        ranking = TaskLocalizationRanking.from_dict(
            payload,
            protocol=resolved_protocol,
        )
        if (
            ranking.task_id != task_id
            or ranking.ranking_sha256 != reference["ranking_sha256"]
            or ranking.graph_build_id != store.manifest.graph_build_id
            or ranking.graph_fingerprint != store.manifest.graph_fingerprint
        ):
            raise ValueError("prepared ranking identity drift during aggregation")
        source_ranking = tuple(
            identities.resolve_source(row.skill_id) for row in ranking.candidates
        )
        for budget in resolved_protocol.finite_budgets:
            label = resolved_protocol.condition_label(budget)
            realized = source_ranking[:budget]
            if len(realized) != store.manifest.finite_wikis[label][task_id].candidate_count:
                raise ValueError("prepared Wiki candidate count differs from its ranking prefix")
            candidates[label][task_id] = frozenset(realized)
        candidates["FULL"][task_id] = all_sources

    root = Path(runs_root).expanduser().absolute()
    score_runs = tuple(
        load_analysis_score_run(
            root
            / model
            / "skillfabric"
            / f"B{resolved_protocol.selection_budget}"
            / condition
            / f"run-{repetition:02d}",
            model=model,
            condition=condition,
            repetition=repetition,
            task_ids=task_ids,
            graph_build_id=store.manifest.graph_build_id,
            protocol=resolved_protocol,
        )
        for model in resolved_protocol.routing_models
        for condition in conditions
        for repetition in resolved_protocol.repetitions
    )
    validate_analysis_runs(score_runs)
    report = build_analysis_report(
        task_ids=task_ids,
        gold_by_task=gold_by_task,
        candidate_sources_by_condition=candidates,
        runs=score_runs,
        models=resolved_protocol.routing_models,
        conditions=conditions,
        candidate_counts=candidate_counts,
        repetitions=resolved_protocol.repetitions,
        protocol_id=resolved_protocol.protocol_id,
        selection_budget=resolved_protocol.selection_budget,
        bootstrap_samples=bootstrap_samples,
        bootstrap_seed=bootstrap_seed,
    )
    report["inputs"] = {
        "localization_store_sha256": store.manifest.store_sha256,
        "graph_build_id": store.manifest.graph_build_id,
        "graph_snapshot_sha256": store.manifest.graph_fingerprint,
        "task_set_sha256": store.manifest.task_set_sha256,
        "scored_labels_sha256": canonical_json_sha256(
            [label.to_dict() for label in labels.records]
        ),
        "identity_snapshot_sha256": identities.report.snapshot_sha256,
    }
    write_analysis_report(output_root, report)
    return report


def write_analysis_report(
    output_root: str | Path,
    report: Mapping[str, Any],
) -> dict[str, Path]:
    """Write the JSON report and one CSV per metric group."""

    if not isinstance(report, Mapping):
        raise ValueError("analysis report must be a mapping")
    panels = report.get("panels")
    if not isinstance(panels, Mapping) or set(panels) != {
        "localization",
        "routing",
        "efficiency",
    }:
        raise ValueError("analysis report must contain the three canonical panels")
    root = Path(output_root).expanduser().absolute()
    root.mkdir(parents=True, exist_ok=True)
    targets = {
        "report_json": root / "report.json",
        "localization_csv": root / "localization.csv",
        "routing_csv": root / "routing.csv",
        "efficiency_csv": root / "efficiency.csv",
    }
    atomic_write_json(targets["report_json"], dict(report))
    _write_csv(targets["localization_csv"], _localization_csv_rows(panels["localization"]))
    _write_csv(targets["routing_csv"], _routing_csv_rows(panels["routing"]))
    _write_csv(targets["efficiency_csv"], _efficiency_csv_rows(panels["efficiency"]))
    return targets


def _estimate_columns(prefix: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    return {
        f"{prefix}_mean": payload["mean"],
        f"{prefix}_ci95_low": payload["ci95_low"],
        f"{prefix}_ci95_high": payload["ci95_high"],
        f"{prefix}_available_tasks": payload["available_tasks"],
    }


def _localization_csv_rows(rows: Any) -> list[dict[str, Any]]:
    return [
        {
            "condition": row["condition"],
            "localization_budget": row["localization_budget"],
            "realized_candidate_count_mean": row["realized_candidate_count"]["mean"],
            "realized_candidate_count_min": row["realized_candidate_count"]["min"],
            "realized_candidate_count_max": row["realized_candidate_count"]["max"],
            "control_type": row["control_type"],
            "task_count": row["task_count"],
            **_estimate_columns("candidate_gold_recall", row["candidate_gold_recall"]),
            **_estimate_columns("candidate_full_coverage", row["candidate_full_coverage"]),
        }
        for row in rows
    ]


def _routing_csv_rows(rows: Any) -> list[dict[str, Any]]:
    return [
        {
            "model": row["model"],
            "condition": row["condition"],
            "localization_budget": row["localization_budget"],
            "control_type": row["control_type"],
            "task_count": row["task_count"],
            "repetitions": ";".join(str(value) for value in row["repetitions"]),
            "selection_budget": row["selection_budget"],
            **_estimate_columns("final_recall_at_budget", row["final_recall_at_budget"]),
            **_estimate_columns(
                "final_full_coverage_at_budget",
                row["final_full_coverage_at_budget"],
            ),
            **_estimate_columns(
                "conditional_final_full_coverage",
                row["conditional_final_full_coverage"],
            ),
            "conditional_candidate_covered_tasks": row["conditional_candidate_covered_tasks"],
            **_estimate_columns("route_failure_rate", row["route_failure_rate"]),
            **_estimate_columns("selected_count", row["selected_count"]),
        }
        for row in rows
    ]


def _efficiency_csv_rows(rows: Any) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for row in rows:
        output = {
            "model": row["model"],
            "condition": row["condition"],
            "localization_budget": row["localization_budget"],
            "control_type": row["control_type"],
            "task_count": row["task_count"],
            "repetitions": ";".join(str(value) for value in row["repetitions"]),
        }
        for metric in (*_USAGE_METRICS, "tool_calls", "latency_seconds"):
            output.update(_estimate_columns(metric, row[metric]))
            output[f"{metric}_available_observations"] = row[metric]["available_observations"]
        output.update(
            {
                "cost_available_observations": row["cost_available_observations"],
                "cost_usd_total": row["cost_usd_total"],
                "cost_usd_per_task": row["cost_usd_per_task"],
            }
        )
        result.append(output)
    return result


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("analysis CSV panel may not be empty")
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    _atomic_write_text(path, stream.getvalue())


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(8)}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _validate_current_run_manifest(
    manifest: Mapping[str, Any],
    *,
    model: str,
    condition: str,
    repetition: int,
    task_ids: tuple[str, ...],
    graph_build_id: str,
    protocol: LocalizationAnalysisProtocol,
) -> None:
    run = _mapping(manifest.get("run"), "run identity")
    config = _mapping(manifest.get("config"), "run config")
    dataset = _mapping(manifest.get("dataset"), "run dataset")
    graph = _mapping(manifest.get("graph"), "run graph")
    routing = _mapping(config.get("routing"), "routing config")
    expanded_limit = _integer(
        routing.get("expanded_limit"),
        "expanded limit",
        minimum=1,
    )
    if (
        run.get("id") != f"run-{repetition:02d}"
        or run.get("benchmark") != "SkillRouter"
        or run.get("method") != "skillfabric"
        or run.get("condition") != condition
        or config.get("budget") != protocol.selection_budget
        or config.get("repetition") != repetition
        or config.get("model") != model
        or config.get("reasoning_effort") != protocol.reasoning_effort
        or protocol.condition_label(expanded_limit) != condition
        or routing.get("seed_limit") != min(protocol.retrieval_anchor_limit, expanded_limit)
        or routing.get("max_depth") != protocol.max_depth
    ):
        raise ValueError("analysis run manifest does not match its condition")
    if tuple(dataset.get("task_ids", ())) != task_ids:
        raise ValueError("analysis run task roster mismatch")
    if graph.get("build_id") != graph_build_id:
        raise ValueError("analysis run graph build mismatch")


def _json_object(content: bytes, label: str) -> dict[str, Any]:
    try:
        payload = strict_json_loads(content.decode("utf-8"), label=label)
    except (UnicodeError, ValueError) as exc:
        raise ValueError(f"invalid {label}: {exc}") from None
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must contain a JSON object")
    return payload


def _jsonl_objects(content: bytes, label: str) -> tuple[dict[str, Any], ...]:
    try:
        text = content.decode("utf-8")
    except UnicodeError:
        raise ValueError(f"{label} must be UTF-8") from None
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        payload = strict_json_loads(line, label=f"{label}:{line_number}")
        if not isinstance(payload, dict):
            raise ValueError(f"{label}:{line_number} must contain an object")
        rows.append(payload)
    return tuple(rows)


def _cross_check_current_summary(
    summary: Mapping[str, Any],
    scores: tuple[AnalysisTaskScore, ...],
    model: str,
    condition: str,
    repetition: int,
    protocol: LocalizationAnalysisProtocol,
) -> None:
    if (
        summary.get("method") != "skillfabric"
        or summary.get("budget") != protocol.selection_budget
        or summary.get("repetition") != repetition
    ):
        raise ValueError(f"score summary does not match {model}/{condition}")
    expected_statuses = {
        status: sum(row.status == status for row in scores) for status in _TERMINAL_STATUSES
    }
    if summary.get("status_counts") != expected_statuses:
        raise ValueError("score summary status counts disagree with per-task metrics")
    all_group = _mapping(
        _mapping(summary.get("groups"), "summary groups").get("all"),
        "all-task summary",
    )
    expected = {
        "count": len(scores),
        "recall_mean": _mean(tuple(row.recall for row in scores)),
        "full_coverage_mean": _mean(tuple(row.full_coverage for row in scores)),
        "avg_selected": _mean(tuple(row.selected_count for row in scores)),
    }
    if all_group.get("count") != expected["count"] or any(
        not math.isclose(
            _nonnegative_number(all_group.get(field), field),
            expected[field],
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
        for field in ("recall_mean", "full_coverage_mean", "avg_selected")
    ):
        raise ValueError("score summary metrics disagree with per-task metrics")


def build_analysis_report(
    *,
    task_ids: Sequence[str],
    gold_by_task: Mapping[str, frozenset[str]],
    candidate_sources_by_condition: Mapping[str, Mapping[str, frozenset[str]]],
    runs: Sequence[AnalysisRunScores],
    models: Sequence[str],
    conditions: Sequence[str],
    candidate_counts: Mapping[str, int],
    repetitions: Sequence[int],
    protocol_id: str,
    selection_budget: int,
    bootstrap_samples: int = 10_000,
    bootstrap_seed: int = 20_270_727,
) -> dict[str, Any]:
    """Compute localization, routing, and efficiency metrics on matched tasks."""

    ordered_tasks = _task_roster(task_ids)
    ordered_models = _unique_text(models, "models")
    ordered_conditions = _unique_text(conditions, "conditions")
    ordered_repetitions = tuple(repetitions)
    if (
        not ordered_repetitions
        or any(type(value) is not int or value < 1 for value in ordered_repetitions)
        or len(ordered_repetitions) != len(set(ordered_repetitions))
    ):
        raise ValueError("repetitions must contain unique positive integers")
    if not isinstance(protocol_id, str) or not protocol_id.strip():
        raise ValueError("protocol_id must be non-empty text")
    if type(selection_budget) is not int or selection_budget < 1:
        raise ValueError("selection_budget must be a positive integer")
    if set(gold_by_task) != set(ordered_tasks):
        raise ValueError("gold labels do not match the analysis task roster")
    checked_gold: dict[str, frozenset[str]] = {}
    for task_id in ordered_tasks:
        gold = gold_by_task[task_id]
        if (
            not isinstance(gold, frozenset)
            or not gold
            or any(not isinstance(skill_id, str) or not skill_id for skill_id in gold)
        ):
            raise ValueError("analysis gold labels must be non-empty skill-ID sets")
        checked_gold[task_id] = gold
    if set(candidate_sources_by_condition) != set(ordered_conditions):
        raise ValueError("candidate conditions do not match the requested analysis matrix")
    if set(candidate_counts) != set(ordered_conditions):
        raise ValueError("candidate counts do not match the requested analysis matrix")
    candidates: dict[str, dict[str, frozenset[str]]] = {}
    for condition in ordered_conditions:
        rows = candidate_sources_by_condition[condition]
        if set(rows) != set(ordered_tasks):
            raise ValueError("candidate sources do not match the analysis task roster")
        count = candidate_counts[condition]
        if type(count) is not int or count <= 0:
            raise ValueError("candidate counts must be positive integers")
        candidates[condition] = {}
        for task_id in ordered_tasks:
            values = rows[task_id]
            if not isinstance(values, frozenset) or any(
                not isinstance(skill_id, str) or not skill_id for skill_id in values
            ):
                raise ValueError("candidate sources must be skill-ID sets")
            if not values or len(values) > count or (condition == "FULL" and len(values) != count):
                raise ValueError("candidate count does not match the localization budget")
            candidates[condition][task_id] = values

    run_index = _run_matrix(
        runs,
        ordered_models,
        ordered_conditions,
        ordered_tasks,
        ordered_repetitions,
    )
    indices = _bootstrap_indices(
        task_count=len(ordered_tasks),
        samples=bootstrap_samples,
        seed=bootstrap_seed,
    )

    localization_rows: list[dict[str, Any]] = []
    routing_rows: list[dict[str, Any]] = []
    efficiency_rows: list[dict[str, Any]] = []
    for condition in ordered_conditions:
        candidate_recall = []
        candidate_full = []
        realized_counts = []
        for task_id in ordered_tasks:
            gold = checked_gold[task_id]
            hits = len(candidates[condition][task_id] & gold)
            candidate_recall.append(hits / len(gold))
            candidate_full.append(1.0 if hits == len(gold) else 0.0)
            realized_counts.append(len(candidates[condition][task_id]))
        localization_rows.append(
            {
                "condition": condition,
                "localization_budget": candidate_counts[condition],
                "realized_candidate_count": {
                    "mean": _mean(realized_counts),
                    "min": min(realized_counts),
                    "max": max(realized_counts),
                },
                "control_type": _control_type(condition),
                "task_count": len(ordered_tasks),
                "candidate_gold_recall": _estimate(candidate_recall, indices),
                "candidate_full_coverage": _estimate(candidate_full, indices),
            }
        )

        for model in ordered_models:
            condition_runs = tuple(
                run_index[(model, condition, repetition)] for repetition in ordered_repetitions
            )
            by_task = {
                task_id: tuple(
                    next(row for row in run.task_scores if row.task_id == task_id)
                    for run in condition_runs
                )
                for task_id in ordered_tasks
            }
            final_recall = [
                _mean(tuple(row.recall for row in by_task[task_id])) for task_id in ordered_tasks
            ]
            final_full = [
                _mean(tuple(row.full_coverage for row in by_task[task_id]))
                for task_id in ordered_tasks
            ]
            conditional = [
                final_full[index] if candidate_full[index] == 1.0 else None
                for index in range(len(ordered_tasks))
            ]
            failures = [
                _mean(tuple(row.status == "route_failed" for row in by_task[task_id]))
                for task_id in ordered_tasks
            ]
            selected = [
                _mean(tuple(row.selected_count for row in by_task[task_id]))
                for task_id in ordered_tasks
            ]
            routing_rows.append(
                {
                    "model": model,
                    "condition": condition,
                    "localization_budget": candidate_counts[condition],
                    "control_type": _control_type(condition),
                    "task_count": len(ordered_tasks),
                    "repetitions": list(ordered_repetitions),
                    "selection_budget": selection_budget,
                    "final_recall_at_budget": _estimate(final_recall, indices),
                    "final_full_coverage_at_budget": _estimate(final_full, indices),
                    "conditional_final_full_coverage": _estimate(conditional, indices),
                    "conditional_candidate_covered_tasks": sum(
                        value == 1.0 for value in candidate_full
                    ),
                    "route_failure_rate": _estimate(failures, indices),
                    "selected_count": _estimate(selected, indices),
                }
            )

            efficiency: dict[str, Any] = {
                "model": model,
                "condition": condition,
                "localization_budget": candidate_counts[condition],
                "control_type": _control_type(condition),
                "task_count": len(ordered_tasks),
                "repetitions": list(ordered_repetitions),
            }
            for metric in _USAGE_METRICS:
                task_values, observations = _task_usage_values(by_task, ordered_tasks, metric)
                efficiency[metric] = {
                    **_estimate(task_values, indices),
                    "available_observations": observations,
                }
            calls, call_observations = _task_usage_values(
                by_task,
                ordered_tasks,
                "total_calls",
            )
            efficiency["tool_calls"] = {
                **_estimate(calls, indices),
                "available_observations": call_observations,
            }
            latency, latency_observations = _task_optional_values(
                by_task,
                ordered_tasks,
                "latency_seconds",
            )
            efficiency["latency_seconds"] = {
                **_estimate(latency, indices),
                "available_observations": latency_observations,
            }
            cost_available = sum(run.cost_available_tasks for run in condition_runs)
            cost_totals = [
                run.cost_total_usd for run in condition_runs if run.cost_total_usd is not None
            ]
            efficiency["cost_available_observations"] = cost_available
            efficiency["cost_usd_total"] = sum(cost_totals) if cost_totals else None
            efficiency["cost_usd_per_task"] = (
                sum(cost_totals) / cost_available if cost_available else None
            )
            efficiency_rows.append(efficiency)

    run_ids = {
        model: {
            condition: [
                run_index[(model, condition, repetition)].run_identity.get("run_id")
                for repetition in ordered_repetitions
            ]
            for condition in ordered_conditions
        }
        for model in ordered_models
    }
    return {
        "schema_version": 1,
        "phase": "localization_analysis_aggregate",
        "protocol_id": protocol_id,
        "task_count": len(ordered_tasks),
        "models": list(ordered_models),
        "conditions": list(ordered_conditions),
        "repetitions": list(ordered_repetitions),
        "selection_budget": selection_budget,
        "bootstrap": {
            "method": "task-paired percentile bootstrap",
            "samples": bootstrap_samples,
            "seed": bootstrap_seed,
            "confidence": 0.95,
        },
        "run_ids": run_ids,
        "panels": {
            "localization": localization_rows,
            "routing": routing_rows,
            "efficiency": efficiency_rows,
        },
    }


def _run_matrix(
    runs: Sequence[AnalysisRunScores],
    models: tuple[str, ...],
    conditions: tuple[str, ...],
    task_ids: tuple[str, ...],
    repetitions: tuple[int, ...],
) -> dict[tuple[str, str, int], AnalysisRunScores]:
    index: dict[tuple[str, str, int], AnalysisRunScores] = {}
    for run in runs:
        if not isinstance(run, AnalysisRunScores):
            raise ValueError("runs must contain AnalysisRunScores records")
        key = (run.model, run.condition, run.repetition)
        if key in index:
            raise ValueError("analysis matrix contains a duplicate repetition")
        if run.model not in models or run.condition not in conditions:
            raise ValueError("analysis run lies outside the requested matrix")
        if tuple(row.task_id for row in run.task_scores) != task_ids:
            raise ValueError("analysis run task roster mismatch")
        index[key] = run
    expected = {
        (model, condition, repetition)
        for model in models
        for condition in conditions
        for repetition in repetitions
    }
    if set(index) != expected:
        raise ValueError("analysis matrix requires every configured repetition and condition")
    return index


def _task_usage_values(
    by_task: Mapping[str, tuple[AnalysisTaskScore, ...]],
    task_ids: tuple[str, ...],
    metric: str,
) -> tuple[list[float | None], int]:
    result: list[float | None] = []
    observations = 0
    for task_id in task_ids:
        values = [row.usage[metric] for row in by_task[task_id] if metric in row.usage]
        observations += len(values)
        result.append(_mean(values) if values else None)
    return result, observations


def _task_optional_values(
    by_task: Mapping[str, tuple[AnalysisTaskScore, ...]],
    task_ids: tuple[str, ...],
    field: str,
) -> tuple[list[float | None], int]:
    result: list[float | None] = []
    observations = 0
    for task_id in task_ids:
        values = [value for row in by_task[task_id] if (value := getattr(row, field)) is not None]
        observations += len(values)
        result.append(_mean(values) if values else None)
    return result, observations


def _estimate(
    values: Sequence[float | int | bool | None],
    bootstrap_indices: np.ndarray,
) -> dict[str, Any]:
    array = np.asarray(
        [np.nan if value is None else float(value) for value in values],
        dtype=np.float64,
    )
    available = int(np.count_nonzero(~np.isnan(array)))
    if available == 0:
        return {
            "mean": None,
            "ci95_low": None,
            "ci95_high": None,
            "available_tasks": 0,
        }
    sampled = array[bootstrap_indices]
    counts = np.count_nonzero(~np.isnan(sampled), axis=1)
    totals = np.nansum(sampled, axis=1)
    replicate_means = totals[counts > 0] / counts[counts > 0]
    low, high = np.percentile(replicate_means, (2.5, 97.5), method="linear")
    return {
        "mean": float(np.nanmean(array)),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "available_tasks": available,
    }


def _bootstrap_indices(*, task_count: int, samples: int, seed: int) -> np.ndarray:
    if type(samples) is not int or samples < 1:
        raise ValueError("bootstrap_samples must be a positive integer")
    if type(seed) is not int or seed < 0:
        raise ValueError("bootstrap_seed must be a non-negative integer")
    return np.random.default_rng(seed).integers(
        0,
        task_count,
        size=(samples, task_count),
        endpoint=False,
    )


def _task_roster(value: Sequence[str]) -> tuple[str, ...]:
    rows = tuple(value)
    if (
        not rows
        or rows != tuple(sorted(rows))
        or len(rows) != len(set(rows))
        or any(not isinstance(item, str) or not item for item in rows)
    ):
        raise ValueError("analysis task roster must be sorted, unique, and non-empty")
    return rows


def _unique_text(value: Sequence[str], label: str) -> tuple[str, ...]:
    rows = tuple(value)
    if (
        not rows
        or len(rows) != len(set(rows))
        or any(not isinstance(item, str) or not item for item in rows)
    ):
        raise ValueError(f"analysis {label} must be unique non-empty strings")
    return rows


def _control_type(condition: str) -> str:
    return "full_pool" if condition == "FULL" else "graph_prefix"


def _mean(values: Sequence[float | int | bool]) -> float:
    return sum(float(value) for value in values) / len(values)


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return dict(value)


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be non-empty text")
    return value


def _integer(value: Any, label: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{label} must be an integer of at least {minimum}")
    return value


def _nonnegative_number(value: Any, label: str) -> float:
    if not _number(value) or value < 0:
        raise ValueError(f"{label} must be a non-negative number")
    return float(value)


def _optional_nonnegative_number(value: Any, label: str) -> float | None:
    return None if value is None else _nonnegative_number(value, label)


def _unit_interval(value: Any, label: str) -> float:
    number = _nonnegative_number(value, label)
    if number > 1:
        raise ValueError(f"{label} must be within [0, 1]")
    return number


def _numeric_mapping(value: Any, label: str) -> dict[str, float | int]:
    payload = _mapping(value, label)
    if any(
        not isinstance(key, str) or not key or not _number(item) or item < 0
        for key, item in payload.items()
    ):
        raise ValueError(f"{label} must contain non-negative numeric values")
    return payload


def _number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


__all__ = [
    "AnalysisRunScores",
    "AnalysisTaskScore",
    "aggregate_localization_analysis",
    "build_analysis_report",
    "load_analysis_score_run",
    "validate_analysis_runs",
    "write_analysis_report",
]

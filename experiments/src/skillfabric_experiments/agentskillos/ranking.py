"""Adapter around the official AgentSkillOS Bradley-Terry implementation."""

from __future__ import annotations

import asyncio
import json
import math
import os
import random
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Any

from skillfabric.runtime.sdk_env import build_claude_code_sdk_env

from skillfabric_experiments.agentskillos.config import (
    AGENTSKILLOS_ROOT,
    DATA_ROOT,
    DEFAULT_JUDGE_MODEL,
    DEFAULT_JUDGE_REASONING_EFFORT,
)
from skillfabric_experiments.agentskillos.evaluation.agentskillos_official import (
    CheckpointStore,
    compare_artifacts,
    run_ranking,
)
from skillfabric_experiments.agentskillos.outcomes import (
    NATIVE_EXECUTION_STATUSES,
    inspect_run_outcomes,
)
from skillfabric_experiments.agentskillos.sdk import query_judge
from skillfabric_experiments.core.artifacts import (
    atomic_write_json,
    canonical_json_sha256,
    read_json_object,
    tree_sha256_hex,
)
from skillfabric_experiments.core.locking import FileLock
from skillfabric_experiments.core.runs import read_run_manifest

DEFAULT_BOOTSTRAP_RESAMPLES = 10_000
DEFAULT_BOOTSTRAP_SEED = 2027
DEFAULT_CONFIDENCE_LEVEL = 0.95


@dataclass(frozen=True, slots=True)
class _TaskRecord:
    task_id: str
    task_root: Path
    workspace: Path
    native_execution_status: str
    ranking_status: str


@dataclass(frozen=True, slots=True)
class _RankingPreflight:
    task_ids: tuple[str, ...]
    records: dict[str, dict[str, _TaskRecord]]
    ranking_status_by_workspace: dict[Path, str]
    task_coverage: dict[str, Any]
    experiment: dict[str, Any]


ARTIFACT_PATH_POLICY = "isolated-ab-v1"


def ensure_ranking_checkpoint(checkpoint_dir: Path, identity: dict[str, Any]) -> str:
    """Refuse to reuse directional judgments for different inputs or protocols."""
    digest = canonical_json_sha256(identity)
    payload = {"schema_version": 1, "identity_sha256": digest, "identity": identity}
    path = checkpoint_dir / "checkpoint_manifest.json"
    with FileLock(checkpoint_dir / ".manifest.lock"):
        if path.exists():
            if read_json_object(path, label=str(path)) != payload:
                raise ValueError(f"ranking checkpoint configuration does not match: {path}")
        elif any(checkpoint_dir.glob("*.json")):
            raise ValueError(f"Found judgments without a checkpoint manifest: {checkpoint_dir}")
        else:
            atomic_write_json(path, payload)
    return digest


class _RankingStatusCheckpointStore:
    """Make deterministic ranking-status outcomes take precedence over judge caches."""

    def __init__(self, base: Any, forced: Mapping[str, dict[str, Any]]) -> None:
        self._base = base
        self._forced = dict(forced)

    def load(self, key: str) -> dict[str, Any] | None:
        forced = self._forced.get(key)
        if forced is not None:
            return forced
        cached = self._base.load(key)
        if (
            isinstance(cached, dict)
            and isinstance(cached.get("result_detail"), dict)
            and cached["result_detail"].get("raw_preference") == "error"
        ):
            return None
        return cached

    def save(self, key: str, data: dict[str, Any]) -> None:
        if key not in self._forced:
            self._base.save(key, data)


async def _query_with_model(
    query: Callable[..., Awaitable[str]],
    forced_model: str,
    *args: Any,
    **kwargs: Any,
) -> str:
    kwargs["model"] = forced_model
    return await query(*args, **kwargs)


def _preflight_ranking_runs(
    runs: Sequence[Path],
    labels: Sequence[str],
    tasks_dir: Path,
    *,
    expected_tier: str | None = None,
    expected_executor: Mapping[str, Any] | None = None,
    explicit_failures_only: bool = False,
) -> _RankingPreflight:
    if len(runs) != len(labels) or len(runs) < 2:
        raise ValueError("ranking requires at least two runs with one label per run")
    if len(set(labels)) != len(labels) or any(not label.strip() for label in labels):
        raise ValueError("ranking labels must be unique non-empty strings")
    task_ids = tuple(sorted(path.stem for path in tasks_dir.glob("*.json")))
    if not task_ids:
        raise ValueError("AgentSkillOS task directory contains no JSON tasks")

    records: dict[str, dict[str, _TaskRecord]] = {}
    ranking_status_by_workspace: dict[Path, str] = {}
    coverage_methods: dict[str, dict[str, Any]] = {}
    for run, label in zip(runs, labels, strict=True):
        method_records = _discover_task_records(run, label, task_ids, tasks_dir)
        if explicit_failures_only:
            # Missing deliverables alone do not trigger an automatic loss.
            method_records = {
                task_id: replace(
                    record,
                    ranking_status="failed"
                    if record.native_execution_status == "failed"
                    else "evaluable",
                )
                for task_id, record in method_records.items()
            }
        records[label] = method_records
        failed_tasks = sorted(
            task_id
            for task_id, record in method_records.items()
            if record.ranking_status == "failed"
        )
        coverage_methods[label] = {
            "evaluable": len(task_ids) - len(failed_tasks),
            "failed": len(failed_tasks),
            "failed_tasks": failed_tasks,
            "native_execution_statuses": {
                task_id: method_records[task_id].native_execution_status for task_id in task_ids
            },
        }
        for record in method_records.values():
            ranking_status_by_workspace[record.workspace.resolve()] = record.ranking_status

    experiment = _validate_skillfabric_manifest(
        runs[-1],
        task_ids,
        expected_tier=expected_tier,
        expected_executor=expected_executor,
    )

    return _RankingPreflight(
        task_ids=task_ids,
        records=records,
        ranking_status_by_workspace=ranking_status_by_workspace,
        task_coverage={
            "expected_task_count": len(task_ids),
            "task_ids": list(task_ids),
            "methods": coverage_methods,
        },
        experiment=experiment,
    )


def _validate_skillfabric_manifest(
    run: Path,
    task_ids: Sequence[str],
    *,
    expected_tier: str | None,
    expected_executor: Mapping[str, Any] | None,
) -> dict[str, Any]:
    manifest = read_run_manifest(run)
    label = "skillfabric"
    identity = manifest.get("run")
    if not isinstance(identity, dict) or identity.get("benchmark") != "AgentSkillOS":
        raise ValueError("SkillFabric run manifest does not describe AgentSkillOS")
    if identity.get("method") != label:
        raise ValueError("SkillFabric run manifest names a different method")
    dataset = manifest.get("dataset")
    if not isinstance(dataset, dict) or dataset.get("task_ids") != list(task_ids):
        raise ValueError("SkillFabric run manifest does not cover the official task IDs")

    config = manifest.get("config")
    execution = config.get("execution") if isinstance(config, dict) else None
    if not isinstance(execution, dict):
        raise ValueError("SkillFabric run manifest has no execution configuration")
    executor = {
        "model": execution.get("model"),
        "reasoning_effort": execution.get("reasoning_effort"),
    }
    if not all(isinstance(value, str) and value for value in executor.values()):
        raise ValueError("SkillFabric executor configuration is incomplete")
    tier = identity.get("condition")
    if not isinstance(tier, str) or not tier:
        raise ValueError("SkillFabric run manifest has no tier")
    graph = manifest.get("graph")
    if not isinstance(graph, dict) or not isinstance(graph.get("build_id"), str):
        raise ValueError("SkillFabric run manifest has no graph description")
    if expected_tier is not None and tier != expected_tier:
        raise ValueError("SkillFabric tier does not match the ranking tier")
    if expected_executor is not None and executor != dict(expected_executor):
        raise ValueError("SkillFabric executor does not match the ranking configuration")

    return {
        "tier": tier,
        "executor": executor,
        "graph": {
            "build_id": graph["build_id"],
            "skill_count": graph.get("skill_count"),
        },
    }


def _discover_task_records(
    run: Path,
    label: str,
    task_ids: Sequence[str],
    tasks_dir: Path,
) -> dict[str, _TaskRecord]:
    outcomes = inspect_run_outcomes(run, task_ids, tasks_dir, label=label)
    return {
        task_id: _TaskRecord(
            task_id=task_id,
            task_root=task_root,
            workspace=task_root / "workspace",
            native_execution_status=outcome.native_execution_status,
            ranking_status=outcome.ranking_status,
        )
        for task_id, (task_root, outcome) in outcomes.items()
    }


def _automatic_ranking_result(status_a: str, status_b: str) -> dict[str, str] | None:
    if status_a == "evaluable" and status_b == "evaluable":
        return None
    if status_a == "failed" and status_b == "failed":
        return {
            "preference": "tie",
            "reason": "automatic tie: both methods have ranking_status=failed",
        }
    if status_a == "failed":
        return {
            "preference": "B",
            "reason": "automatic loss: method A has ranking_status=failed",
        }
    if status_b == "failed":
        return {
            "preference": "A",
            "reason": "automatic loss: method B has ranking_status=failed",
        }
    raise ValueError(f"unsupported ranking status pair: {status_a!r}, {status_b!r}")


async def _ranking_status_comparison(
    official_comparison: Callable[..., Awaitable[dict[str, Any]]],
    ranking_status_by_workspace: Mapping[Path, str],
    task_id: str,
    task_prompt: str,
    workspace_a: Path,
    workspace_b: Path,
    evaluator_paths: set[str],
) -> dict[str, Any]:
    status_a = ranking_status_by_workspace[workspace_a.resolve()]
    status_b = ranking_status_by_workspace[workspace_b.resolve()]
    automatic = _automatic_ranking_result(status_a, status_b)
    if automatic is not None:
        return automatic
    return await official_comparison(
        task_id,
        task_prompt,
        workspace_a,
        workspace_b,
        evaluator_paths,
    )


def _build_forced_ranking_checkpoints(
    preflight: _RankingPreflight,
    checkpoint_type: Any,
) -> dict[str, dict[str, Any]]:
    forced: dict[str, dict[str, Any]] = {}
    labels = list(preflight.records)
    for i_idx, j_idx in combinations(range(len(labels)), 2):
        label_i = labels[i_idx]
        label_j = labels[j_idx]
        for task_id in preflight.task_ids:
            status_i = preflight.records[label_i][task_id].ranking_status
            status_j = preflight.records[label_j][task_id].ranking_status
            for direction, status_a, status_b in (
                ("fwd", status_i, status_j),
                ("rev", status_j, status_i),
            ):
                result = _automatic_ranking_result(status_a, status_b)
                if result is None:
                    continue
                key = checkpoint_type.make_rank_key(label_i, label_j, task_id, direction)
                forced[key] = {
                    "label_i": label_i,
                    "label_j": label_j,
                    "task_id": task_id,
                    "direction": direction,
                    "result_detail": {
                        "raw_preference": result["preference"],
                        "reason": result["reason"],
                    },
                }
    return forced


def summarize_pool_rankings(
    rankings: Mapping[str, dict[str, Any]],
    *,
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
) -> dict[str, Any]:
    """Validate pool rankings and compute their equal-weight mean."""

    if not rankings:
        raise ValueError("at least one pool ranking is required")
    if (
        isinstance(bootstrap_resamples, bool)
        or not isinstance(bootstrap_resamples, int)
        or bootstrap_resamples < 1
    ):
        raise ValueError("bootstrap_resamples must be a positive integer")
    if (
        isinstance(bootstrap_seed, bool)
        or not isinstance(bootstrap_seed, int)
        or bootstrap_seed < 0
    ):
        raise ValueError("bootstrap_seed must be a non-negative integer")
    if (
        isinstance(confidence_level, bool)
        or not isinstance(confidence_level, (int, float))
        or not math.isfinite(confidence_level)
        or not 0 < confidence_level < 1
    ):
        raise ValueError("confidence_level must be between zero and one")
    tiers = tuple(rankings)

    expected_task_ids = sorted(path.stem for path in (DATA_ROOT / "bench" / "tasks").glob("*.json"))
    pool_scores: dict[str, dict[str, float]] = {}
    pool_task_scores: dict[str, dict[str, dict[str, float]]] = {}
    executor: dict[str, Any] | None = None
    method_labels: tuple[str, ...] | None = None
    judge: dict[str, Any] | None = None
    alpha: float | None = None
    for tier in tiers:
        payload = rankings[tier]
        if not isinstance(payload, dict):
            raise ValueError(f"{tier} ranking must contain a JSON object")
        methods = payload.get("methods")
        labels = (
            [method.get("label") for method in methods if isinstance(method, dict)]
            if isinstance(methods, list)
            else []
        )
        labels_tuple = tuple(labels)
        if not labels_tuple or len(labels_tuple) != len(set(labels_tuple)):
            raise ValueError(f"{tier} ranking has invalid method labels")
        if method_labels is None:
            method_labels = labels_tuple
        elif labels_tuple != method_labels:
            raise ValueError(f"{tier} ranking method order does not match the other pools")
        tier_judge = payload.get("judge")
        if not isinstance(tier_judge, dict):
            raise ValueError(f"{tier} ranking has no judge configuration")
        if judge is None:
            judge = tier_judge
        elif tier_judge != judge:
            raise ValueError(f"{tier} ranking judge does not match the other pools")
        bt_params = payload.get("bt_params")
        tier_alpha = bt_params.get("alpha") if isinstance(bt_params, dict) else None
        if isinstance(tier_alpha, bool) or not isinstance(tier_alpha, (int, float)):
            raise ValueError(f"{tier} ranking alpha must be numeric")
        if alpha is None:
            alpha = float(tier_alpha)
        elif float(tier_alpha) != alpha:
            raise ValueError(f"{tier} ranking alpha does not match the other pools")
        _validate_task_coverage(
            payload.get("task_coverage"),
            tier,
            expected_task_ids,
            labels_tuple,
        )
        experiment = payload.get("experiment")
        if not isinstance(experiment, dict) or experiment.get("tier") != tier:
            raise ValueError(f"{tier} ranking has invalid experiment configuration")
        tier_executor = _executor_identity(experiment.get("executor"), tier)
        if executor is None:
            executor = tier_executor
        elif tier_executor != executor:
            raise ValueError(f"{tier} ranking executor does not match the other pools")
        per_task_bt = payload.get("per_task_bt")
        scores = per_task_bt.get("overall_scores") if isinstance(per_task_bt, dict) else None
        if not isinstance(scores, dict) or set(scores) != set(labels_tuple):
            raise ValueError(f"{tier} ranking has invalid per-task BT overall scores")
        normalized_scores: dict[str, float] = {}
        for label in labels_tuple:
            value = scores[label]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{tier} score for {label} must be numeric")
            value = float(value)
            if not math.isfinite(value):
                raise ValueError(f"{tier} score for {label} must be finite")
            normalized_scores[label] = value
        pool_scores[tier] = normalized_scores
        pool_task_scores[tier] = _normalized_task_scores(
            per_task_bt.get("per_task_scores"),
            tier=tier,
            task_ids=expected_task_ids,
            labels=labels_tuple,
        )

    if method_labels is None or executor is None or judge is None or alpha is None:
        raise ValueError("pool rankings have incomplete configuration")
    methods: list[dict[str, Any]] = []
    for label in method_labels:
        values = {tier: pool_scores[tier][label] for tier in tiers}
        methods.append(
            {
                "method": label,
                "overall": round(sum(values.values()) / len(tiers), 2),
                **values,
            }
        )
    return {
        "benchmark": "AgentSkillOS",
        "metric": "mean of per-task Bradley-Terry scores",
        "methods": methods,
        "protocol": {
            "judge": judge,
            "bt_alpha": alpha,
            "expected_task_count_per_pool": len(expected_task_ids),
            "pool_weighting": "equal",
            "executor": executor,
        },
        "uncertainty": _pool_uncertainty(
            tiers,
            pool_scores,
            pool_task_scores,
            expected_task_ids,
            method_labels,
            bootstrap_resamples=bootstrap_resamples,
            bootstrap_seed=bootstrap_seed,
            confidence_level=float(confidence_level),
        ),
    }


def _executor_identity(value: Any, tier: str) -> dict[str, str]:
    if not isinstance(value, dict):
        raise ValueError(f"{tier} ranking has no executor configuration")
    executor = {
        "model": value.get("model"),
        "reasoning_effort": value.get("reasoning_effort"),
    }
    if not all(isinstance(item, str) and item for item in executor.values()):
        raise ValueError(f"{tier} ranking executor configuration is incomplete")
    return executor


def _normalized_task_scores(
    value: Any,
    *,
    tier: str,
    task_ids: Sequence[str],
    labels: Sequence[str],
) -> dict[str, dict[str, float]]:
    if not isinstance(value, dict) or set(value) != set(task_ids):
        raise ValueError(f"{tier} ranking has invalid per-task scores")
    normalized: dict[str, dict[str, float]] = {}
    for task_id, raw_scores in value.items():
        if not isinstance(raw_scores, dict) or set(raw_scores) != set(labels):
            raise ValueError(f"{tier} ranking has invalid scores for {task_id}")
        scores: dict[str, float] = {}
        for label in labels:
            score = raw_scores[label]
            if isinstance(score, bool) or not isinstance(score, (int, float)):
                raise ValueError(f"{tier} ranking score for {task_id}/{label} must be numeric")
            numeric = float(score)
            if not math.isfinite(numeric):
                raise ValueError(f"{tier} ranking score for {task_id}/{label} must be finite")
            scores[label] = numeric
        normalized[task_id] = scores
    return normalized


def _pool_uncertainty(
    tiers: Sequence[str],
    pool_scores: Mapping[str, Mapping[str, float]],
    pool_task_scores: Mapping[str, Mapping[str, Mapping[str, float]]],
    paired_task_ids: Sequence[str],
    method_labels: Sequence[str],
    *,
    bootstrap_resamples: int,
    bootstrap_seed: int,
    confidence_level: float,
) -> dict[str, Any]:
    method = "SkillNet-Fabric" if "SkillNet-Fabric" in method_labels else "SkillFabric"
    if method not in method_labels:
        raise ValueError("pool rankings do not contain SkillFabric")
    comparators = tuple(label for label in method_labels if label != method)
    if not comparators:
        raise ValueError("pool rankings require a non-SkillFabric comparator")
    pools: dict[str, Any] = {}
    for tier in tiers:
        scores = pool_scores[tier]
        comparator = max(comparators, key=lambda label: scores[label])
        task_scores = pool_task_scores[tier]
        recorded_order = tuple(task_scores)
        method_values = [task_scores[task_id][method] for task_id in recorded_order]
        paired_values = [
            task_scores[task_id][method] - task_scores[task_id][comparator]
            for task_id in paired_task_ids
        ]
        pools[tier] = {
            "method": method,
            "score": scores[method],
            "ci95": _rounded_interval(
                _bootstrap_mean_interval(
                    method_values,
                    bootstrap_resamples,
                    bootstrap_seed,
                    confidence_level,
                )
            ),
            "comparator": comparator,
            "difference": round(scores[method] - scores[comparator], 2),
            "difference_ci95": _rounded_interval(
                _bootstrap_mean_interval(
                    paired_values,
                    bootstrap_resamples,
                    bootstrap_seed,
                    confidence_level,
                )
            ),
        }
    return {
        "confidence_level": confidence_level,
        "resamples": bootstrap_resamples,
        "seed": bootstrap_seed,
        "unit": "task",
        "pools": pools,
    }


def _bootstrap_mean_interval(
    values: Sequence[float],
    resamples: int,
    seed: int,
    confidence_level: float,
) -> tuple[float, float]:
    if not values:
        raise ValueError("bootstrap values must not be empty")
    if len(values) == 1:
        return float(values[0]), float(values[0])
    rng = random.Random(seed)
    count = len(values)
    distribution = sorted(
        math.fsum(values[rng.randrange(count)] for _ in range(count)) / count
        for _ in range(resamples)
    )
    alpha = (1.0 - confidence_level) / 2.0
    return _percentile(distribution, alpha), _percentile(distribution, 1.0 - alpha)


def _percentile(sorted_values: Sequence[float], quantile: float) -> float:
    position = (len(sorted_values) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(sorted_values[lower])
    fraction = position - lower
    return float(sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * fraction)


def _rounded_interval(interval: tuple[float, float]) -> list[float]:
    return [round(interval[0], 2), round(interval[1], 2)]


def _validate_task_coverage(
    coverage: Any,
    tier: str,
    expected_task_ids: Sequence[str],
    labels: Sequence[str],
) -> None:
    if not isinstance(coverage, dict):
        raise ValueError(f"{tier} ranking has no task coverage")
    task_ids = coverage.get("task_ids")
    methods = coverage.get("methods")
    if (
        coverage.get("expected_task_count") != len(expected_task_ids)
        or task_ids != list(expected_task_ids)
        or not isinstance(methods, dict)
        or set(methods) != set(labels)
    ):
        raise ValueError(f"{tier} ranking has invalid task coverage")
    for label in labels:
        method = methods[label]
        if not isinstance(method, dict):
            raise ValueError(f"{tier} ranking has invalid 30-task coverage for {label}")
        evaluable = method.get("evaluable")
        failed = method.get("failed")
        failed_tasks = method.get("failed_tasks")
        native_statuses = method.get("native_execution_statuses")
        if (
            isinstance(evaluable, bool)
            or not isinstance(evaluable, int)
            or isinstance(failed, bool)
            or not isinstance(failed, int)
            or evaluable + failed != len(expected_task_ids)
            or not isinstance(failed_tasks, list)
            or len(failed_tasks) != failed
            or len(failed_tasks) != len(set(failed_tasks))
            or failed_tasks != sorted(failed_tasks)
            or any(task_id not in expected_task_ids for task_id in failed_tasks)
            or not isinstance(native_statuses, dict)
            or set(native_statuses) != set(expected_task_ids)
            or any(status not in NATIVE_EXECUTION_STATUSES for status in native_statuses.values())
        ):
            raise ValueError(f"{tier} ranking has invalid 30-task coverage for {label}")


def summarize_pool_ranking_files(
    ranking_paths: Mapping[str, str | Path],
    output_path: str | Path,
    *,
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
) -> dict[str, Any]:
    payloads: dict[str, dict[str, Any]] = {}
    for tier, raw_path in ranking_paths.items():
        path = Path(raw_path).expanduser().resolve()
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot read {tier} ranking JSON: {path}") from exc
        if not isinstance(payload, dict):
            raise ValueError(f"{tier} ranking must contain a JSON object")
        payloads[tier] = payload

    result = summarize_pool_rankings(
        payloads,
        bootstrap_resamples=bootstrap_resamples,
        bootstrap_seed=bootstrap_seed,
        confidence_level=confidence_level,
    )
    output = Path(output_path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp")
    temporary.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output)
    result["output_path"] = str(output)
    return result


def run_bradley_terry(
    run_specs: Sequence[str],
    *,
    env_file: str | Path,
    tier: str | None = None,
    executor_model: str | None = None,
    executor_reasoning_effort: str | None = None,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    reasoning_effort: str = DEFAULT_JUDGE_REASONING_EFFORT,
    concurrency: int = 3,
    alpha: float = 0.1,
    task_id: str | None = None,
    category: str | None = None,
    output_path: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
    use_cache: bool = True,
    tasks_dir: str | Path | None = None,
    judge_query: Callable[..., Awaitable[str]] | None = None,
    runtime_env: str | Path | None = None,
    checkpoint_store_factory: Callable[..., Any] | None = None,
    explicit_failures_only: bool = False,
) -> dict[str, Any]:
    """Run artifact-aware comparisons and the official Bradley-Terry fitting pipeline."""

    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    if checkpoint_store_factory is not None and not use_cache:
        raise ValueError("a scoped checkpoint store requires use_cache")
    if not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or not math.isfinite(alpha):
        raise ValueError("Bradley-Terry alpha must be finite")
    if alpha <= 0:
        raise ValueError("Bradley-Terry alpha must be positive")
    if not judge_model.strip() or not reasoning_effort.strip():
        raise ValueError("judge model and reasoning effort must be non-empty")
    if (executor_model is None) != (executor_reasoning_effort is None):
        raise ValueError("executor model and reasoning effort must be provided together")
    expected_executor = (
        None
        if executor_model is None
        else {
            "model": executor_model,
            "reasoning_effort": executor_reasoning_effort,
        }
    )
    task_root = (
        (DATA_ROOT / "bench" / "tasks").resolve()
        if tasks_dir is None
        else Path(tasks_dir).expanduser().resolve()
    )
    runs: list[Path] = []
    labels: list[str] = []
    for spec in run_specs:
        path, label = _parse_run_spec(spec)
        if not path.is_dir():
            raise FileNotFoundError(f"ranking run does not exist: {path}")
        runs.append(path)
        labels.append(label)
    if len(set(labels)) != len(labels):
        raise ValueError(f"ranking labels must be unique: {labels}")
    preflight = _preflight_ranking_runs(
        runs,
        labels,
        task_root,
        expected_tier=tier,
        expected_executor=expected_executor,
        explicit_failures_only=explicit_failures_only,
    )

    output = Path(output_path).resolve() if output_path else _default_ranking_output(labels)
    checkpoints = (
        Path(checkpoint_dir).resolve()
        if checkpoint_dir
        else output.parent / f"{output.stem}.checkpoints"
    )
    identity = {
        "artifact_path_policy": ARTIFACT_PATH_POLICY,
        "judge": {"model": judge_model, "reasoning_effort": reasoning_effort},
        "labels": labels,
        "task_definitions_sha256": tree_sha256_hex(task_root),
        "coverage": preflight.task_coverage,
        "experiment": preflight.experiment,
        "workspaces": {
            label: {
                task: tree_sha256_hex(record.workspace) if record.workspace.is_dir() else None
                for task, record in records.items()
            }
            for label, records in preflight.records.items()
        },
    }
    checkpoint_store = None
    if use_cache:
        ensure_ranking_checkpoint(checkpoints, identity)
        base_checkpoint_store = CheckpointStore(checkpoints)
        checkpoint_store = (checkpoint_store_factory or _RankingStatusCheckpointStore)(
            base_checkpoint_store,
            _build_forced_ranking_checkpoints(preflight, CheckpointStore),
        )
    environment_options: dict[str, Any] = {
        "model": judge_model,
        "reasoning_effort": reasoning_effort,
    }
    if runtime_env is not None:
        environment_options["runtime_env_path"] = runtime_env
    env = build_claude_code_sdk_env(env_file, **environment_options)

    async def forced_query(*args: Any, **kwargs: Any) -> str:
        return await _query_with_model(judge_query or query_judge, judge_model, *args, **kwargs)

    async def official_comparison(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return await compare_artifacts(*args, query=forced_query, **kwargs)

    async def ranking_status_comparison(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return await _ranking_status_comparison(
            official_comparison,
            preflight.ranking_status_by_workspace,
            *args,
            **kwargs,
        )

    with _patched_environment(env):
        result = asyncio.run(
            run_ranking(
                runs=runs,
                labels=labels,
                tasks_dir=task_root,
                comparison_runner=ranking_status_comparison,
                task_id=task_id,
                category=category,
                concurrency=concurrency,
                alpha=alpha,
                checkpoint_store=checkpoint_store,
            )
        )

    result = _publishable_ranking_result(
        result,
        judge_model=judge_model,
        reasoning_effort=reasoning_effort,
    )
    result["artifact_path_policy"] = ARTIFACT_PATH_POLICY
    result["ranking_identity_sha256"] = canonical_json_sha256(identity)
    result["task_coverage"] = preflight.task_coverage
    if explicit_failures_only:
        for record in result["task_coverage"]["methods"].values():
            record["completed"] = record.pop("evaluable")
    result["experiment"] = preflight.experiment
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp")
    temporary.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output)
    result["output_path"] = str(output)
    return result


def _publishable_ranking_result(
    result: dict[str, Any],
    *,
    judge_model: str,
    reasoning_effort: str,
) -> dict[str, Any]:
    publishable = dict(result)
    publishable["methods"] = [
        {key: value for key, value in method.items() if key != "path"}
        for method in result.get("methods", [])
    ]
    publishable["ranking"] = [
        {key: value for key, value in entry.items() if key != "path"}
        for entry in result.get("ranking", [])
    ]
    publishable["judge"] = {
        "model": judge_model,
        "reasoning_effort": reasoning_effort,
    }
    return publishable


def _parse_run_spec(spec: str) -> tuple[Path, str]:
    path_text, separator, label = spec.rpartition(":")
    if not separator:
        path_text = spec
        label = Path(spec).name
    if not path_text or not label:
        raise ValueError(f"invalid run spec: {spec!r}")
    return Path(path_text).expanduser().resolve(), label


def _default_ranking_output(labels: Sequence[str]) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = "_vs_".join(_slug(label) for label in labels)
    return AGENTSKILLOS_ROOT / "runs" / "ranking" / f"{timestamp}_{name}.json"


def _slug(value: str) -> str:
    return "".join(
        character if character.isalnum() or character in "-_" else "_" for character in value
    )


@contextmanager
def _patched_environment(values: dict[str, str]) -> Iterator[None]:
    previous = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

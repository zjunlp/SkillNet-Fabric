"""AgentSkillOS task execution for Core Wiki ablations."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from skillfabric.storage import atomic_write_text
from skillfabric.wiki.explorer.prompting import default_tool_budget

from skillfabric_experiments.agentskillos.ablation.bundles import (
    load_bundle_manifest,
    load_bundle_snapshots,
)
from skillfabric_experiments.agentskillos.ablation.fabric import AblationFabric
from skillfabric_experiments.agentskillos.ablation.failure_policy import failure_disposition
from skillfabric_experiments.agentskillos.ablation.protocol import (
    ABLATION_PROTOCOL_VERSION,
    AblationVariant,
    candidate_ids,
    channel_policy,
    project_bundle,
    require_analysis_run_id,
)
from skillfabric_experiments.agentskillos.config import RunConfig
from skillfabric_experiments.agentskillos.runner import (
    TaskResult,
    _write_summary,
    run_task,
)
from skillfabric_experiments.agentskillos.sdk import execute_prompt
from skillfabric_experiments.agentskillos.tasks import AgentSkillOSTask
from skillfabric_experiments.core.artifacts import canonical_json_sha256, file_sha256

_MANIFEST_FIELDS = {
    "schema_version",
    "benchmark",
    "method",
    "tier",
    "executor",
    "task_ids",
    "graph",
    "method_config",
    "analysis",
}
_USAGE_FIELDS = {
    "total_calls",
    "duration_ms",
    "input_tokens",
    "output_tokens",
    "cache_read_input_tokens",
    "cache_write_input_tokens",
    "billable_input_tokens",
    "total_cost_usd",
    "num_turns",
}


class _AnalysisTaskConfig:
    def __init__(self, base: RunConfig, *, run_root: Path, run_id: str) -> None:
        self._base = base
        self.run_root = run_root
        self.run_id = run_id

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


def run_ablation_experiment(
    config: RunConfig,
    tasks: Iterable[AgentSkillOSTask],
    *,
    variant: AblationVariant | str,
    bundle_root: str | Path,
    analysis_root: str | Path,
    run_id: str,
    executor: Callable[..., Any] = execute_prompt,
    task_runner: Callable[..., TaskResult] = run_task,
    rerun_failed: bool = False,
) -> list[TaskResult]:
    """Run one Wiki variant on the selected tasks using saved candidate bundles."""

    run_id = require_analysis_run_id(run_id)
    resolved = AblationVariant(variant)
    selected = sorted(tasks, key=lambda task: task.task_id)
    if not selected:
        raise ValueError("no AgentSkillOS tasks selected")
    if len({task.task_id for task in selected}) != len(selected):
        raise ValueError("analysis tasks must have unique task IDs")
    validation = config.validate()
    bundle_manifest = load_bundle_manifest(bundle_root)
    snapshots = load_bundle_snapshots(bundle_root)
    selected_ids = [task.task_id for task in selected]
    missing = sorted(set(selected_ids) - set(snapshots))
    if missing:
        raise ValueError(f"analysis tasks have no bundle snapshot: {', '.join(missing)}")
    _validate_bundle_configuration(
        config,
        validation,
        bundle_manifest,
    )

    run_root = Path(analysis_root).expanduser().resolve() / "runs" / run_id / resolved.value
    run_root.mkdir(parents=True, exist_ok=True)
    task_config = _AnalysisTaskConfig(
        config,
        run_root=run_root,
        run_id="analysis-"
        + canonical_json_sha256(
            {
                "protocol_version": ABLATION_PROTOCOL_VERSION,
                "run_id": run_id,
                "variant": resolved.value,
            }
        ).removeprefix("sha256:")[:16],
    )
    manifest = _analysis_manifest(
        config,
        validation=validation,
        tasks=selected,
        variant=resolved,
        bundle_root=Path(bundle_root),
        bundle_manifest=bundle_manifest,
        snapshots=snapshots,
        run_id=run_id,
    )
    _write_or_validate_manifest(run_root, manifest)
    terminal: dict[str, TaskResult] = {}
    for task in selected:
        reusable_completion = validate_analysis_task_resume(
            run_root / task.task_id,
            task_id=task.task_id,
            variant=resolved,
            bundle_sha256=snapshots[task.task_id].bundle_sha256,
        )
        existing = load_analysis_terminal_result(
            run_root / task.task_id,
            expected_task_id=task.task_id,
        )
        if existing is None:
            continue
        if (
            reusable_completion
            or not rerun_failed
            or failure_disposition(existing.error) != "infrastructure"
        ):
            terminal[task.task_id] = existing
            continue
        archive = Path(analysis_root) / "failures" / run_id / resolved.value / task.task_id
        archive.mkdir(parents=True, exist_ok=True)
        (run_root / task.task_id).rename(
            archive / f"attempt-{len(list(archive.iterdir())) + 1:02d}"
        )

    def execute(current: AgentSkillOSTask) -> TaskResult:
        if current.task_id in terminal:
            return terminal[current.task_id]
        fabric = AblationFabric(
            workspace=config.graph_workspace,
            env_file=config.env_file,
            bundle_snapshot=snapshots[current.task_id],
            variant=resolved,
        )
        return task_runner(task_config, current, fabric=fabric, executor=executor)

    results: list[TaskResult] = []
    if config.parallel == 1:
        for task in selected:
            result = execute(task)
            results.append(result)
            _write_summary(task_config, results)
            if result.status == "failed" and failure_disposition(result.error) == "protocol_stop":
                raise RuntimeError(
                    f"analysis protocol-stop failure in {result.task_id}: {result.error}"
                )
            if result.status == "failed" and not config.continue_on_error:
                break
    else:
        with ThreadPoolExecutor(max_workers=config.parallel) as pool:
            futures = {pool.submit(execute, task): task for task in selected}
            stop = False
            for future in as_completed(futures):
                if future.cancelled():
                    continue
                result = future.result()
                results.append(result)
                _write_summary(task_config, results)
                if (
                    result.status == "failed"
                    and failure_disposition(result.error) == "protocol_stop"
                ):
                    for pending in futures:
                        pending.cancel()
                    raise RuntimeError(
                        f"analysis protocol-stop failure in {result.task_id}: {result.error}"
                    )
                if result.status == "failed" and not config.continue_on_error and not stop:
                    stop = True
                    for pending in futures:
                        pending.cancel()
    results.sort(key=lambda result: result.task_id)
    _write_summary(task_config, results)
    return results


def load_analysis_terminal_result(
    task_root: str | Path,
    *,
    expected_task_id: str,
) -> TaskResult | None:
    """Load a completed or failed task result, or return None if the file is absent."""

    path = Path(task_root) / "result.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read analysis task result: {expected_task_id}") from exc
    expected_fields = {
        "task_id",
        "status",
        "duration_seconds",
        "selected_skills",
        "error",
        "executor_retry_count",
        "usage",
    }
    if (
        not isinstance(payload, dict)
        or set(payload) != expected_fields
        or payload.get("task_id") != expected_task_id
        or payload.get("status") not in {"completed", "failed"}
    ):
        raise ValueError(
            f"analysis task result is not a canonical terminal outcome: {expected_task_id}"
        )
    status = payload["status"]
    duration = payload.get("duration_seconds")
    retry_count = payload.get("executor_retry_count")
    selected = payload.get("selected_skills")
    error = payload.get("error")
    if (
        isinstance(duration, bool)
        or not isinstance(duration, (int, float))
        or duration < 0
        or isinstance(retry_count, bool)
        or not isinstance(retry_count, int)
        or retry_count < 0
        or not isinstance(selected, list)
        or not all(isinstance(value, str) and value for value in selected)
        or len(selected) != len(set(selected))
        or (status == "completed" and error is not None)
        or (status == "failed" and (not isinstance(error, str) or not error.strip()))
    ):
        raise ValueError(f"analysis task result values are not canonical: {expected_task_id}")
    usage = payload.get("usage")
    if not isinstance(usage, dict) or set(usage) != {"route", "planner", "executor"}:
        raise ValueError(f"analysis task result usage is not canonical: {expected_task_id}")
    return TaskResult(
        task_id=expected_task_id,
        status=status,
        duration_seconds=float(duration),
        selected_skills=tuple(selected),
        error=error,
        executor_retry_count=retry_count,
        route_usage=_numeric_usage(usage["route"]),
        planner_usage=_numeric_usage(usage["planner"]),
        executor_usage=_numeric_usage(usage["executor"]),
    )


def _numeric_usage(value: Any) -> dict[str, float] | None:
    if not isinstance(value, dict):
        raise ValueError("analysis task stage usage must be a JSON object")
    unknown = set(value) - _USAGE_FIELDS
    if unknown:
        raise ValueError(f"analysis task stage usage has unknown fields: {sorted(unknown)}")
    if any(
        isinstance(item, bool) or not isinstance(item, (int, float)) or item < 0
        for item in value.values()
    ):
        raise ValueError("analysis task stage usage values must be non-negative numbers")
    result = {key: float(item) for key, item in value.items()}
    return result or None


def validate_analysis_task_resume(
    task_root: str | Path,
    *,
    task_id: str,
    variant: AblationVariant | str,
    bundle_sha256: str,
) -> bool:
    """Return whether a completed task can be reused.

    Raise ValueError if the task, protocol, variant, or bundle differs.
    """

    root = Path(task_root)
    result_path = root / "result.json"
    if not result_path.is_file():
        return False
    try:
        result = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read analysis task result: {task_id}") from exc
    if not isinstance(result, dict) or result.get("task_id") != task_id:
        raise ValueError(f"analysis task result identity does not match: {task_id}")
    if result.get("status") != "completed":
        return False
    audit_path = root / "route_artifacts" / "analysis.json"
    try:
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"completed analysis task has no valid route audit: {task_id}") from exc
    if not isinstance(audit, dict):
        raise ValueError(f"analysis task route audit must be an object: {task_id}")
    if audit.get("protocol_version") != ABLATION_PROTOCOL_VERSION:
        raise ValueError(f"analysis task protocol does not match: {task_id}")
    if audit.get("variant") != AblationVariant(variant).value:
        raise ValueError(f"analysis task variant does not match: {task_id}")
    if audit.get("bundle_sha256") != bundle_sha256:
        raise ValueError(f"analysis task bundle does not match: {task_id}")
    return True


def read_analysis_manifest(run_root: str | Path) -> dict[str, Any]:
    path = Path(run_root) / "run_manifest.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read analysis run manifest: {path}") from exc
    if not isinstance(payload, dict) or set(payload) != _MANIFEST_FIELDS:
        raise ValueError("analysis run manifest must use the canonical fields")
    analysis = payload.get("analysis")
    if (
        not isinstance(analysis, dict)
        or analysis.get("protocol_version") != ABLATION_PROTOCOL_VERSION
    ):
        raise ValueError("analysis run manifest protocol does not match")
    return payload


def _analysis_manifest(
    config: RunConfig,
    *,
    validation: dict[str, Any],
    tasks: list[AgentSkillOSTask],
    variant: AblationVariant,
    bundle_root: Path,
    bundle_manifest: dict[str, Any],
    snapshots: dict[str, Any],
    run_id: str,
) -> dict[str, Any]:
    policy = channel_policy(variant)
    tool_budget = default_tool_budget(config.max_selected_skills)
    return {
        "schema_version": 1,
        "benchmark": "AgentSkillOS",
        "method": "SkillFabric Core Wiki Ablation",
        "tier": config.tier,
        "executor": {
            "model": config.model,
            "reasoning_effort": config.reasoning_effort,
            "timeout_seconds": config.timeout_seconds,
            "max_attempts": config.executor_retries + 1,
            "retry_delay_seconds": config.executor_retry_delay_seconds,
        },
        "task_ids": [task.task_id for task in tasks],
        "graph": validation["graph"],
        "method_config": config.method_config(),
        "analysis": {
            "protocol_version": ABLATION_PROTOCOL_VERSION,
            "run_id": run_id,
            "variant": variant.value,
            "bundle_manifest_sha256": file_sha256(bundle_root / "bundle_manifest.json"),
            "bundle_digests": {
                task.task_id: snapshots[task.task_id].bundle_sha256 for task in tasks
            },
            "candidate_digests": {
                task.task_id: canonical_json_sha256(
                    list(candidate_ids(project_bundle(snapshots[task.task_id].bundle, variant)))
                )
                for task in tasks
            },
            "channels": policy.to_dict(),
            "routing": dict(bundle_manifest["routing"]),
            "selection_budget": config.max_selected_skills,
            "explorer_max_turns": config.explorer_max_turns,
            "tool_budget": tool_budget,
            "prompt_policy_fingerprint": canonical_json_sha256(
                {
                    "protocol_version": ABLATION_PROTOCOL_VERSION,
                    "variant": variant.value,
                    "channels": policy.to_dict(),
                }
            ),
        },
    }


def _write_or_validate_manifest(run_root: Path, payload: dict[str, Any]) -> None:
    path = run_root / "run_manifest.json"
    if path.is_file():
        if read_analysis_manifest(run_root) != payload:
            raise ValueError("analysis run ID already exists with different configuration")
        return
    atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def _validate_bundle_configuration(
    config: RunConfig,
    validation: dict[str, Any],
    bundle_manifest: dict[str, Any],
) -> None:
    graph = validation.get("graph")
    if not isinstance(graph, dict):
        raise ValueError("graph validation did not return graph metadata")
    expected_routing = {
        "seed_limit": config.seed_limit,
        "expanded_limit": config.expanded_limit,
        "max_depth": config.max_depth,
    }
    if bundle_manifest["tier"] != config.tier:
        raise ValueError("bundle tier differs from the current configuration")
    if graph.get("build_id") != bundle_manifest["graph_build_id"]:
        raise ValueError("bundle graph build differs from the current graph")
    if bundle_manifest["routing"] != expected_routing:
        raise ValueError("bundle routing differs from the current configuration")


__all__ = [
    "load_analysis_terminal_result",
    "read_analysis_manifest",
    "run_ablation_experiment",
    "validate_analysis_task_resume",
]

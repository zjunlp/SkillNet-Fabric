"""SkillFabric route, plan, and execution pipeline for AgentSkillOS."""

from __future__ import annotations

import json
import logging
import math
import shutil
import time
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from skillfabric.planner.package import plan_execution_package
from skillfabric.runtime.llm import llm_usage_context
from skillfabric.runtime.usage import load_usage_records, summarize_usage

from skillfabric_experiments.agentskillos.config import RunConfig
from skillfabric_experiments.agentskillos.runtime import ExecutionRuntime
from skillfabric_experiments.agentskillos.sdk import (
    SdkExecutionResult,
    execute_prompt,
    redact_credentials,
)
from skillfabric_experiments.agentskillos.tasks import (
    AgentSkillOSTask,
    prepare_task_workspace,
    render_runtime_execution_prompt,
)
from skillfabric_experiments.core.artifacts import atomic_write_json as _write_json
from skillfabric_experiments.core.fabric import AgentSkillOSFabric
from skillfabric_experiments.core.runs import (
    create_run_manifest,
    read_run_manifest,
    update_run_status,
)

Executor = Callable[..., SdkExecutionResult]
LOGGER = logging.getLogger(__name__)

_USAGE_ALIASES = {
    "total_calls": ("total_calls",),
    "duration_ms": ("duration_ms",),
    "input_tokens": ("input_tokens", "prompt_tokens"),
    "output_tokens": ("output_tokens", "completion_tokens"),
    "cache_read_input_tokens": ("cache_read_input_tokens", "cached_prompt_tokens"),
    "cache_write_input_tokens": (
        "cache_creation_input_tokens",
        "cache_write_input_tokens",
        "cache_write_prompt_tokens",
    ),
    "billable_input_tokens": ("billable_input_tokens", "billable_prompt_tokens"),
    "total_cost_usd": ("total_cost_usd", "cost_usd"),
    "num_turns": ("num_turns",),
}
_RESULT_FIELDS = {
    "task_id",
    "status",
    "duration_seconds",
    "selected_skills",
    "error",
    "executor_retry_count",
    "usage",
}


@dataclass(frozen=True, slots=True)
class TaskResult:
    task_id: str
    status: str
    duration_seconds: float
    selected_skills: tuple[str, ...] = ()
    error: str | None = None
    executor_retry_count: int = 0
    route_usage: dict[str, float] | None = None
    planner_usage: dict[str, float] | None = None
    executor_usage: dict[str, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "status": self.status,
            "duration_seconds": round(self.duration_seconds, 3),
            "selected_skills": list(self.selected_skills),
            "error": self.error,
            "executor_retry_count": self.executor_retry_count,
            "usage": {
                "route": self.route_usage or {},
                "planner": self.planner_usage or {},
                "executor": self.executor_usage or {},
            },
        }


def run_experiment(
    config: RunConfig,
    tasks: Iterable[AgentSkillOSTask],
    *,
    fabric_factory: Callable[..., Any] = AgentSkillOSFabric,
    executor: Executor = execute_prompt,
) -> list[TaskResult]:
    """Execute selected tasks and write an official-ranking-compatible run directory."""

    validation = config.validate()
    selected_tasks = list(tasks)
    if not selected_tasks:
        raise ValueError("no AgentSkillOS tasks selected")
    config.run_root.mkdir(parents=True, exist_ok=True)
    _write_run_manifest(config, validation, selected_tasks)
    manifest = read_run_manifest(config.run_root)
    manifest_state = manifest["status"]["state"]
    terminal_results = [
        _load_terminal_result(
            config.run_root / task.task_id / "result.json",
            expected_task_id=task.task_id,
        )
        for task in selected_tasks
    ]
    if all(result is not None for result in terminal_results):
        results = sorted(
            (result for result in terminal_results if result is not None),
            key=lambda item: item.task_id,
        )
        final_state = (
            "failed" if any(result.status == "failed" for result in results) else "complete"
        )
        if manifest_state == final_state:
            LOGGER.info(
                "run_reused run_id=%s completed=%d failed=%d",
                config.run_id,
                sum(result.status == "completed" for result in results),
                sum(result.status == "failed" for result in results),
            )
            return results
        if manifest_state == "complete":
            raise ValueError("complete run manifest conflicts with terminal task results")
        update_run_status(config.run_root, state="running", completed_tasks=len(results))
        _record_progress(config, results)
        update_run_status(
            config.run_root,
            state=final_state,
            completed_tasks=len(results),
            artifacts={"summary": "summary.json"},
        )
        return results
    if manifest_state == "complete":
        raise ValueError("complete run is missing one or more terminal task results")
    update_run_status(config.run_root, state="running", completed_tasks=0)

    started = time.monotonic()
    LOGGER.info(
        "run_started run_id=%s tier=%s model=%s tasks=%d parallel=%d",
        config.run_id,
        config.tier,
        config.model,
        len(selected_tasks),
        config.parallel,
    )
    try:
        if config.parallel == 1:
            results = _run_sequential(config, selected_tasks, fabric_factory, executor)
        else:
            results = _run_parallel(config, selected_tasks, fabric_factory, executor)
        results.sort(key=lambda item: item.task_id)
        _record_progress(config, results)
    except Exception:
        update_run_status(config.run_root, state="failed", completed_tasks=0)
        raise
    failed = sum(result.status == "failed" for result in results)
    state = "complete" if not failed and len(results) == len(selected_tasks) else "failed"
    update_run_status(
        config.run_root,
        state=state,
        completed_tasks=len(results),
        artifacts={"summary": "summary.json"},
    )
    LOGGER.info(
        "run_completed run_id=%s completed=%d failed=%d duration_seconds=%.3f",
        config.run_id,
        sum(result.status == "completed" for result in results),
        failed,
        time.monotonic() - started,
    )
    return results


def _run_sequential(
    config: RunConfig,
    tasks: list[AgentSkillOSTask],
    fabric_factory: Callable[..., Any],
    executor: Executor,
) -> list[TaskResult]:
    results: list[TaskResult] = []
    for task in tasks:
        result = run_task(
            config,
            task,
            fabric=fabric_factory(workspace=config.graph_workspace, env_file=config.env_file),
            executor=executor,
        )
        results.append(result)
        _record_progress(config, results)
        if result.status == "failed" and not config.continue_on_error:
            break
    return results


def _run_parallel(
    config: RunConfig,
    tasks: list[AgentSkillOSTask],
    fabric_factory: Callable[..., Any],
    executor: Executor,
) -> list[TaskResult]:
    results: list[TaskResult] = []
    with ThreadPoolExecutor(max_workers=config.parallel) as pool:
        futures = {
            pool.submit(
                run_task,
                config,
                task,
                fabric=fabric_factory(workspace=config.graph_workspace, env_file=config.env_file),
                executor=executor,
            )
            for task in tasks
        }
        stop_requested = False
        for future in as_completed(futures):
            if future.cancelled():
                continue
            result = future.result()
            results.append(result)
            _record_progress(config, results)
            if result.status == "failed" and not config.continue_on_error and not stop_requested:
                stop_requested = True
                for pending in futures:
                    pending.cancel()
    return results


def run_task(
    config: RunConfig,
    task: AgentSkillOSTask,
    *,
    fabric: Any,
    executor: Executor = execute_prompt,
) -> TaskResult:
    task_root = config.run_root / task.task_id
    result_path = task_root / "result.json"
    terminal = _load_terminal_result(result_path, expected_task_id=task.task_id)
    if terminal is not None:
        LOGGER.info("task_skipped task=%s status=%s", task.task_id, terminal.status)
        return terminal
    if task_root.exists():
        shutil.rmtree(task_root)
    task_root.mkdir(parents=True)
    published_workspace = task_root / "workspace"
    started = time.monotonic()
    selected_skill_ids: list[str] = []
    route_usage: dict[str, float] = {}
    planner_usage: dict[str, float] = {}
    executor_usage: dict[str, float] = {}
    executor_retry_count = 0
    LOGGER.info("task_started task=%s", task.task_id)

    try:
        route, stage_usage, trace_id = _run_route_stage(
            config,
            task,
            task_root=task_root,
            fabric=fabric,
        )
        _accumulate_usage(route_usage, stage_usage)
        selected_skill_ids = list(route.selected_skill_ids)

        stage_usage = _run_planner_stage(
            config,
            task,
            task_root=task_root,
            fabric=fabric,
            route=route,
            trace_id=trace_id,
        )
        _accumulate_usage(planner_usage, stage_usage)

        stage_usage, retries = _run_executor_stage(
            config,
            task,
            task_root=task_root,
            published_workspace=published_workspace,
            selected_skill_ids=selected_skill_ids,
            executor=executor,
        )
        _accumulate_usage(executor_usage, stage_usage)
        executor_retry_count = retries
        result = TaskResult(
            task_id=task.task_id,
            status="completed",
            duration_seconds=time.monotonic() - started,
            selected_skills=tuple(selected_skill_ids),
            executor_retry_count=executor_retry_count,
            route_usage=route_usage or None,
            planner_usage=planner_usage or None,
            executor_usage=executor_usage or None,
        )
        LOGGER.info(
            "task_completed task=%s retries=%d duration_seconds=%.3f",
            task.task_id,
            executor_retry_count,
            result.duration_seconds,
        )
    except Exception as exc:  # noqa: BLE001 - failed tasks are persisted and do not corrupt the run.
        stage = "task"
        cause: BaseException = exc
        if isinstance(exc, _StageFailure):
            stage = exc.stage
            cause = exc.cause
            executor_retry_count += exc.executor_retry_count
            _discard_failed_stage_artifacts(task_root, stage)
        _clear_paths(published_workspace)
        published_workspace.mkdir(parents=True)
        error = _safe_error(cause, config)
        result = TaskResult(
            task_id=task.task_id,
            status="failed",
            duration_seconds=time.monotonic() - started,
            selected_skills=tuple(selected_skill_ids),
            error=error,
            executor_retry_count=executor_retry_count,
            route_usage=route_usage or None,
            planner_usage=planner_usage or None,
            executor_usage=executor_usage or None,
        )
        LOGGER.error(
            "task_failed task=%s stage=%s retries=%d duration_seconds=%.3f error=%s",
            task.task_id,
            stage,
            executor_retry_count,
            result.duration_seconds,
            error,
        )
    _write_json(result_path, result.to_dict())
    return result


class _StageFailure(RuntimeError):
    def __init__(
        self,
        stage: str,
        cause: BaseException,
        *,
        executor_retry_count: int = 0,
    ) -> None:
        super().__init__(f"{stage} failed: {cause}")
        self.stage = stage
        self.cause = cause
        self.executor_retry_count = executor_retry_count


def _run_route_stage(
    config: RunConfig,
    task: AgentSkillOSTask,
    *,
    task_root: Path,
    fabric: Any,
) -> tuple[Any, dict[str, float], str]:
    trace_id = f"agentskillos-{config.run_id}-{task.task_id}-{time.time_ns()}"
    trace_root = config.graph_workspace / "runs" / trace_id
    started = time.monotonic()
    LOGGER.info("stage_started task=%s stage=route", task.task_id)
    try:
        route = fabric.route(
            task.prompt,
            trace_id=trace_id,
            explorer_model=config.model,
            explorer_reasoning_effort=config.reasoning_effort,
            max_selected_skills=config.max_selected_skills,
            seed_limit=config.seed_limit,
            expanded_limit=config.expanded_limit,
            max_depth=config.max_depth,
            explorer_max_turns=config.explorer_max_turns,
            explorer_load_timeout_ms=config.explorer_load_timeout_ms,
            explorer_timeout_seconds=config.explorer_timeout_seconds,
            explorer_max_attempts=config.explorer_max_attempts,
            explorer_retry_delay_seconds=config.explorer_retry_delay_seconds,
        )
        _write_json(task_root / "route.json", route.to_dict())
        _clear_paths(task_root / "route_artifacts")
        _copy_route_artifacts(trace_root, task_root / "route_artifacts")
        usage = _normalize_usage(_read_explorer_usage(trace_root) or {})
    except Exception as exc:
        _copy_route_artifacts(trace_root, task_root / "route_artifacts")
        LOGGER.warning(
            "stage_failed task=%s stage=route duration_seconds=%.3f error=%s",
            task.task_id,
            time.monotonic() - started,
            _safe_error(exc, config),
        )
        raise _StageFailure("route", exc) from exc
    finally:
        _remove_generated_path(trace_root, config.graph_workspace / "runs")
    LOGGER.info(
        "stage_completed task=%s stage=route duration_seconds=%.3f",
        task.task_id,
        time.monotonic() - started,
    )
    return route, usage, trace_id


def _run_planner_stage(
    config: RunConfig,
    task: AgentSkillOSTask,
    *,
    task_root: Path,
    fabric: Any,
    route: Any,
    trace_id: str,
) -> dict[str, float]:
    package_target = task_root / "execution_package"
    generated_root = config.graph_workspace / "runs" / f"{trace_id}-package"
    usage_log_path = task_root / "logs" / "planner_usage.jsonl"
    stage_call_id = f"{trace_id}-planner-{time.time_ns()}"
    started = time.monotonic()
    LOGGER.info("stage_started task=%s stage=planner", task.task_id)
    try:
        with llm_usage_context(
            metadata={
                "experiment_run_id": config.run_id,
                "experiment_tier": config.tier,
                "task_id": task.task_id,
                "stage_call_id": stage_call_id,
            }
        ):
            if isinstance(fabric, AgentSkillOSFabric):
                package = plan_execution_package(
                    fabric.workspace,
                    route,
                    query=task.prompt,
                    package_root=generated_root,
                    usage_log_path=usage_log_path,
                    env_file=config.env_file,
                    llm_model=config.planner_model,
                    llm_reasoning_effort=config.reasoning_effort,
                    llm_timeout_seconds=config.planner_timeout_seconds,
                    planner_context_max_tokens=config.planner_context_max_tokens,
                    planner_max_attempts=config.planner_max_attempts,
                    planner_retry_delay_seconds=config.planner_retry_delay_seconds,
                )
            else:
                package = fabric.plan(
                    task.prompt,
                    route=route,
                    package_root=generated_root,
                    usage_log_path=usage_log_path,
                    env_file=config.env_file,
                    llm_model=config.planner_model,
                    llm_reasoning_effort=config.reasoning_effort,
                    llm_timeout_seconds=config.planner_timeout_seconds,
                    planner_context_max_tokens=config.planner_context_max_tokens,
                    planner_max_attempts=config.planner_max_attempts,
                    planner_retry_delay_seconds=config.planner_retry_delay_seconds,
                )
        _clear_paths(package_target)
        shutil.copytree(package.root, package_target)
        usage = _normalize_usage(
            _read_planner_usage(
                config,
                task.task_id,
                stage_call_id=stage_call_id,
                usage_log_path=usage_log_path,
            )
            or {}
        )
    except Exception as exc:
        LOGGER.warning(
            "stage_failed task=%s stage=planner duration_seconds=%.3f error=%s",
            task.task_id,
            time.monotonic() - started,
            _safe_error(exc, config),
        )
        raise _StageFailure("planner", exc) from exc
    finally:
        _remove_generated_path(generated_root, config.graph_workspace / "runs")
    LOGGER.info(
        "stage_completed task=%s stage=planner duration_seconds=%.3f",
        task.task_id,
        time.monotonic() - started,
    )
    return usage


def _run_executor_stage(
    config: RunConfig,
    task: AgentSkillOSTask,
    *,
    task_root: Path,
    published_workspace: Path,
    selected_skill_ids: list[str],
    executor: Executor,
) -> tuple[dict[str, float], int]:
    planned_prompt = (task_root / "execution_package" / "execution_prompt.md").read_text(
        encoding="utf-8"
    )
    max_attempts = config.executor_retries + 1
    for attempt in range(1, max_attempts + 1):
        started = time.monotonic()
        LOGGER.info(
            "stage_started task=%s stage=executor attempt=%d/%d",
            task.task_id,
            attempt,
            max_attempts,
        )
        runtime: ExecutionRuntime | None = None
        try:
            runtime = ExecutionRuntime.create(task.task_id)
            runtime.install_env_file(config.env_file)
            prepare_task_workspace(task, runtime.workspace)
            selected_skill_names = _install_selected_skills(
                config.skill_root,
                selected_skill_ids,
                runtime.skills_dir,
            )
            prompt = render_runtime_execution_prompt(
                planned_prompt,
                execution_root=runtime.root,
                output_dir=runtime.workspace,
                outputs=task.outputs,
            )
            sdk_result = executor(
                prompt,
                execution_root=runtime.root,
                log_path=task_root / "logs" / "executor.jsonl",
                env_file=config.env_file,
                runtime_env=config.runtime_env,
                session_id=f"skillfabric-{config.run_id}-{task.task_id}-executor-{attempt}",
                selected_skills=selected_skill_names,
                timeout_seconds=config.timeout_seconds,
                model=config.model,
                reasoning_effort=config.reasoning_effort,
            )
        except Exception as exc:
            if runtime is not None:
                runtime.cleanup()
            LOGGER.warning(
                "stage_failed task=%s stage=executor attempt=%d/%d duration_seconds=%.3f error=%s",
                task.task_id,
                attempt,
                max_attempts,
                time.monotonic() - started,
                _safe_error(exc, config),
            )
            raise _StageFailure(
                "executor",
                exc,
                executor_retry_count=attempt - 1,
            ) from exc
        try:
            if sdk_result.status != "completed":
                error = RuntimeError(sdk_result.error or "executor returned a failed status")
                LOGGER.warning(
                    "stage_failed task=%s stage=executor attempt=%d/%d "
                    "duration_seconds=%.3f error=%s",
                    task.task_id,
                    attempt,
                    max_attempts,
                    time.monotonic() - started,
                    _safe_error(error, config),
                )
                if attempt == max_attempts:
                    raise _StageFailure(
                        "executor",
                        error,
                        executor_retry_count=attempt - 1,
                    ) from error
                LOGGER.warning(
                    "stage_retry task=%s stage=executor attempt=%d/%d delay_seconds=%.3f",
                    task.task_id,
                    attempt,
                    max_attempts,
                    config.executor_retry_delay_seconds,
                )
                if config.executor_retry_delay_seconds:
                    time.sleep(config.executor_retry_delay_seconds)
                continue
            runtime.publish_workspace(published_workspace)
            LOGGER.info(
                "stage_completed task=%s stage=executor attempt=%d/%d duration_seconds=%.3f",
                task.task_id,
                attempt,
                max_attempts,
                time.monotonic() - started,
            )
            return _normalize_usage(sdk_result.metrics), attempt - 1
        finally:
            runtime.cleanup()
    raise AssertionError("executor retry loop ended unexpectedly")


def _clear_paths(*paths: Path) -> None:
    for path in paths:
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()


def _discard_failed_stage_artifacts(task_root: Path, stage: str) -> None:
    if stage == "route":
        _clear_paths(
            task_root / "route.json",
            task_root / "execution_package",
            task_root / "workspace",
        )
    elif stage == "planner":
        _clear_paths(task_root / "execution_package", task_root / "workspace")
    elif stage == "executor":
        _clear_paths(task_root / "workspace")


def _normalize_usage(metrics: Mapping[str, Any]) -> dict[str, float]:
    normalized: dict[str, float] = {}
    for field, aliases in _USAGE_ALIASES.items():
        for alias in aliases:
            value = metrics.get(alias)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            normalized[field] = float(value)
            break
    return normalized


def _accumulate_usage(target: dict[str, float], usage: Mapping[str, Any]) -> None:
    for field in _USAGE_ALIASES:
        value = usage.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        target[field] = round(target.get(field, 0.0) + float(value), 6)


def _install_selected_skills(
    skill_root: Path,
    selected_skill_ids: Iterable[str],
    target_root: Path,
) -> list[str]:
    target_root.mkdir(parents=True, exist_ok=True)
    installed: list[str] = []
    resolved_skill_root = skill_root.resolve()
    for skill_id in selected_skill_ids:
        name = skill_id.removeprefix("skill:")
        source = (resolved_skill_root / name).resolve()
        try:
            source.relative_to(resolved_skill_root)
        except ValueError as exc:
            raise ValueError(f"selected skill escapes the tier root: {skill_id}") from exc
        if not (source / "SKILL.md").is_file():
            raise FileNotFoundError(f"selected skill is absent from the tier: {skill_id}")
        shutil.copytree(source, target_root / name)
        installed.append(name)
    return installed


def _read_explorer_usage(trace_root: Path) -> dict[str, Any] | None:
    path = trace_root / "explorer" / "usage.json"
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("explorer usage must be a JSON object")
    return payload


def _copy_route_artifacts(source_root: Path | None, target_root: Path) -> None:
    if source_root is None:
        return
    explorer_root = source_root / "explorer"
    analysis = source_root / "analysis.json"
    names = [
        "skill_package.json",
        "usage.json",
        "validation.json",
        "closure.json",
        "error.json",
        "prompt_contract.json",
        "prompt_context.json",
        "prompt.system.md",
        "prompt.user.md",
    ]
    if analysis.is_file():
        target_root.mkdir(parents=True, exist_ok=True)
        shutil.copy2(analysis, target_root / analysis.name)
    for name in names:
        source = explorer_root / name
        if not source.is_file():
            continue
        target_root.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target_root / name)


def _remove_generated_path(path: Path | None, runs_root: Path) -> None:
    if path is None or not path.exists():
        return
    resolved_path = path.resolve()
    try:
        resolved_path.relative_to(runs_root.resolve())
    except ValueError as exc:
        raise ValueError("refusing to remove generated path outside graph runs") from exc
    shutil.rmtree(resolved_path)


def _read_planner_usage(
    config: RunConfig,
    task_id: str,
    *,
    stage_call_id: str,
    usage_log_path: Path,
) -> dict[str, Any] | None:
    path = usage_log_path
    if not path.is_file() or not stage_call_id:
        return None
    totals = summarize_usage(
        load_usage_records(path),
        metadata={
            "experiment_run_id": config.run_id,
            "experiment_tier": config.tier,
            "task_id": task_id,
            "stage_call_id": stage_call_id,
        },
    )
    return totals.to_dict() if totals.total_calls else None


def _load_terminal_result(path: Path, *, expected_task_id: str) -> TaskResult | None:
    if not path.exists() and not path.is_symlink():
        return None
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"task result must be a regular non-symlink file: {path.name}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or set(payload) != _RESULT_FIELDS:
        raise ValueError(f"task result must use the canonical fields: {path.name}")
    status = payload.get("status")
    if status not in {"completed", "failed"}:
        raise ValueError(f"task result status is not terminal: {path.name}")
    if payload.get("task_id") != expected_task_id:
        raise ValueError(f"task result id does not match its directory: {path.name}")
    duration = payload.get("duration_seconds")
    if (
        isinstance(duration, bool)
        or not isinstance(duration, (int, float))
        or not math.isfinite(duration)
        or duration < 0
    ):
        raise ValueError(f"task result duration must be finite and non-negative: {path.name}")
    selected = payload.get("selected_skills")
    if not isinstance(selected, list) or any(not isinstance(value, str) for value in selected):
        raise ValueError(f"task result selected_skills must be strings: {path.name}")
    retry_count = payload.get("executor_retry_count")
    if isinstance(retry_count, bool) or not isinstance(retry_count, int) or retry_count < 0:
        raise ValueError(f"task result retry count must be non-negative: {path.name}")
    error = payload.get("error")
    if status == "completed" and error is not None:
        raise ValueError(f"completed task result must not contain an error: {path.name}")
    if status == "failed" and (not isinstance(error, str) or not error.strip()):
        raise ValueError(f"failed task result must contain an error: {path.name}")
    usage = payload.get("usage")
    if not isinstance(usage, dict) or set(usage) != {"route", "planner", "executor"}:
        raise ValueError(f"task result usage must use the canonical fields: {path.name}")
    return TaskResult(
        task_id=str(payload["task_id"]),
        status=status,
        duration_seconds=float(duration),
        selected_skills=tuple(selected),
        error=error,
        executor_retry_count=retry_count,
        route_usage=_usage_object(usage["route"], "route"),
        planner_usage=_usage_object(usage["planner"], "planner"),
        executor_usage=_usage_object(usage["executor"], "executor"),
    )


def _usage_object(value: Any, stage: str) -> dict[str, float] | None:
    if not isinstance(value, dict):
        raise ValueError(f"task result {stage} usage must be a JSON object")
    unknown = set(value) - set(_USAGE_ALIASES)
    if unknown:
        raise ValueError(f"task result {stage} usage has unknown fields: {sorted(unknown)}")
    normalized = _normalize_usage(value)
    return normalized or None


def _write_run_manifest(
    config: RunConfig,
    validation: dict[str, Any],
    tasks: list[AgentSkillOSTask],
) -> None:
    create_run_manifest(
        config.run_root,
        run_id=config.run_id,
        benchmark="AgentSkillOS",
        method="skillfabric",
        condition=config.tier,
        config=config.method_config(),
        dataset={
            "name": "AgentSkillOS",
            "task_ids": sorted(task.task_id for task in tasks),
        },
        graph=validation["graph"],
        expected_tasks=len(tasks),
    )


def _record_progress(config: RunConfig, results: list[TaskResult]) -> None:
    _write_summary(config, results)
    update_run_status(
        config.run_root,
        state="running",
        completed_tasks=len(results),
        artifacts={"summary": "summary.json"},
    )


def _write_summary(config: RunConfig, results: list[TaskResult]) -> None:
    ordered = sorted(results, key=lambda item: item.task_id)
    _write_json(
        config.run_root / "summary.json",
        {
            "run_id": config.run_id,
            "tier": config.tier,
            "model": config.model,
            "tasks": {
                "total": len(ordered),
                "completed": sum(result.status == "completed" for result in ordered),
                "failed": sum(result.status == "failed" for result in ordered),
                "executor_retries": sum(result.executor_retry_count for result in ordered),
            },
            "usage": {
                "route": _sum_usage(ordered, "route_usage"),
                "planner": _sum_usage(ordered, "planner_usage"),
                "executor": _sum_usage(ordered, "executor_usage"),
            },
            "results": [result.to_dict() for result in ordered],
        },
    )


def _sum_usage(results: list[TaskResult], attribute: str) -> dict[str, float]:
    totals: dict[str, float] = {}
    for result in results:
        _accumulate_usage(totals, getattr(result, attribute) or {})
    return totals


def _safe_error(error: BaseException | str, config: RunConfig) -> str:
    text = str(error)
    replacements = {
        str(config.graph_workspace): "<graph_workspace>",
        str(config.run_root): "<run_root>",
        str(config.skill_root): "<skill_root>",
        str(config.tasks_dir): "<tasks_dir>",
        str(config.env_file): "<env_file>",
        str(Path.home()): "~",
    }
    if config.runtime_env is not None:
        replacements[str(config.runtime_env)] = "<runtime_env>"
    for source, replacement in sorted(replacements.items(), key=lambda item: -len(item[0])):
        text = text.replace(source, replacement)
    text = redact_credentials(text)
    text = " ".join(text.split())[:2_000]
    return f"{type(error).__name__}: {text}" if isinstance(error, BaseException) else text

"""Prepare and execute label-free SkillRouter routing runs."""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from fcntl import LOCK_EX, LOCK_NB, LOCK_UN, flock
from pathlib import Path
from threading import Event, Lock
from typing import Any

from skillfabric_experiments.core.runs import (
    create_run_manifest,
    read_run_manifest,
    update_run_status,
)
from skillfabric_experiments.skillrouter.artifacts import (
    append_log_line,
    atomic_write_json,
    load_terminal_result,
    read_regular_bytes,
    sanitize_json,
    sanitize_text,
)
from skillfabric_experiments.skillrouter.capabilities import (
    PreflightReport,
    preflight,
)
from skillfabric_experiments.skillrouter.config import RunConfig
from skillfabric_experiments.skillrouter.data import (
    canonical_json_sha256,
    load_scored_tasks,
    strict_json_loads,
    validate_route_data,
)
from skillfabric_experiments.skillrouter.identity import IdentityMap, load_identity_map
from skillfabric_experiments.skillrouter.methods.base import MethodContext, RouteMethod
from skillfabric_experiments.skillrouter.methods.registry import create_method
from skillfabric_experiments.skillrouter.models import (
    ArtifactManifestEntry,
    AttemptRecord,
    BenchmarkTask,
    CapabilityReport,
    MethodMetadata,
    MethodRouteResult,
    RouteRequest,
    TerminalResult,
    freeze_json_object,
)


@dataclass(frozen=True, slots=True)
class PreparedRun:
    """A fully validated, still read-only run ready to acquire its process lock."""

    config: RunConfig
    tasks: tuple[BenchmarkTask, ...]
    identity_map: IdentityMap
    method: RouteMethod
    method_metadata: MethodMetadata
    preflight_report: PreflightReport
    capability: CapabilityReport

    @property
    def run_root(self) -> Path:
        return self.config.run_root


class PreflightError(RuntimeError):
    """The run cannot start because a readiness check failed."""


class RunLockError(RuntimeError):
    """Another process owns the canonical run directory."""


class _RunLock:
    """One held kernel lock; releasing it never mutates the pathname."""

    __slots__ = ("descriptor", "path")

    def __init__(self, descriptor: int, path: Path) -> None:
        self.descriptor = descriptor
        self.path = path

    def close(self) -> None:
        descriptor = self.descriptor
        if descriptor < 0:
            return
        self.descriptor = -1
        try:
            flock(descriptor, LOCK_UN)
        finally:
            os.close(descriptor)


class RouteExecutionError(RuntimeError):
    """A routing-method or route-output failure eligible for terminalization."""


class RouteContractError(RuntimeError):
    """A routing method returned a value that violates the adapter contract."""


@dataclass(frozen=True, slots=True)
class RunOutcome:
    """Deterministic coordinator output for one complete route phase."""

    run_root: Path
    results: tuple[TerminalResult, ...]
    executed_count: int
    resumed_count: int
    predictions: Mapping[str, tuple[str, ...]]
    summary: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.predictions, Mapping):
            raise ValueError("predictions must be a mapping")
        for task_id, prediction_ids in self.predictions.items():
            if not isinstance(task_id, str) or not isinstance(prediction_ids, (list, tuple)):
                raise ValueError("predictions must map task IDs to prediction sequences")
            if any(not isinstance(item, str) for item in prediction_ids):
                raise ValueError("prediction IDs must be strings")
        object.__setattr__(
            self,
            "predictions",
            freeze_json_object(self.predictions, "predictions"),
        )
        object.__setattr__(self, "summary", freeze_json_object(self.summary, "summary"))


@dataclass(frozen=True, slots=True)
class _ExecutedTask:
    result: TerminalResult
    start_index: int
    started_at: str
    finished_at: str


ProgressCallback = Callable[[str], None]


def prepare_run(
    config: RunConfig,
    *,
    preflight_runner: Callable[[RunConfig], PreflightReport] | None = None,
    method_factory: Callable[[str, RunConfig], RouteMethod] = create_method,
    tasks_loader: Callable[[], tuple[BenchmarkTask, ...]] | None = None,
    identity_loader: Callable[[], IdentityMap] | None = None,
) -> PreparedRun:
    """Validate readiness without creating any run artifacts."""

    if not isinstance(config, RunConfig):
        raise ValueError("config must be a RunConfig")
    if preflight_runner is None:
        report = preflight(
            config,
            data_validator=lambda: validate_route_data(
                config.data_root,
                scored_tasks_path=config.scored_tasks,
            ),
            identity_loader=lambda: load_identity_map(
                config.identity_root,
                data_root=config.data_root,
            ),
        )
    else:
        report = preflight_runner(config)
    if not isinstance(report, PreflightReport):
        raise PreflightError("global preflight returned an invalid report")
    report = _sanitize_preflight_report(report, roots=_config_private_roots(config))
    if not report.ready:
        codes = ", ".join(blocker.code for blocker in report.capability.blockers)
        raise PreflightError(f"global preflight blocked the run: {codes}")
    method = method_factory(config.method, config)
    metadata = method.metadata()
    if not isinstance(metadata, MethodMetadata):
        raise PreflightError("method metadata returned an invalid record")
    metadata_payload = sanitize_json(metadata.to_dict(), roots=_config_private_roots(config))
    metadata = MethodMetadata.from_dict(metadata_payload)
    if (
        metadata.method != config.method
        or metadata.model != config.model
        or metadata.reasoning_effort != config.reasoning_effort
    ):
        raise PreflightError("method metadata does not match the run configuration")
    requires_graph = config.method == "skillfabric"
    declared_graph_requirement = metadata.details.get("requires_graph")
    if declared_graph_requirement is not None and declared_graph_requirement is not requires_graph:
        raise PreflightError("method metadata graph requirement does not match the registry")
    capability = method.preflight(MethodContext(config=config, preflight_report=report))
    if not isinstance(capability, CapabilityReport):
        raise PreflightError("method preflight returned an invalid report")
    capability_payload = sanitize_json(
        capability.to_dict(),
        roots=_config_private_roots(config),
    )
    capability = CapabilityReport.from_dict(capability_payload)
    if not capability.capable:
        codes = ", ".join(blocker.code for blocker in capability.blockers)
        raise PreflightError(f"method preflight blocked the run: {codes}")

    load_tasks = (
        (
            lambda: load_scored_tasks(
                config.data_root,
                scored_tasks_path=config.scored_tasks,
            )
        )
        if tasks_loader is None
        else tasks_loader
    )
    load_identities = (
        (
            lambda: load_identity_map(
                config.identity_root,
                data_root=config.data_root,
            )
        )
        if identity_loader is None
        else identity_loader
    )
    tasks = _validated_tasks(load_tasks(), config=config)
    identities = load_identities()
    if not isinstance(identities, IdentityMap):
        raise ValueError("identity loader must return IdentityMap")
    if report.identity_report != identities.report.to_dict():
        raise ValueError("preflight identity report does not match the loaded identity map")
    if report.data_report is None or report.data_report.get("scored_tasks") != len(tasks):
        raise ValueError("preflight data report does not match the route task roster")
    if requires_graph and report.graph_report is None:
        raise ValueError("graph-dependent ready preflight must include a graph report")
    if not requires_graph and report.graph_report is not None:
        raise ValueError("graph-independent ready preflight must keep graph_report null")

    return PreparedRun(
        config=config,
        tasks=tasks,
        identity_map=identities,
        method=method,
        method_metadata=metadata,
        preflight_report=report,
        capability=capability,
    )


def _raise_walk_error(error: OSError) -> None:
    raise error


def run_prepared(
    prepared: PreparedRun,
    *,
    utc_now: Callable[[], datetime] | None = None,
    progress_callback: ProgressCallback | None = None,
) -> RunOutcome:
    """Open the canonical run under an exclusive lock and execute pending tasks."""

    if not isinstance(prepared, PreparedRun):
        raise ValueError("prepared must be a PreparedRun")
    if progress_callback is not None and not callable(progress_callback):
        raise ValueError("progress_callback must be callable")
    now = (lambda: datetime.now(UTC)) if utc_now is None else utc_now
    run_root = prepared.run_root
    run_lock = _acquire_run_lock(prepared)
    run_opened = False
    manifest_was_complete = False
    results_by_task: dict[str, TerminalResult] = {}
    try:
        block_started_at = _utc_text(now())
        run_root.parent.mkdir(parents=True, exist_ok=True)
        _open_run_root(prepared)
        manifest_was_complete = (
            read_run_manifest(run_root).get("status", {}).get("state") == "complete"
        )
        if not manifest_was_complete:
            update_run_status(run_root, state="running", completed_tasks=0)
        run_opened = True
        _emit_progress(
            prepared,
            timestamp=block_started_at,
            message=(
                "route phase started "
                f"method={prepared.config.method} budget={prepared.config.budget} "
                f"repetition={prepared.config.repetition} run_id={prepared.config.run_id} "
                f"total={len(prepared.tasks)} concurrency={prepared.config.parallel} "
                "preflight=ready"
            ),
            callback=progress_callback,
        )
        schedule_by_task: dict[str, dict[str, Any]] = {}
        pending: list[BenchmarkTask] = []
        for task in prepared.tasks:
            started_at = _utc_text(now())
            result = _resume_task(prepared, task)
            if result is None:
                _clear_incomplete_task(prepared, task.task_id)
                pending.append(task)
                continue
            finished_at = _utc_text(now())
            results_by_task[task.task_id] = result
            schedule_by_task[task.task_id] = {
                "task_id": task.task_id,
                "disposition": "resumed",
                "terminal_status": result.status,
                "dispatch_index": None,
                "start_index": None,
                "completion_index": None,
                "started_at": started_at,
                "finished_at": finished_at,
            }
            _emit_task_progress(
                prepared,
                result,
                disposition="resumed",
                terminal_count=len(results_by_task),
                total_count=len(prepared.tasks),
                started_at=started_at,
                finished_at=finished_at,
                callback=progress_callback,
            )

        _emit_progress(
            prepared,
            timestamp=_utc_text(now()),
            message=(
                f"resume scan completed resumed={len(results_by_task)} "
                f"pending={len(pending)} total={len(prepared.tasks)}"
            ),
            callback=progress_callback,
        )

        cancellation = Event()
        start_lock = Lock()
        start_order: list[str] = []
        dispatch_order = [task.task_id for task in pending]
        dispatch_indices = {task_id: index for index, task_id in enumerate(dispatch_order, start=1)}
        completion_order: list[str] = []
        executor = ThreadPoolExecutor(max_workers=prepared.config.parallel)
        future_tasks: dict[Any, BenchmarkTask] = {}
        try:
            _emit_progress(
                prepared,
                timestamp=_utc_text(now()),
                message=(
                    f"route dispatch prepared pending={len(pending)} "
                    f"concurrency={prepared.config.parallel}"
                ),
                callback=progress_callback,
            )
            future_tasks = {
                executor.submit(
                    _execute_task_timed,
                    prepared,
                    task,
                    now,
                    cancellation,
                    start_order,
                    start_lock,
                ): task
                for task in pending
            }
            for future in as_completed(future_tasks):
                task = future_tasks[future]
                executed = future.result()
                if executed is None:
                    continue
                completion_order.append(task.task_id)
                completion_index = len(completion_order)
                results_by_task[task.task_id] = executed.result
                schedule_by_task[task.task_id] = {
                    "task_id": task.task_id,
                    "disposition": "executed",
                    "terminal_status": executed.result.status,
                    "dispatch_index": dispatch_indices[task.task_id],
                    "start_index": executed.start_index,
                    "completion_index": completion_index,
                    "started_at": executed.started_at,
                    "finished_at": executed.finished_at,
                }
                _emit_task_progress(
                    prepared,
                    executed.result,
                    disposition="executed",
                    terminal_count=len(results_by_task),
                    total_count=len(prepared.tasks),
                    started_at=executed.started_at,
                    finished_at=executed.finished_at,
                    callback=progress_callback,
                )
        except BaseException:
            cancellation.set()
            for future in future_tasks:
                future.cancel()
            raise
        finally:
            cancellation.set()
            executor.shutdown(wait=True, cancel_futures=True)

        task_order = tuple(task.task_id for task in prepared.tasks)
        if set(results_by_task) != set(task_order):
            raise RuntimeError("route phase did not produce every terminal task result")
        ordered_results = tuple(results_by_task[task_id] for task_id in task_order)
        schedule_tasks = [schedule_by_task[task_id] for task_id in task_order]
        executed_count = len(pending)
        resumed_count = len(prepared.tasks) - executed_count
        predictions = {
            result.task_id: list(result.prediction_ids)
            if result.status == "completed_nonempty"
            else []
            for result in ordered_results
        }
        summary = _summary_payload(
            ordered_results,
            executed_count=executed_count,
            resumed_count=resumed_count,
        )
        block_finished_at = _utc_text(now())
        atomic_write_json(run_root / "predictions.json", predictions)
        atomic_write_json(
            run_root / "schedule.json",
            {
                "schema_version": 2,
                "phase": "route",
                "block": {
                    "block_id": (
                        f"{prepared.config.method}:B{prepared.config.budget}:"
                        f"{prepared.config.run_id}"
                    ),
                    "method": prepared.config.method,
                    "budget": prepared.config.budget,
                    "repetition": prepared.config.repetition,
                    "run_id": prepared.config.run_id,
                    "concurrency": prepared.config.parallel,
                    "started_at": block_started_at,
                    "finished_at": block_finished_at,
                },
                "task_order": [task.task_id for task in prepared.tasks],
                "dispatch_order": dispatch_order,
                "start_order": start_order,
                "completion_order": completion_order,
                "tasks": schedule_tasks,
            },
        )
        atomic_write_json(run_root / "summary.json", summary)
        update_run_status(
            run_root,
            state="complete",
            completed_tasks=len(ordered_results),
            artifacts={
                "predictions": "predictions.json",
                "schedule": "schedule.json",
                "summary": "summary.json",
            },
        )
        _emit_progress(
            prepared,
            timestamp=block_finished_at,
            message=(
                "route phase completed "
                f"terminal={len(ordered_results)} executed={executed_count} "
                f"resumed={resumed_count} failed={summary['status_counts']['route_failed']}"
            ),
            callback=progress_callback,
        )
        return RunOutcome(
            run_root=run_root,
            results=ordered_results,
            executed_count=executed_count,
            resumed_count=resumed_count,
            predictions=predictions,
            summary=summary,
        )
    except BaseException as exc:
        if run_opened and not manifest_was_complete:
            with suppress(Exception):
                update_run_status(
                    run_root,
                    state="failed",
                    completed_tasks=len(results_by_task),
                )
                _emit_progress(
                    prepared,
                    timestamp=_utc_text(now()),
                    message=(
                        f"route phase aborted terminal={len(results_by_task)}/"
                        f"{len(prepared.tasks)} error_class={type(exc).__name__} "
                        f"error={str(exc) or type(exc).__name__}"
                    ),
                    callback=progress_callback,
                )
        raise
    finally:
        run_lock.close()


def run_experiment(
    config: RunConfig,
    *,
    utc_now: Callable[[], datetime] | None = None,
    progress_callback: ProgressCallback | None = None,
    **injected: Any,
) -> RunOutcome:
    """Prepare read-only, then execute the canonical run under its lock."""

    prepared = prepare_run(config, **injected)
    return run_prepared(
        prepared,
        utc_now=utc_now,
        progress_callback=progress_callback,
    )


def _emit_progress(
    prepared: PreparedRun,
    *,
    timestamp: str,
    message: str,
    callback: ProgressCallback | None,
) -> None:
    line = sanitize_text(
        f"[{timestamp}] {message}",
        roots=_private_roots(prepared),
    )
    append_log_line(prepared.run_root / "run.log", line)
    if callback is not None:
        with suppress(Exception):
            callback(line)


def _emit_task_progress(
    prepared: PreparedRun,
    result: TerminalResult,
    *,
    disposition: str,
    terminal_count: int,
    total_count: int,
    started_at: str,
    finished_at: str,
    callback: ProgressCallback | None,
) -> None:
    total_tokens = result.usage.get("total_tokens")
    total_tokens_text = (
        str(total_tokens) if type(total_tokens) is int and total_tokens >= 0 else "unavailable"
    )
    cost_text = f"{result.cost:.6f}" if result.cost is not None else "unavailable"
    attempt_statuses = ",".join(attempt.status for attempt in result.attempts) or "none"
    failed_attempts = sum(attempt.status == "failed" for attempt in result.attempts)
    message = (
        f"task terminal progress={terminal_count}/{total_count} task_id={result.task_id} "
        f"disposition={disposition} status={result.status} selected={result.selected_count} "
        f"invalid={len(result.invalid_items)} attempts={len(result.attempts)} "
        f"failed_attempts={failed_attempts} attempt_statuses={attempt_statuses} "
        f"latency_seconds={result.latency:.3f} started_at={started_at} "
        f"finished_at={finished_at} usage_total={total_tokens_text} cost_usd={cost_text}"
    )
    if result.error_class is not None:
        message += f" error_class={result.error_class} error={result.sanitized_error}"
    _emit_progress(
        prepared,
        timestamp=finished_at,
        message=message,
        callback=callback,
    )


def _resume_task(prepared: PreparedRun, task: BenchmarkTask) -> TerminalResult | None:
    task_root = prepared.run_root / "tasks" / task.task_id
    result_path = task_root / "result.json"
    if not result_path.exists() and not result_path.is_symlink():
        return None
    result = load_terminal_result(
        result_path,
        expected_task_id=task.task_id,
        expected_method=prepared.config.method,
        expected_budget=prepared.config.budget,
        expected_run_id=prepared.config.run_id,
    )
    if result.trace_id != _trace_id(prepared, task.task_id):
        raise ValueError("terminal result trace_id does not match the prepared run")
    if result.method_metadata != prepared.method_metadata:
        raise ValueError("terminal result method metadata does not match the prepared run")
    if result.capability != prepared.capability:
        raise ValueError("terminal result capability does not match the prepared run")
    expected_predictions = tuple(
        prepared.identity_map.resolve_source(graph_id) for graph_id in result.graph_skill_ids
    )
    if result.prediction_ids != expected_predictions:
        raise ValueError("terminal result prediction IDs do not match the identity resolver")

    request_path = task_root / "request.json"
    try:
        request_content = read_regular_bytes(request_path, label="route request")
    except (FileNotFoundError, ValueError) as exc:
        raise ValueError(
            "resumed request.json must be a regular non-symlink file with regular parents"
        ) from exc
    try:
        request_text = request_content.decode("utf-8")
    except UnicodeError:
        raise ValueError("resumed request.json must contain strict UTF-8 JSON") from None
    request_payload = strict_json_loads(
        request_text,
        label=str(request_path),
    )
    expected_request = RouteRequest(
        run_id=prepared.config.run_id,
        trace_id=_trace_id(prepared, task.task_id),
        task=task,
        budget=prepared.config.budget,
    )
    if RouteRequest.from_dict(request_payload) != expected_request:
        raise ValueError("resumed request does not match the prepared task")
    _validate_result_artifacts(task_root, result)
    return result


def _clear_incomplete_task(prepared: PreparedRun, task_id: str) -> None:
    if prepared.config.graph_workspace is not None:
        _clear_stale_trace(prepared, task_id)
    tasks_root = prepared.run_root / "tasks"
    if tasks_root.is_symlink() or (tasks_root.exists() and not tasks_root.is_dir()):
        raise ValueError("tasks root must be a regular directory")
    task_root = tasks_root / task_id
    if task_root.is_symlink():
        raise ValueError("incomplete task root may not be a symlink")
    if task_root.exists():
        if not task_root.is_dir():
            raise ValueError("incomplete task root must be a directory")
        shutil.rmtree(task_root)


def _clear_stale_trace(prepared: PreparedRun, task_id: str) -> None:
    trace_name = _trace_id(prepared, task_id)
    if Path(trace_name).parts != (trace_name,):
        raise ValueError("stale trace identity must name one immediate child")
    runs_descriptor = _open_existing_directory_nofollow(prepared.config.graph_workspace / "runs")
    if runs_descriptor is None:
        return
    trace_descriptor: int | None = None
    try:
        try:
            trace_stat = os.stat(trace_name, dir_fd=runs_descriptor, follow_symlinks=False)
        except FileNotFoundError:
            return
        if not stat.S_ISDIR(trace_stat.st_mode):
            raise ValueError("stale trace must be a regular directory and not a symlink")
        trace_descriptor = _open_trace_directory(
            runs_descriptor,
            trace_name,
            expected=trace_stat,
        )
        _validate_trace_tree(trace_descriptor)
        _delete_trace_tree(trace_descriptor)
        current = os.stat(trace_name, dir_fd=runs_descriptor, follow_symlinks=False)
        opened = os.fstat(trace_descriptor)
        if (
            not stat.S_ISDIR(current.st_mode)
            or current.st_dev != opened.st_dev
            or current.st_ino != opened.st_ino
        ):
            raise ValueError("stale trace identity changed during cleanup")
        os.close(trace_descriptor)
        trace_descriptor = None
        os.rmdir(trace_name, dir_fd=runs_descriptor)
    finally:
        if trace_descriptor is not None:
            os.close(trace_descriptor)
        os.close(runs_descriptor)


def _open_existing_directory_nofollow(path: Path) -> int | None:
    absolute = path.expanduser().absolute()
    flags = (
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    descriptor = os.open(absolute.anchor, flags)
    try:
        for component in absolute.parts[1:]:
            try:
                child = os.open(component, flags, dir_fd=descriptor)
            except FileNotFoundError:
                os.close(descriptor)
                return None
            except OSError as exc:
                raise ValueError(
                    "stale trace parent must be a regular non-symlink directory"
                ) from exc
            os.close(descriptor)
            descriptor = child
        return descriptor
    except BaseException:
        with suppress(OSError):
            os.close(descriptor)
        raise


def _open_trace_directory(parent_descriptor: int, name: str, *, expected: os.stat_result) -> int:
    flags = (
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        descriptor = os.open(name, flags, dir_fd=parent_descriptor)
    except OSError as exc:
        raise ValueError("stale trace must be a regular non-symlink directory") from exc
    opened = os.fstat(descriptor)
    if opened.st_dev != expected.st_dev or opened.st_ino != expected.st_ino:
        os.close(descriptor)
        raise ValueError("stale trace identity changed during cleanup")
    return descriptor


def _validate_trace_tree(descriptor: int) -> None:
    for name in sorted(os.listdir(descriptor)):
        entry = os.stat(name, dir_fd=descriptor, follow_symlinks=False)
        if stat.S_ISREG(entry.st_mode):
            continue
        if not stat.S_ISDIR(entry.st_mode):
            raise ValueError("stale trace may contain only regular files and directories")
        child = _open_trace_directory(descriptor, name, expected=entry)
        try:
            _validate_trace_tree(child)
        finally:
            os.close(child)


def _delete_trace_tree(descriptor: int) -> None:
    for name in sorted(os.listdir(descriptor)):
        entry = os.stat(name, dir_fd=descriptor, follow_symlinks=False)
        if stat.S_ISREG(entry.st_mode):
            os.unlink(name, dir_fd=descriptor)
            continue
        if not stat.S_ISDIR(entry.st_mode):
            raise ValueError("stale trace may contain only regular files and directories")
        child = _open_trace_directory(descriptor, name, expected=entry)
        try:
            _delete_trace_tree(child)
        finally:
            os.close(child)
        os.rmdir(name, dir_fd=descriptor)


def _validate_result_artifacts(task_root: Path, result: TerminalResult) -> None:
    actual = _build_artifact_manifest(
        task_root,
        method_artifacts=result.method_artifacts,
        attempts=result.attempts,
    )
    if actual != result.artifact_manifest:
        raise ValueError("result artifact manifest drifted after terminal publication")


def _execute_task(prepared: PreparedRun, task: BenchmarkTask) -> TerminalResult:
    task_root = prepared.run_root / "tasks" / task.task_id
    task_root.mkdir(parents=True, exist_ok=True)
    request = RouteRequest(
        run_id=prepared.config.run_id,
        trace_id=_trace_id(prepared, task.task_id),
        task=task,
        budget=prepared.config.budget,
    )
    atomic_write_json(task_root / "request.json", request.to_dict())
    method_result: MethodRouteResult
    prediction_ids: tuple[str, ...]
    normalized: MethodRouteResult | None = None
    try:
        routed = prepared.method.route(request, task_root)
        if not isinstance(routed, MethodRouteResult):
            raise RouteContractError("method.route() must return MethodRouteResult")
        normalized_payload = sanitize_json(
            routed.to_dict(),
            roots=_private_roots(prepared),
        )
        normalized = MethodRouteResult.from_dict(normalized_payload)
        method_result = normalized
        if method_result.method != prepared.method_metadata.method:
            raise RouteContractError("method result does not match method metadata")
        if method_result.budget != request.budget:
            raise RouteContractError("method result budget does not match route request")
        prediction_ids = tuple(
            prepared.identity_map.resolve_source(graph_id)
            for graph_id in method_result.graph_skill_ids
        )
    except RouteExecutionError as exc:
        source = normalized
        method_result = _failed_method_result(prepared, request, exc, source=source)
        prediction_ids = ()
    artifact_manifest = _build_artifact_manifest(
        task_root,
        method_artifacts=method_result.method_artifacts,
        attempts=method_result.attempts,
    )
    terminal = TerminalResult.from_method_result(
        request=request,
        method_metadata=prepared.method_metadata,
        capability=prepared.capability,
        result=method_result,
        prediction_ids=prediction_ids,
        artifact_manifest=artifact_manifest,
    )
    atomic_write_json(task_root / "result.json", terminal.to_dict())
    return terminal


def _build_artifact_manifest(
    task_root: Path,
    *,
    method_artifacts: tuple[str, ...],
    attempts: tuple[AttemptRecord, ...],
) -> tuple[ArtifactManifestEntry, ...]:
    declared = tuple(
        sorted(
            {
                *method_artifacts,
                *(path for attempt in attempts for path in attempt.artifact_paths),
            }
        )
    )
    return tuple(_snapshot_artifact(task_root, relative) for relative in declared)


def _snapshot_artifact(task_root: Path, relative: str) -> ArtifactManifestEntry:
    candidate = task_root / relative
    cursor = task_root
    for part in Path(relative).parts:
        cursor /= part
        if cursor.is_symlink():
            raise ValueError(f"result artifact may not be a symlink: {relative}")
    if not candidate.exists():
        raise ValueError(f"result artifact is missing: {relative}")
    if candidate.is_file():
        size_bytes, digest = _regular_file_identity(candidate)
        return ArtifactManifestEntry(
            path=relative,
            kind="file",
            size_bytes=size_bytes,
            sha256=digest,
        )
    if not candidate.is_dir():
        raise ValueError(f"result artifact must be a regular file or directory: {relative}")
    records: list[dict[str, Any]] = []
    size_bytes = 0
    for directory, directory_names, file_names in os.walk(
        candidate,
        followlinks=False,
        onerror=_raise_walk_error,
    ):
        directory_names.sort()
        file_names.sort()
        directory_path = Path(directory)
        for name in directory_names:
            child = directory_path / name
            child_relative = child.relative_to(candidate).as_posix()
            if child.is_symlink():
                raise ValueError(f"result artifact may not contain symlinks: {relative}")
            records.append({"kind": "directory", "path": child_relative})
        for name in file_names:
            child = directory_path / name
            child_relative = child.relative_to(candidate).as_posix()
            if child.is_symlink():
                raise ValueError(f"result artifact may not contain symlinks: {relative}")
            child_size, child_digest = _regular_file_identity(child)
            size_bytes += child_size
            records.append(
                {
                    "kind": "file",
                    "path": child_relative,
                    "size_bytes": child_size,
                    "sha256": child_digest,
                }
            )
    return ArtifactManifestEntry(
        path=relative,
        kind="directory",
        size_bytes=size_bytes,
        sha256=canonical_json_sha256(records),
    )


def _regular_file_identity(path: Path) -> tuple[int, str]:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    descriptor = os.open(path, flags)
    digest = hashlib.sha256()
    size_bytes = 0
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ValueError(f"result artifact must be a regular file: {path.name}")
        while chunk := os.read(descriptor, 1024 * 1024):
            size_bytes += len(chunk)
            digest.update(chunk)
    finally:
        os.close(descriptor)
    return size_bytes, digest.hexdigest()


def _execute_task_timed(
    prepared: PreparedRun,
    task: BenchmarkTask,
    now: Callable[[], datetime],
    cancellation: Event,
    start_order: list[str],
    start_lock: Lock,
) -> _ExecutedTask | None:
    if cancellation.is_set():
        return None
    with start_lock:
        start_order.append(task.task_id)
        start_index = len(start_order)
    started_at = _utc_text(now())
    try:
        result = _execute_task(prepared, task)
    except BaseException:
        cancellation.set()
        raise
    return _ExecutedTask(
        result=result,
        start_index=start_index,
        started_at=started_at,
        finished_at=_utc_text(now()),
    )


def _failed_method_result(
    prepared: PreparedRun,
    request: RouteRequest,
    error: Exception,
    *,
    source: MethodRouteResult | None = None,
) -> MethodRouteResult:
    error_class = type(error).__name__
    message = sanitize_text(str(error) or error_class, roots=_private_roots(prepared))
    source_artifacts = source.method_artifacts if source is not None else ()
    source_attempt_artifacts = (
        tuple(path for attempt in source.attempts for path in attempt.artifact_paths)
        if source is not None
        else ()
    )
    attempt_artifacts = tuple(dict.fromkeys((*source_attempt_artifacts, *source_artifacts)))
    attempt = AttemptRecord(
        attempt=1,
        status="failed",
        duration_seconds=source.latency if source is not None else 0.0,
        usage=source.usage if source is not None else {},
        cost=source.cost if source is not None else None,
        error_class=error_class,
        sanitized_error=message,
        artifact_paths=attempt_artifacts,
    )
    diagnostic = f"{error_class}: {message}"
    raw_items = tuple(dict.fromkeys((*source.raw_items, diagnostic))) if source else (diagnostic,)
    return MethodRouteResult(
        method=prepared.method_metadata.method,
        budget=request.budget,
        status="route_failed",
        raw_items=raw_items,
        native_items=(),
        graph_skill_ids=(),
        invalid_items=(),
        selected_count=0,
        attempts=(attempt,),
        latency=source.latency if source is not None else 0.0,
        usage=source.usage if source is not None else {},
        cost=source.cost if source is not None else None,
        error_class=error_class,
        sanitized_error=message,
        method_artifacts=source_artifacts,
    )


def _open_run_root(prepared: PreparedRun) -> None:
    run_root = prepared.run_root
    if run_root.is_symlink():
        raise ValueError("run root may not be a symlink")
    if run_root.exists() and not run_root.is_dir():
        raise ValueError("run root must be a directory")
    graph = prepared.preflight_report.graph_report
    create_run_manifest(
        run_root,
        run_id=prepared.config.run_id,
        benchmark="SkillRouter",
        method=prepared.config.method,
        condition=(
            f"B{prepared.config.budget}"
            if prepared.config.condition == "main"
            else prepared.config.condition
        ),
        config=prepared.config.to_manifest(),
        dataset={
            "name": "SkillRouter",
            "task_ids": [task.task_id for task in prepared.tasks],
        },
        graph=None if graph is None else dict(graph),
        expected_tasks=len(prepared.tasks),
    )


def _trace_id(prepared: PreparedRun, task_id: str) -> str:
    config = prepared.config
    components = [
        config.method,
        config.model,
        str(config.budget),
        config.run_id,
    ]
    if config.condition != "main":
        components.append(config.condition)
    components.append(task_id)
    material = "\0".join(components).encode("utf-8")
    return f"skillrouter-{hashlib.sha256(material).hexdigest()}"


def _acquire_run_lock(prepared: PreparedRun) -> _RunLock:
    config = prepared.config
    locks_root = config.runs_root / ".locks"
    if locks_root.is_symlink():
        raise RunLockError("run lock directory may not be a symlink")
    try:
        locks_root.mkdir(parents=True, mode=0o700, exist_ok=True)
    except OSError as exc:
        raise RunLockError("cannot create the run lock directory") from exc
    if locks_root.is_symlink() or not locks_root.is_dir():
        raise RunLockError("run lock directory must be a regular directory")

    lock_name = (
        f"{config.condition}-{config.model}-{config.method}-B{config.budget}-{config.run_id}.lock"
    )
    lock_path = locks_root / lock_name
    lock_identity = (
        "skillrouter-run-lock-v1\n"
        + canonical_json_sha256(
            {
                "condition": config.condition,
                "model": config.model,
                "method": config.method,
                "budget": config.budget,
                "run_id": config.run_id,
            }
        )
        + "\n"
    ).encode("ascii")
    common_flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    created = False
    try:
        descriptor = os.open(
            lock_path,
            common_flags | os.O_CREAT | os.O_EXCL,
            0o600,
        )
        created = True
    except FileExistsError:
        try:
            descriptor = os.open(lock_path, common_flags)
        except OSError as exc:
            raise RunLockError("run lock must be a regular non-symlink file") from exc
    except OSError as exc:
        raise RunLockError("cannot create the run lock file") from exc

    try:
        descriptor_stat = os.fstat(descriptor)
        if not stat.S_ISREG(descriptor_stat.st_mode) or descriptor_stat.st_nlink != 1:
            raise RunLockError("run lock must be a singly linked regular file")
        try:
            flock(descriptor, LOCK_EX | LOCK_NB)
        except BlockingIOError as exc:
            raise RunLockError("canonical run is already owned by another process") from exc
        path_stat = os.stat(lock_path, follow_symlinks=False)
        if (
            not stat.S_ISREG(path_stat.st_mode)
            or path_stat.st_dev != descriptor_stat.st_dev
            or path_stat.st_ino != descriptor_stat.st_ino
        ):
            raise RunLockError("run lock pathname identity changed during acquisition")
        existing_identity = _read_descriptor(descriptor)
        if created or (
            len(existing_identity) < len(lock_identity)
            and lock_identity.startswith(existing_identity)
        ):
            _replace_descriptor_content(descriptor, lock_identity)
        elif existing_identity != lock_identity:
            raise RunLockError("run lock does not contain the canonical identity")
        return _RunLock(descriptor, lock_path)
    except BaseException:
        with suppress(OSError):
            flock(descriptor, LOCK_UN)
        os.close(descriptor)
        raise


def _read_descriptor(descriptor: int) -> bytes:
    os.lseek(descriptor, 0, os.SEEK_SET)
    chunks: list[bytes] = []
    while chunk := os.read(descriptor, 4096):
        chunks.append(chunk)
    return b"".join(chunks)


def _write_all(descriptor: int, content: bytes) -> None:
    view = memoryview(content)
    while view:
        written = os.write(descriptor, view)
        if written <= 0:
            raise OSError("incomplete run lock write")
        view = view[written:]


def _replace_descriptor_content(descriptor: int, content: bytes) -> None:
    os.lseek(descriptor, 0, os.SEEK_SET)
    _write_all(descriptor, content)
    os.ftruncate(descriptor, len(content))
    os.fsync(descriptor)


def _summary_payload(
    results: tuple[TerminalResult, ...],
    *,
    executed_count: int,
    resumed_count: int,
) -> dict[str, Any]:
    counts = {
        status: sum(result.status == status for result in results)
        for status in ("completed_nonempty", "completed_empty", "route_failed")
    }
    return {
        "schema_version": 1,
        "phase": "route",
        "terminal_tasks": len(results),
        "executed_tasks": executed_count,
        "resumed_tasks": resumed_count,
        "status_counts": counts,
    }


def _private_roots(prepared: PreparedRun) -> tuple[Path, ...]:
    return _config_private_roots(prepared.config)


def _config_private_roots(config: RunConfig) -> tuple[Path, ...]:
    values = (
        config.env_file,
        config.runs_root,
        config.codex_bin,
        config.skillsvote_workspace,
        config.skillsvote_manifest,
    )
    roots = tuple(value for value in values if value is not None)
    return (config.graph_workspace, *roots) if config.graph_workspace is not None else roots


def _sanitize_preflight_report(
    report: PreflightReport,
    *,
    roots: tuple[Path, ...],
) -> PreflightReport:
    payload = sanitize_json(report.to_dict(), roots=roots)
    if not isinstance(payload, dict):
        raise AssertionError("sanitized preflight report must remain an object")
    capability = CapabilityReport.from_dict(payload["capability"])
    sanitized = PreflightReport(
        data_report=payload["data_report"],
        identity_report=payload["identity_report"],
        graph_report=payload["graph_report"],
        capability=capability,
    )
    if payload["ready"] is not sanitized.ready:
        raise ValueError("sanitized preflight report changed readiness")
    return sanitized


def _utc_text(value: datetime) -> str:
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ValueError("utc clock must return timezone-aware datetime values")
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _validated_tasks(
    value: tuple[BenchmarkTask, ...],
    *,
    config: RunConfig,
) -> tuple[BenchmarkTask, ...]:
    if not isinstance(value, tuple) or not value:
        raise ValueError("task loader must return a non-empty tuple")
    if not all(isinstance(task, BenchmarkTask) for task in value):
        raise ValueError("task loader must return BenchmarkTask records")
    ordered = tuple(sorted(value, key=lambda task: task.task_id))
    task_ids = tuple(task.task_id for task in ordered)
    if len(task_ids) != len(set(task_ids)):
        raise ValueError("route task roster contains duplicate task IDs")
    expected_count = config.expected_scored_tasks
    if expected_count is not None and len(ordered) != expected_count:
        raise ValueError(
            f"route task roster must contain {expected_count} tasks; found {len(ordered)}"
        )
    return ordered


__all__ = [
    "PreflightError",
    "PreparedRun",
    "RouteContractError",
    "RouteExecutionError",
    "RunLockError",
    "RunOutcome",
    "prepare_run",
    "run_experiment",
    "run_prepared",
]

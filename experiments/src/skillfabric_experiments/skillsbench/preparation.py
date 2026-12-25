from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from skillfabric_experiments.core.artifacts import atomic_write_json, file_sha256
from skillfabric_experiments.core.graph import GraphWorkspaceError, inspect_graph_workspace
from skillfabric_experiments.skillsbench.config import condition_spec
from skillfabric_experiments.skillsbench.models import (
    PreparedTrial,
    StageUsage,
    TaskPreparation,
    TaskPreparationKey,
    TrialContext,
    TrialKey,
    TrialRecord,
    sha256_text,
)
from skillfabric_experiments.skillsbench.skillfabric_method import PreparationStageError
from skillfabric_experiments.skillsbench.state import (
    _clear_interrupted_prepare_artifacts,
    _ensure_run_manifest,
    _preparation_attempt_payload,
    _prepare_slot_process_claim,
    _read_prepared,
    _read_task_preparation,
    _read_task_preparation_failure,
    _read_trial_record,
    _reject_interrupted_prepare_model_evidence,
    _sanitize_error,
    _selection_manifest,
    _StateStore,
    _strict_selected_ids_from_route,
    _summary,
    _task_preparation_attempt_payload,
    _TaskPreparationFailure,
    _validate_preparation_attempt_ledger,
    _validate_prepared,
    _validate_roster_slot_paths,
    _validated_roster,
    _validated_secret_values,
    _validated_selection_manifest,
    _validated_slot_root,
    _validated_task_preparation_root,
    _write_immutable_json,
)
from skillfabric_experiments.skillsbench.workspace import ResumeMismatchError, RunSpec

_TASK_PREPARATION_METHODS = frozenset({"skillfabric"})


def prepare_run(
    spec: RunSpec,
    tasks: Sequence[Any],
    *,
    method_factory: Callable[[], Any],
    secret_values: Sequence[str] = (),
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Prepare all task slots through route and Planner, preserving terminal failures."""

    with _router_workspace_prepare_lease(spec):
        return _prepare_run_with_lease(
            spec,
            tasks,
            method_factory=method_factory,
            secret_values=secret_values,
            progress_callback=progress_callback,
        )


def _prepare_run_with_lease(
    spec: RunSpec,
    tasks: Sequence[Any],
    *,
    method_factory: Callable[[], Any],
    secret_values: Sequence[str] = (),
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Execute preparation while the graph-scoped process lease is held."""

    roster = _validated_roster(tasks)
    _validate_prepare_router_workspace(spec)
    _ensure_run_manifest(spec, roster)
    _validate_roster_slot_paths(spec, roster)
    publication_secrets = _validated_secret_values(secret_values)
    selection_path = spec.run_root / "selection_manifest.json"
    if selection_path.exists() or selection_path.is_symlink():
        _validated_selection_manifest(spec, roster)
    if spec.method_id in _TASK_PREPARATION_METHODS:
        return _prepare_task_scoped_run(
            spec,
            roster,
            method_factory=method_factory,
            secret_values=publication_secrets,
            progress_callback=progress_callback,
        )
    state = _StateStore(
        spec,
        roster,
        stage="prepare",
        parallelism=spec.route_parallel,
        progress_callback=progress_callback,
    )
    slots = ((task, trial) for trial in spec.trial_slots for task in roster)
    first_error: BaseException | None = None
    with ThreadPoolExecutor(max_workers=spec.route_parallel) as pool:
        futures = {}

        def submit_next() -> bool:
            try:
                task, trial = next(slots)
            except StopIteration:
                return False
            state.update(task.task_id, trial, "preparing")
            future = pool.submit(
                _prepare_slot,
                spec,
                task,
                trial,
                method_factory,
                publication_secrets,
            )
            futures[future] = (task.task_id, trial)
            return True

        for _ in range(spec.route_parallel):
            if not submit_next():
                break
        while futures:
            done, _ = wait(tuple(futures), return_when=FIRST_COMPLETED)
            for future in done:
                task_id, trial = futures.pop(future)
                if future.cancelled():
                    continue
                try:
                    status = future.result()
                except BaseException as exc:  # noqa: BLE001 - settle owned futures first.
                    state.update(task_id, trial, "pending")
                    if first_error is None:
                        first_error = exc
                        for pending in tuple(futures):
                            if pending.cancel():
                                cancelled_task_id, cancelled_trial = futures.pop(pending)
                                state.update(cancelled_task_id, cancelled_trial, "pending")
                    continue
                state.update(task_id, trial, status)
            if first_error is None:
                while len(futures) < spec.route_parallel and submit_next():
                    pass
    if first_error is not None:
        state.finish(success=False)
        raise first_error

    try:
        selection = _selection_manifest(spec, roster)
        _validate_prepare_router_workspace(spec)
        _write_immutable_json(selection_path, selection)
        report = _summary(spec, roster)
        atomic_write_json(spec.run_root / "summary.json", report)
    except BaseException:
        state.finish(success=False)
        raise
    state.finish(success=True)
    return report


def _prepare_task_scoped_run(
    spec: RunSpec,
    roster: tuple[Any, ...],
    *,
    method_factory: Callable[[], Any],
    secret_values: Sequence[str],
    progress_callback: Callable[[dict[str, Any]], None] | None,
) -> dict[str, Any]:
    tracked = tuple((task.task_id, 1) for task in roster)
    state = _StateStore(
        spec,
        roster,
        stage="prepare",
        parallelism=spec.route_parallel,
        tracked_slots=tracked,
        requested_trials=(1,),
        progress_callback=progress_callback,
    )
    tasks = iter(roster)
    first_error: BaseException | None = None
    with ThreadPoolExecutor(max_workers=spec.route_parallel) as pool:
        futures = {}

        def submit_next() -> bool:
            try:
                task = next(tasks)
            except StopIteration:
                return False
            state.update(task.task_id, 1, "preparing")
            future = pool.submit(
                _prepare_task_once,
                spec,
                task,
                method_factory,
                secret_values,
            )
            futures[future] = task.task_id
            return True

        for _ in range(spec.route_parallel):
            if not submit_next():
                break
        while futures:
            done, _ = wait(tuple(futures), return_when=FIRST_COMPLETED)
            for future in done:
                task_id = futures.pop(future)
                if future.cancelled():
                    continue
                try:
                    status = future.result()
                except BaseException as exc:  # noqa: BLE001 - settle owned futures first.
                    state.update(task_id, 1, "pending")
                    if first_error is None:
                        first_error = exc
                        for pending in tuple(futures):
                            if pending.cancel():
                                cancelled_task_id = futures.pop(pending)
                                state.update(cancelled_task_id, 1, "pending")
                    continue
                for trial in spec.trial_slots:
                    state.update(task_id, trial, status)
            if first_error is None:
                while len(futures) < spec.route_parallel and submit_next():
                    pass
    if first_error is not None:
        state.finish(success=False)
        raise first_error

    try:
        selection = _selection_manifest(spec, roster)
        _validate_prepare_router_workspace(spec)
        _write_immutable_json(spec.run_root / "selection_manifest.json", selection)
        report = _summary(spec, roster)
        atomic_write_json(spec.run_root / "summary.json", report)
    except BaseException:
        state.finish(success=False)
        raise
    state.finish(success=True)
    return report


def _prepare_task_once(
    spec: RunSpec,
    task: Any,
    method_factory: Callable[[], Any],
    secret_values: Sequence[str],
) -> str:
    preparation_root = _validated_task_preparation_root(
        spec,
        task.task_id,
        create=True,
    )
    with _prepare_slot_process_claim(preparation_root):
        prepared_path = preparation_root / "prepared.json"
        failure_path = preparation_root / "preparation_failure.json"
        if (prepared_path.exists() or prepared_path.is_symlink()) and (
            failure_path.exists() or failure_path.is_symlink()
        ):
            raise ResumeMismatchError(
                f"task preparation has conflicting terminal artifacts: {task.task_id}"
            )
        if prepared_path.exists() or prepared_path.is_symlink():
            prepared = _read_task_preparation(prepared_path, spec=spec, task=task)
            _publish_preparation_references(spec, task, prepared, prepared_path)
            return "prepared"
        if failure_path.exists() or failure_path.is_symlink():
            failure = _read_task_preparation_failure(
                failure_path,
                spec=spec,
                task=task,
            )
            _publish_preparation_failure_references(
                spec,
                task,
                failure,
                failure_path,
            )
            return failure.status
        attempt_path = preparation_root / "preparation_attempt.json"
        if attempt_path.exists() or attempt_path.is_symlink():
            raise ResumeMismatchError(
                "interrupted task preparation contains possible model evidence; "
                "create a new run with lineage instead of retrying in place"
            )
        _reject_interrupted_prepare_model_evidence(preparation_root)
        _clear_interrupted_prepare_artifacts(preparation_root)

        context = TrialContext(
            run_id=spec.run_id,
            key=TrialKey(task.task_id, 1, spec.method_id),
            task_digest=task.digest,
            task_query=task.route_query,
            model=spec.model,
            reasoning_effort=spec.reasoning_effort,
            artifact_root=preparation_root,
            graph_build_id=spec.graph_build_id,
        )
        try:
            _validate_prepare_router_workspace(spec)
            method = method_factory()
            if getattr(method, "method_id", None) != spec.method_id:
                raise TypeError("method factory returned the wrong method")
            _write_immutable_json(
                attempt_path,
                _task_preparation_attempt_payload(spec, task),
            )
            try:
                prepared_trial = method.prepare_trial(context)
            finally:
                _validate_prepare_router_workspace(spec)
            _validate_task_preparation_source_trial(
                prepared_trial,
                spec=spec,
                task=task,
            )
            prepared = TaskPreparation.from_prepared_trial(prepared_trial)
            _write_immutable_json(prepared_path, prepared.to_dict())
            _publish_preparation_references(spec, task, prepared, prepared_path)
            return "prepared"
        except PreparationStageError as exc:
            if exc.telemetry_complete is True:
                try:
                    return _publish_task_preparation_failure(
                        spec,
                        task,
                        failure_path,
                        exc,
                        secret_values=secret_values,
                    )
                except Exception as publication_error:  # noqa: BLE001 - publication boundary.
                    _raise_task_preparation_interruption(
                        preparation_root,
                        spec,
                        task,
                        publication_error,
                        secret_values=secret_values,
                    )
            _raise_task_preparation_interruption(
                preparation_root,
                spec,
                task,
                exc,
                secret_values=secret_values,
            )
        except Exception as exc:  # noqa: BLE001 - shared preparation boundary.
            _raise_task_preparation_interruption(
                preparation_root,
                spec,
                task,
                exc,
                secret_values=secret_values,
            )


def _validate_task_preparation_source_trial(
    prepared: PreparedTrial,
    *,
    spec: RunSpec,
    task: Any,
) -> None:
    if (
        not isinstance(prepared, PreparedTrial)
        or prepared.key != TrialKey(task.task_id, 1, spec.method_id)
        or prepared.task_digest != task.digest
        or prepared.model != spec.model
        or prepared.reasoning_effort != spec.reasoning_effort
        or prepared.graph_build_id != spec.graph_build_id
        or prepared.planner_usage.attempts < 1
    ):
        raise ResumeMismatchError(f"task preparation identity mismatch: {task.task_id}")


def _publish_preparation_references(
    spec: RunSpec,
    task: Any,
    prepared: TaskPreparation,
    source_path: Path,
) -> None:
    source_relative = source_path.relative_to(spec.run_root).as_posix()
    source_sha256 = file_sha256(source_path)
    for trial in spec.trial_slots:
        slot_root = _validated_slot_root(
            spec,
            task.task_id,
            trial,
            create=True,
        )
        key = TrialKey(task.task_id, trial, spec.method_id)
        reference = {
            "schema_version": 1,
            "key": key.to_dict(),
            "source_path": source_relative,
            "source_sha256": source_sha256,
        }
        derived = PreparedTrial.create(
            key=key,
            task_digest=prepared.task_digest,
            model=prepared.model,
            reasoning_effort=prepared.reasoning_effort,
            graph_build_id=prepared.graph_build_id,
            selected_canonical_ids=prepared.selected_canonical_ids,
            method_prompt=prepared.method_prompt,
            route_usage=StageUsage(),
            planner_usage=StageUsage(),
            artifact_paths=("preparation_reference.json",),
        )
        _write_immutable_json(
            slot_root / "preparation_reference.json",
            reference,
        )
        _write_immutable_json(slot_root / "prepared.json", derived.to_dict())


def _publish_task_preparation_failure(
    spec: RunSpec,
    task: Any,
    failure_path: Path,
    exc: PreparationStageError,
    *,
    secret_values: Sequence[str],
) -> str:
    error = _sanitize_error(exc, secret_values=secret_values)
    payload = {
        "schema_version": 1,
        "key": TaskPreparationKey(task.task_id, spec.method_id).to_dict(),
        "stage": exc.stage,
        "error": error,
        "telemetry_complete": True,
        "route_usage": exc.route_usage.to_dict(),
        "planner_usage": exc.planner_usage.to_dict(),
        "artifact_paths": list(exc.artifact_paths),
    }
    _write_immutable_json(failure_path, payload)
    failure = _read_task_preparation_failure(
        failure_path,
        spec=spec,
        task=task,
    )
    _publish_preparation_failure_references(
        spec,
        task,
        failure,
        failure_path,
    )
    return failure.status


def _publish_preparation_failure_references(
    spec: RunSpec,
    task: Any,
    failure: _TaskPreparationFailure,
    source_path: Path,
) -> None:
    source_relative = source_path.relative_to(spec.run_root).as_posix()
    source_sha256 = file_sha256(source_path)
    for trial in spec.trial_slots:
        slot_root = _validated_slot_root(
            spec,
            task.task_id,
            trial,
            create=True,
        )
        key = TrialKey(task.task_id, trial, spec.method_id)
        reference = {
            "schema_version": 1,
            "key": key.to_dict(),
            "source_path": source_relative,
            "source_sha256": source_sha256,
        }
        record = TrialRecord(
            key=key,
            model=spec.model,
            reasoning_effort=spec.reasoning_effort,
            task_digest=task.digest,
            prompt_sha256=sha256_text(""),
            graph_build_id=spec.graph_build_id,
            status=failure.status,
            error=failure.error,
            selected_canonical_ids=failure.selected_canonical_ids,
            artifact_paths=("preparation_failure_reference.json",),
        )
        _write_immutable_json(
            slot_root / "preparation_failure_reference.json",
            reference,
        )
        _write_immutable_json(slot_root / "result.json", record.to_dict())


def _raise_task_preparation_interruption(
    preparation_root: Path,
    spec: RunSpec,
    task: Any,
    exc: BaseException,
    *,
    secret_values: Sequence[str],
) -> None:
    if isinstance(exc, PreparationStageError):
        stage = exc.stage
        telemetry_complete = exc.telemetry_complete is True
        route_usage = exc.route_usage
        planner_usage = exc.planner_usage
    else:
        stage = "unknown"
        telemetry_complete = False
        route_usage = StageUsage()
        planner_usage = StageUsage()
    error = _sanitize_error(exc, secret_values=secret_values)
    if isinstance(exc, PreparationStageError) and exc.telemetry_complete is not True:
        error = "preparation failed without complete token telemetry: " + error
    payload = {
        "schema_version": 1,
        "key": TaskPreparationKey(task.task_id, spec.method_id).to_dict(),
        "status": "interrupted",
        "stage": stage,
        "error": error,
        "telemetry_complete": telemetry_complete,
        "route_usage": route_usage.to_dict(),
        "planner_usage": planner_usage.to_dict(),
    }
    try:
        atomic_write_json(preparation_root / "preparation_interruption.json", payload)
    except Exception as record_error:  # noqa: BLE001 - preserve the primary failure.
        safe_record_error = _sanitize_error(
            record_error,
            secret_values=secret_values,
        )
        raise RuntimeError(
            f"task preparation interrupted: {error}; "
            f"interruption record failed: {safe_record_error}"
        ) from None
    raise RuntimeError(f"task preparation interrupted: {error}") from None


def _prepare_slot(
    spec: RunSpec,
    task: Any,
    trial: int,
    method_factory: Callable[[], Any],
    secret_values: Sequence[str],
) -> str:
    slot_root = _validated_slot_root(
        spec,
        task.task_id,
        trial,
        create=True,
    )
    with _prepare_slot_process_claim(slot_root):
        return _prepare_claimed_slot(
            spec,
            task,
            trial,
            method_factory,
            secret_values,
        )


def _prepare_claimed_slot(
    spec: RunSpec,
    task: Any,
    trial: int,
    method_factory: Callable[[], Any],
    secret_values: Sequence[str],
) -> str:
    key = TrialKey(task.task_id, trial, spec.method_id)
    slot_root = spec.run_root / key.trial_name / key.task_id
    prepared_path = slot_root / "prepared.json"
    result_path = slot_root / "result.json"
    if prepared_path.exists() or prepared_path.is_symlink():
        prepared = _read_prepared(prepared_path, spec=spec, task=task, trial=trial)
        if result_path.exists() or result_path.is_symlink():
            result = _read_trial_record(result_path, spec=spec, task=task, trial=trial)
            return result.status
        return "prepared"
    if result_path.exists() or result_path.is_symlink():
        result = _read_trial_record(result_path, spec=spec, task=task, trial=trial)
        if not result.is_terminal:
            raise ResumeMismatchError(
                f"slot has nonterminal result without prepared artifact: {key.trial_name}/{task.task_id}"
            )
        return result.status
    attempt_path = slot_root / "preparation_attempt.json"
    if attempt_path.exists() or attempt_path.is_symlink():
        _validate_preparation_attempt_ledger(spec, task, trial)
        raise ResumeMismatchError(
            "interrupted preparation contains possible model evidence; "
            "create a new run with lineage instead of retrying in place"
        )
    _reject_interrupted_prepare_model_evidence(slot_root)
    _clear_interrupted_prepare_artifacts(slot_root)

    context = TrialContext(
        run_id=spec.run_id,
        key=key,
        task_digest=task.digest,
        task_query=task.route_query,
        model=spec.model,
        reasoning_effort=spec.reasoning_effort,
        artifact_root=slot_root,
        graph_build_id=spec.graph_build_id,
    )
    try:
        _validate_prepare_router_workspace(spec)
        method = method_factory()
        if getattr(method, "method_id", None) != spec.method_id:
            raise TypeError("method factory returned the wrong method")
        _write_immutable_json(
            attempt_path,
            _preparation_attempt_payload(spec, task, key),
        )
        try:
            prepared = method.prepare_trial(context)
        finally:
            _validate_prepare_router_workspace(spec)
        _validate_prepared(prepared, spec=spec, task=task, trial=trial)
        _write_immutable_json(prepared_path, prepared.to_dict())
        return "prepared"
    except PreparationStageError as exc:
        if exc.telemetry_complete is True:
            try:
                return _publish_terminal_preparation_failure(
                    spec,
                    task,
                    key,
                    slot_root,
                    result_path,
                    exc,
                    secret_values=secret_values,
                )
            except Exception as publication_error:  # noqa: BLE001 - publication boundary.
                _raise_preparation_interruption(
                    slot_root,
                    key,
                    publication_error,
                    secret_values=secret_values,
                )
        _raise_preparation_interruption(
            slot_root,
            key,
            exc,
            secret_values=secret_values,
        )
    except Exception as exc:  # noqa: BLE001 - method adapter boundary.
        _raise_preparation_interruption(
            slot_root,
            key,
            exc,
            secret_values=secret_values,
        )


def _validate_prepare_router_workspace(spec: RunSpec) -> None:
    if not condition_spec(spec.method_id).requires_graph:
        return
    try:
        inspect_graph_workspace(
            spec.graph_workspace,
            expected_graph="G_SB",
            expected_build_id=spec.graph_build_id,
        )
    except GraphWorkspaceError as exc:
        raise ResumeMismatchError(f"graph workspace is not ready: {exc}") from exc


@contextmanager
def _router_workspace_prepare_lease(spec: RunSpec) -> Iterator[None]:
    _validate_prepare_router_workspace(spec)
    try:
        yield
    finally:
        _validate_prepare_router_workspace(spec)


def _publish_terminal_preparation_failure(
    spec: RunSpec,
    task: Any,
    key: TrialKey,
    slot_root: Path,
    result_path: Path,
    exc: PreparationStageError,
    *,
    secret_values: Sequence[str],
) -> str:
    status = "planning_failed" if exc.stage == "planning" else "route_failed"
    selected_ids = _strict_selected_ids_from_route(
        slot_root / "route" / "route.json",
        required=exc.stage == "planning",
    )
    error = _sanitize_error(exc, secret_values=secret_values)
    failure_artifacts = exc.artifact_paths
    record = TrialRecord(
        key=key,
        model=spec.model,
        reasoning_effort=spec.reasoning_effort,
        task_digest=task.digest,
        prompt_sha256=sha256_text(""),
        graph_build_id=spec.graph_build_id,
        status=status,
        error=error,
        selected_canonical_ids=selected_ids,
        artifact_paths=tuple(dict.fromkeys(("preparation_failure.json", *failure_artifacts))),
    )
    failure_payload = {
        "schema_version": 1,
        "key": key.to_dict(),
        "stage": exc.stage,
        "error": error,
        "telemetry_complete": True,
        "route_usage": exc.route_usage.to_dict(),
        "planner_usage": exc.planner_usage.to_dict(),
        "artifact_paths": list(failure_artifacts),
    }
    _write_immutable_json(
        slot_root / "preparation_failure.json",
        failure_payload,
    )
    _write_immutable_json(result_path, record.to_dict())
    return status


def _raise_preparation_interruption(
    slot_root: Path,
    key: TrialKey,
    exc: BaseException,
    *,
    secret_values: Sequence[str],
) -> None:
    if isinstance(exc, PreparationStageError):
        stage = exc.stage
        telemetry_complete = exc.telemetry_complete is True
        route_usage = exc.route_usage
        planner_usage = exc.planner_usage
    else:
        stage = "unknown"
        telemetry_complete = False
        route_usage = StageUsage()
        planner_usage = StageUsage()
    error = _sanitize_error(exc, secret_values=secret_values)
    if isinstance(exc, PreparationStageError) and exc.telemetry_complete is not True:
        error = "preparation failed without complete token telemetry: " + error
    payload = {
        "schema_version": 1,
        "key": key.to_dict(),
        "status": "interrupted",
        "stage": stage,
        "error": error,
        "telemetry_complete": telemetry_complete,
        "route_usage": route_usage.to_dict(),
        "planner_usage": planner_usage.to_dict(),
    }
    try:
        atomic_write_json(slot_root / "preparation_interruption.json", payload)
    except Exception as record_error:  # noqa: BLE001 - preserve the primary failure.
        safe_record_error = _sanitize_error(
            record_error,
            secret_values=secret_values,
        )
        raise RuntimeError(
            f"preparation interrupted: {error}; interruption record failed: {safe_record_error}"
        ) from None
    raise RuntimeError(f"preparation interrupted: {error}") from None

from __future__ import annotations

import fcntl
import json
import os
import re
import shutil
import stat
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, ClassVar

from skillfabric.router.models import RouteResult

from skillfabric_experiments.core.artifacts import (
    atomic_write_json,
    file_sha256,
    is_sha256_digest,
    json_bytes,
    write_immutable_bytes,
)
from skillfabric_experiments.core.runs import build_run_provenance
from skillfabric_experiments.skillsbench.config import RUN_MANIFEST_SCHEMA_VERSION, condition_spec
from skillfabric_experiments.skillsbench.identity import validate_canonical_id
from skillfabric_experiments.skillsbench.models import (
    PreparedTrial,
    StageUsage,
    TaskPreparation,
    TaskPreparationKey,
    TrialKey,
    TrialRecord,
    sha256_text,
)
from skillfabric_experiments.skillsbench.workspace import (
    ResumeMismatchError,
    RunSpec,
    load_run_spec,
)
from skillfabric_experiments.skillsbench.workspace import thaw_json_value as _thaw_json_value

_SAFE_ID = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._:-]*[A-Za-z0-9])?")
_SECRET_PATTERNS = (
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._~+/-]+"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b"),
)
_TASK_PREPARATION_METHODS = frozenset({"skillfabric"})


class SlotClaimUnavailable(RuntimeError):
    """Another process currently owns execution of this trial slot."""


@dataclass(frozen=True, slots=True)
class _TaskPreparationFailure:
    status: str
    stage: str
    error: str
    selected_canonical_ids: tuple[str, ...]
    route_usage: StageUsage
    planner_usage: StageUsage
    artifact_paths: tuple[str, ...]


@contextmanager
def _prepare_slot_process_claim(slot_root: Path) -> Iterator[None]:
    with _slot_claim(slot_root, lock_name=".prepare.lock", stage="prepare"):
        yield


@contextmanager
def _slot_process_claim(slot_root: Path) -> Iterator[None]:
    with _slot_claim(slot_root, lock_name=".execute.lock", stage="execution"):
        yield


@contextmanager
def _slot_claim(slot_root: Path, *, lock_name: str, stage: str) -> Iterator[None]:
    root = Path(os.path.abspath(Path(slot_root).expanduser()))
    if root.is_symlink() or not root.is_dir():
        raise ResumeMismatchError(f"{stage} slot root is invalid: {root}")
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW
    try:
        root_descriptor = os.open(root, directory_flags)
    except OSError as exc:
        raise ResumeMismatchError(f"cannot open {stage} slot root: {root}") from exc
    root_stat = os.fstat(root_descriptor)
    root_locked = False
    lock_descriptor: int | None = None
    lock_locked = False
    try:
        try:
            fcntl.flock(root_descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            root_locked = True
        except BlockingIOError as exc:
            raise SlotClaimUnavailable(f"{stage} slot is already claimed: {root}") from exc
        lock_flags = os.O_CREAT | os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW
        try:
            lock_descriptor = os.open(lock_name, lock_flags, 0o600, dir_fd=root_descriptor)
        except OSError as exc:
            raise ResumeMismatchError(
                f"cannot open {stage} slot claim: {root / lock_name}"
            ) from exc
        lock_stat = os.fstat(lock_descriptor)
        if not stat.S_ISREG(lock_stat.st_mode) or lock_stat.st_nlink != 1:
            raise ResumeMismatchError(f"{stage} slot claim path is invalid: {root / lock_name}")
        try:
            fcntl.flock(lock_descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            lock_locked = True
        except BlockingIOError as exc:
            raise SlotClaimUnavailable(f"{stage} slot is already claimed: {root}") from exc
        _validate_slot_claim_namespace(
            root,
            root_descriptor,
            root_stat,
            lock_name,
            lock_descriptor,
            lock_stat,
        )
        owner = json_bytes(
            {
                "schema_version": 1,
                "pid": os.getpid(),
                "acquired_at": _utc_now(),
            }
        )
        os.lseek(lock_descriptor, 0, os.SEEK_SET)
        os.ftruncate(lock_descriptor, 0)
        os.write(lock_descriptor, owner)
        os.fsync(lock_descriptor)
        try:
            yield
        finally:
            _validate_slot_claim_namespace(
                root,
                root_descriptor,
                root_stat,
                lock_name,
                lock_descriptor,
                lock_stat,
            )
    finally:
        if lock_descriptor is not None:
            try:
                if lock_locked:
                    fcntl.flock(lock_descriptor, fcntl.LOCK_UN)
            finally:
                os.close(lock_descriptor)
        try:
            if root_locked:
                fcntl.flock(root_descriptor, fcntl.LOCK_UN)
        finally:
            os.close(root_descriptor)


def _validate_slot_claim_namespace(
    root: Path,
    root_descriptor: int,
    root_stat: os.stat_result,
    lock_name: str,
    lock_descriptor: int,
    lock_stat: os.stat_result,
) -> None:
    try:
        named_root = os.stat(root, follow_symlinks=False)
        current_root = os.fstat(root_descriptor)
        named_lock = os.stat(lock_name, dir_fd=root_descriptor, follow_symlinks=False)
        current_lock = os.fstat(lock_descriptor)
    except OSError as exc:
        raise ResumeMismatchError("slot claim namespace identity changed") from exc
    if (
        not stat.S_ISDIR(named_root.st_mode)
        or not stat.S_ISDIR(current_root.st_mode)
        or (named_root.st_dev, named_root.st_ino) != (root_stat.st_dev, root_stat.st_ino)
        or (current_root.st_dev, current_root.st_ino) != (root_stat.st_dev, root_stat.st_ino)
        or not stat.S_ISREG(named_lock.st_mode)
        or not stat.S_ISREG(current_lock.st_mode)
        or named_lock.st_nlink != 1
        or current_lock.st_nlink != 1
        or (named_lock.st_dev, named_lock.st_ino) != (lock_stat.st_dev, lock_stat.st_ino)
        or (current_lock.st_dev, current_lock.st_ino) != (lock_stat.st_dev, lock_stat.st_ino)
    ):
        raise ResumeMismatchError("slot claim namespace identity changed")


def _strict_relative_path(value: str, label: str) -> PurePosixPath:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string")
    path = PurePosixPath(value)
    if (
        not value
        or path.is_absolute()
        or value != path.as_posix()
        or "\\" in value
        or "\x00" in value
        or any(part in {".", ".."} for part in path.parts)
    ):
        raise ValueError(f"{label} must be a normalized relative path")
    return path


def _native_artifact_path(root: Path, relative: PurePosixPath) -> Path:
    if root.is_symlink():
        raise ValueError("BenchFlow jobs root may not be a symlink")
    cursor = root
    for part in relative.parts:
        cursor /= part
        if cursor.is_symlink():
            raise ValueError("BenchFlow native artifact path contains a symlink")
    try:
        cursor.resolve().relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError("BenchFlow native artifact path escapes jobs root") from exc
    return cursor


def _clear_interrupted_directory(path: Path, label: str) -> None:
    if path.is_symlink():
        raise ResumeMismatchError(f"{label} may not be a symlink: {path}")
    if path.exists():
        if not path.is_dir():
            raise ResumeMismatchError(f"{label} must be a directory: {path}")
        shutil.rmtree(path)


def _clear_interrupted_prepare_artifacts(slot_root: Path) -> None:
    for path in slot_root.iterdir():
        if path.name == ".prepare.lock":
            continue
        if path.name == ".execute.lock":
            raise ResumeMismatchError(
                f"unprepared slot unexpectedly contains an execution claim: {slot_root}"
            )
        if path.is_symlink() or path.is_file():
            path.unlink()
        elif path.is_dir():
            shutil.rmtree(path)
        else:
            raise ResumeMismatchError(f"invalid interrupted prepare artifact: {path}")


def _preparation_attempt_payload(
    spec: RunSpec,
    task: Any,
    key: TrialKey,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "key": key.to_dict(),
        "model": spec.model,
        "reasoning_effort": spec.reasoning_effort,
        "task_digest": task.digest,
        "graph_build_id": spec.graph_build_id,
        "boundary": "prepare_trial_entered",
    }


def _validate_preparation_attempt_ledger(
    spec: RunSpec,
    task: Any,
    trial: int,
) -> None:
    key = TrialKey(task.task_id, trial, spec.method_id)
    path = spec.run_root / key.trial_name / key.task_id / "preparation_attempt.json"
    try:
        payload = _read_canonical_json(path, "preparation attempt ledger")
    except (OSError, TypeError, ValueError) as exc:
        raise ResumeMismatchError(f"preparation attempt ledger is invalid: {path}") from exc
    if payload != _preparation_attempt_payload(spec, task, key):
        raise ResumeMismatchError(f"preparation attempt ledger identity mismatch: {path}")


def _reject_interrupted_prepare_model_evidence(slot_root: Path) -> None:
    allowed = {".prepare.lock", "preparation_interruption.json"}
    evidence = sorted(path.name for path in slot_root.iterdir() if path.name not in allowed)
    if evidence:
        raise ResumeMismatchError(
            "interrupted preparation contains possible model evidence; "
            "create a new run with lineage instead of retrying in place"
        )


def _validate_roster_slot_paths(spec: RunSpec, tasks: tuple[Any, ...]) -> None:
    for task in tasks:
        for trial in spec.trial_slots:
            _validated_slot_root(
                spec,
                task.task_id,
                trial,
                create=False,
            )


def _validated_slot_root(
    spec: RunSpec,
    task_id: str,
    trial: int,
    *,
    create: bool,
) -> Path:
    root = spec.run_root
    trial_root = root / f"trial-{trial:02d}"
    slot_root = trial_root / task_id
    try:
        if root.is_symlink() or not root.is_dir():
            raise ResumeMismatchError(f"slot path chain has an invalid run root: {root}")
        resolved_root = root.resolve(strict=True)
        if resolved_root != root:
            raise ResumeMismatchError(f"slot path chain run root is indirect: {root}")

        if trial_root.is_symlink():
            raise ResumeMismatchError(f"slot path chain contains a symlink: {trial_root}")
        if not trial_root.exists():
            if not create:
                return slot_root
            trial_root.mkdir(mode=0o700, exist_ok=True)
        if trial_root.is_symlink() or not trial_root.is_dir():
            raise ResumeMismatchError(
                f"slot path chain has an invalid trial directory: {trial_root}"
            )
        resolved_trial = trial_root.resolve(strict=True)
        if resolved_trial.parent != resolved_root:
            raise ResumeMismatchError(
                f"slot path chain trial directory is outside the run root: {trial_root}"
            )

        if slot_root.is_symlink():
            raise ResumeMismatchError(f"slot path chain contains a symlink: {slot_root}")
        if not slot_root.exists():
            if not create:
                return slot_root
            slot_root.mkdir(mode=0o700, exist_ok=True)
        if slot_root.is_symlink() or not slot_root.is_dir():
            raise ResumeMismatchError(f"slot path chain has an invalid slot directory: {slot_root}")

        if root.is_symlink() or trial_root.is_symlink() or slot_root.is_symlink():
            raise ResumeMismatchError("slot path chain changed during validation")
        resolved_root = root.resolve(strict=True)
        resolved_trial = trial_root.resolve(strict=True)
        resolved_slot = slot_root.resolve(strict=True)
        if (
            resolved_root != root
            or resolved_trial.parent != resolved_root
            or resolved_slot.parent != resolved_trial
        ):
            raise ResumeMismatchError(
                f"slot path chain is not a direct run/trial/slot hierarchy: {slot_root}"
            )
    except ResumeMismatchError:
        raise
    except OSError as exc:
        raise ResumeMismatchError(f"slot path chain cannot be validated: {slot_root}") from exc
    return slot_root


def _validated_task_preparation_root(
    spec: RunSpec,
    task_id: str,
    *,
    create: bool,
) -> Path:
    root = spec.run_root
    preparations_root = root / "preparations"
    preparation_root = preparations_root / task_id
    try:
        if root.is_symlink() or not root.is_dir() or root.resolve(strict=True) != root:
            raise ResumeMismatchError(f"task preparation has an invalid run root: {root}")
        if preparations_root.is_symlink():
            raise ResumeMismatchError(
                f"task preparation namespace contains a symlink: {preparations_root}"
            )
        if not preparations_root.exists():
            if not create:
                return preparation_root
            preparations_root.mkdir(mode=0o700, exist_ok=True)
        if (
            preparations_root.is_symlink()
            or not preparations_root.is_dir()
            or preparations_root.resolve(strict=True).parent != root
        ):
            raise ResumeMismatchError(f"task preparation namespace is invalid: {preparations_root}")
        if preparation_root.is_symlink():
            raise ResumeMismatchError(
                f"task preparation path contains a symlink: {preparation_root}"
            )
        if not preparation_root.exists():
            if not create:
                return preparation_root
            preparation_root.mkdir(mode=0o700)
        if (
            preparation_root.is_symlink()
            or not preparation_root.is_dir()
            or preparation_root.resolve(strict=True).parent != preparations_root
        ):
            raise ResumeMismatchError(f"task preparation path is invalid: {preparation_root}")
    except ResumeMismatchError:
        raise
    except OSError as exc:
        raise ResumeMismatchError(
            f"task preparation path cannot be validated: {preparation_root}"
        ) from exc
    return preparation_root


def _task_preparation_attempt_payload(
    spec: RunSpec,
    task: Any,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "key": TaskPreparationKey(task.task_id, spec.method_id).to_dict(),
        "model": spec.model,
        "reasoning_effort": spec.reasoning_effort,
        "task_digest": task.digest,
        "graph_build_id": spec.graph_build_id,
        "boundary": "task_preparation_entered",
    }


def _ensure_run_manifest(spec: RunSpec, tasks: tuple[Any, ...]) -> None:
    spec.run_root.mkdir(parents=True, exist_ok=True)
    path = spec.run_root / "run_manifest.json"
    roster = [
        {"task_id": task.task_id, "digest": task.digest, "difficulty": task.difficulty}
        for task in tasks
    ]
    identity = spec.identity()
    if path.exists() or path.is_symlink():
        loaded = load_run_spec(spec.run_root)
        payload = _read_json(path, "run manifest")
        if loaded != spec or payload["tasks"] != roster:
            raise ResumeMismatchError(
                "run manifest identity differs; terminal reruns require a new run with lineage"
            )
        return
    payload = {
        "schema_version": RUN_MANIFEST_SCHEMA_VERSION,
        "created_at": _utc_now(),
        "identity": identity,
        "provenance": build_run_provenance(identity),
        "lineage": {"parent_run_id": spec.parent_run_id},
        "tasks": roster,
    }
    _write_immutable_json(path, payload)


def _selection_manifest(spec: RunSpec, tasks: tuple[Any, ...]) -> dict[str, Any]:
    _ensure_run_manifest(spec, tasks)
    run_manifest_sha256 = file_sha256(spec.run_root / "run_manifest.json")
    slots: list[dict[str, Any]] = []
    for task in tasks:
        for trial in spec.trial_slots:
            key = TrialKey(task.task_id, trial, spec.method_id)
            slot_root = spec.run_root / key.trial_name / key.task_id
            prepared_path = slot_root / "prepared.json"
            if prepared_path.is_file() and not prepared_path.is_symlink():
                prepared = _read_prepared(prepared_path, spec=spec, task=task, trial=trial)
                slots.append(
                    {
                        "task_id": task.task_id,
                        "trial": trial,
                        "method_id": spec.method_id,
                        "task_digest": task.digest,
                        "status": "prepared",
                        "selected_canonical_ids": list(prepared.selected_canonical_ids),
                        "method_prompt_sha256": prepared.prompt_sha256,
                        "prepared_path": prepared_path.relative_to(spec.run_root).as_posix(),
                        "prepared_sha256": file_sha256(prepared_path),
                        "result_sha256": None,
                        "preparation_failure_sha256": None,
                        "route_usage": prepared.route_usage.to_dict(),
                        "planner_usage": prepared.planner_usage.to_dict(),
                    }
                )
                continue
            result_path = slot_root / "result.json"
            record = _read_trial_record(
                result_path,
                spec=spec,
                task=task,
                trial=trial,
            )
            if record.status not in {"route_failed", "planning_failed"}:
                raise ResumeMismatchError(
                    f"selection has no prepared artifact for terminal status {record.status}"
                )
            if result_path.read_bytes() != json_bytes(record.to_dict()):
                raise ResumeMismatchError(
                    f"terminal preparation result is not canonical: {result_path}"
                )
            if spec.method_id in _TASK_PREPARATION_METHODS:
                failure_path = slot_root / "preparation_failure_reference.json"
                failure = _read_task_preparation_failure_reference(
                    spec,
                    task,
                    trial,
                    slot_root=slot_root,
                )
                route_usage = StageUsage()
                planner_usage = StageUsage()
                expected_record = _task_preparation_failure_record(
                    spec,
                    task,
                    key,
                    failure,
                )
            else:
                failure_path = slot_root / "preparation_failure.json"
                route_usage, planner_usage = _read_preparation_failure(
                    failure_path,
                    expected_key=key,
                    expected_status=record.status,
                    expected_error=record.error,
                )
                failure_payload = _read_canonical_json(
                    failure_path,
                    "preparation failure",
                )
                route_path = slot_root / "route" / "route.json"
                expected_record = TrialRecord(
                    key=key,
                    model=spec.model,
                    reasoning_effort=spec.reasoning_effort,
                    task_digest=task.digest,
                    prompt_sha256=sha256_text(""),
                    graph_build_id=spec.graph_build_id,
                    status=record.status,
                    error=failure_payload["error"],
                    selected_canonical_ids=_strict_selected_ids_from_route(
                        route_path,
                        required=record.status == "planning_failed",
                    ),
                    artifact_paths=tuple(
                        dict.fromkeys(
                            (
                                "preparation_failure.json",
                                *failure_payload["artifact_paths"],
                            )
                        )
                    ),
                )
            if record != expected_record:
                raise ResumeMismatchError(
                    f"terminal preparation result differs from failure evidence: {result_path}"
                )
            slots.append(
                {
                    "task_id": task.task_id,
                    "trial": trial,
                    "method_id": spec.method_id,
                    "task_digest": task.digest,
                    "status": record.status,
                    "selected_canonical_ids": list(record.selected_canonical_ids),
                    "method_prompt_sha256": None,
                    "prepared_path": None,
                    "prepared_sha256": None,
                    "result_sha256": file_sha256(result_path),
                    "preparation_failure_sha256": file_sha256(failure_path),
                    "route_usage": route_usage.to_dict(),
                    "planner_usage": planner_usage.to_dict(),
                }
            )
    manifest = {
        "schema_version": 1,
        "run_manifest_sha256": run_manifest_sha256,
        "run_id": spec.run_id,
        "method_id": spec.method_id,
        "condition": condition_spec(spec.method_id).to_dict(),
        "model": spec.model,
        "reasoning_effort": spec.reasoning_effort,
        "candidate_corpus_sha256": spec.candidate_corpus_sha256,
        "method_metadata": _thaw_json_value(spec.method_metadata),
        "graph_build_id": spec.graph_build_id,
        "benchmark_roster_sha256": spec.benchmark_roster_sha256,
        "embedding": (
            {
                "model_id": spec.embedding_model_id,
                "dimension": spec.embedding_dimension,
            }
            if spec.embedding_model_id is not None
            else None
        ),
        "slots": slots,
    }
    if spec.method_id in _TASK_PREPARATION_METHODS:
        preparations: list[dict[str, Any]] = []
        for task in tasks:
            preparation_root = spec.run_root / "preparations" / task.task_id
            prepared_path = preparation_root / "prepared.json"
            failure_path = preparation_root / "preparation_failure.json"
            if prepared_path.is_file() and not prepared_path.is_symlink():
                prepared = _read_task_preparation(prepared_path, spec=spec, task=task)
                preparations.append(
                    {
                        "task_id": task.task_id,
                        "method_id": spec.method_id,
                        "task_digest": task.digest,
                        "status": "prepared",
                        "selected_canonical_ids": list(prepared.selected_canonical_ids),
                        "method_prompt_sha256": prepared.prompt_sha256,
                        "prepared_path": prepared_path.relative_to(spec.run_root).as_posix(),
                        "prepared_sha256": file_sha256(prepared_path),
                        "preparation_failure_path": None,
                        "preparation_failure_sha256": None,
                        "route_usage": prepared.route_usage.to_dict(),
                        "planner_usage": prepared.planner_usage.to_dict(),
                    }
                )
                continue
            failure = _read_task_preparation_failure(
                failure_path,
                spec=spec,
                task=task,
            )
            preparations.append(
                {
                    "task_id": task.task_id,
                    "method_id": spec.method_id,
                    "task_digest": task.digest,
                    "status": failure.status,
                    "selected_canonical_ids": list(failure.selected_canonical_ids),
                    "method_prompt_sha256": None,
                    "prepared_path": None,
                    "prepared_sha256": None,
                    "preparation_failure_path": failure_path.relative_to(spec.run_root).as_posix(),
                    "preparation_failure_sha256": file_sha256(failure_path),
                    "route_usage": failure.route_usage.to_dict(),
                    "planner_usage": failure.planner_usage.to_dict(),
                }
            )
        manifest["schema_version"] = 2
        manifest["preparation_scope"] = "task"
        manifest["task_preparations"] = preparations
    return manifest


def _validated_selection_manifest(
    spec: RunSpec,
    tasks: tuple[Any, ...],
) -> dict[str, Any]:
    path = spec.run_root / "selection_manifest.json"
    try:
        actual = _read_canonical_json(path, "selection manifest")
        expected = _selection_manifest(spec, tasks)
        if actual != expected:
            raise ValueError("selection does not match current preparation evidence")
    except (OSError, TypeError, ValueError, ResumeMismatchError) as exc:
        raise ResumeMismatchError(
            "selection manifest is missing, partial, noncanonical, or inconsistent"
        ) from exc
    return actual


def _summary(spec: RunSpec, tasks: tuple[Any, ...]) -> dict[str, Any]:
    statuses: list[str] = []
    route_usage: list[StageUsage] = []
    planner_usage: list[StageUsage] = []
    execution_usage: list[StageUsage] = []
    if spec.method_id in _TASK_PREPARATION_METHODS:
        for task in tasks:
            preparation_root = spec.run_root / "preparations" / task.task_id
            prepared_path = preparation_root / "prepared.json"
            if prepared_path.is_file() and not prepared_path.is_symlink():
                prepared = _read_task_preparation(
                    prepared_path,
                    spec=spec,
                    task=task,
                )
                route_usage.append(prepared.route_usage)
                planner_usage.append(prepared.planner_usage)
            else:
                failure = _read_task_preparation_failure(
                    preparation_root / "preparation_failure.json",
                    spec=spec,
                    task=task,
                )
                route_usage.append(failure.route_usage)
                planner_usage.append(failure.planner_usage)
    for task in tasks:
        for trial in spec.trial_slots:
            slot_root = spec.run_root / f"trial-{trial:02d}" / task.task_id
            prepared_path = slot_root / "prepared.json"
            result_path = slot_root / "result.json"
            if result_path.is_file():
                record = _read_trial_record(
                    result_path,
                    spec=spec,
                    task=task,
                    trial=trial,
                )
                statuses.append(record.status)
                execution_usage.extend(item.usage for item in record.attempts)
                if spec.method_id not in _TASK_PREPARATION_METHODS and record.status in {
                    "route_failed",
                    "planning_failed",
                }:
                    route_failure_usage, planner_failure_usage = _read_preparation_failure(
                        slot_root / "preparation_failure.json",
                        expected_key=TrialKey(
                            task.task_id,
                            trial,
                            spec.method_id,
                        ),
                        expected_status=record.status,
                        expected_error=record.error,
                    )
                    route_usage.append(route_failure_usage)
                    planner_usage.append(planner_failure_usage)
            elif prepared_path.is_file():
                prepared = _read_prepared(prepared_path, spec=spec, task=task, trial=trial)
                statuses.append("prepared")
            else:
                statuses.append("pending")
            if prepared_path.is_file():
                prepared = _read_prepared(prepared_path, spec=spec, task=task, trial=trial)
                route_usage.append(prepared.route_usage)
                planner_usage.append(prepared.planner_usage)
    return {
        "schema_version": 1,
        "run_id": spec.run_id,
        "model": spec.model,
        "reasoning_effort": spec.reasoning_effort,
        "tasks": len(tasks),
        "trials_per_task": len(spec.trial_slots),
        "slots": dict(sorted(Counter(statuses).items())),
        "usage": {
            "route": StageUsage.combine(route_usage).to_dict(),
            "planning": StageUsage.combine(planner_usage).to_dict(),
            "execution": StageUsage.combine(execution_usage).to_dict(),
        },
    }


def _execution_progress_details(record: TrialRecord) -> dict[str, Any]:
    usage = StageUsage.combine(tuple(attempt.usage for attempt in record.attempts))
    return {
        "reward": record.reward,
        "score": record.reward if record.reward is not None else 0.0,
        "attempts": len(record.attempts),
        "cost_usd": usage.cost_usd,
    }


class _StateStore:
    _NONTERMINAL: ClassVar[Mapping[str, frozenset[str]]] = {
        "prepare": frozenset({"pending", "preparing"}),
        "execute": frozenset({"pending", "prepared", "awaiting_materialization", "executing"}),
    }
    _ACTIVE: ClassVar[Mapping[str, str]] = {
        "prepare": "preparing",
        "execute": "executing",
    }

    def __init__(
        self,
        spec: RunSpec,
        tasks: tuple[Any, ...],
        *,
        stage: str | None = None,
        parallelism: int | None = None,
        tracked_slots: Sequence[tuple[str, int]] | None = None,
        requested_trials: Sequence[int] | None = None,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.spec = spec
        self.path = spec.run_root / "run_state.json"
        self.lock = threading.Lock()
        self.stage = stage
        self.parallelism = parallelism
        self.progress_callback = progress_callback
        self.started_at = time.monotonic()
        self.slot_started_at: dict[str, float] = {}
        self.observed_scores: dict[str, float] = {}
        self.observed_costs: dict[str, float] = {}
        slots: dict[str, dict[str, Any]] = {}
        for task in tasks:
            for trial in spec.trial_slots:
                key = f"trial-{trial:02d}/{task.task_id}"
                slots[key] = {"status": _current_status(spec, task, trial)}
        if tracked_slots is None:
            self.tracked_keys = frozenset(slots)
        else:
            self.tracked_keys = frozenset(
                f"trial-{trial:02d}/{task_id}" for task_id, trial in tracked_slots
            )
            if not self.tracked_keys or not self.tracked_keys.issubset(slots):
                raise ValueError("progress tracker slots must belong to the run roster")
        self.requested_trials = tuple(
            spec.trial_slots if requested_trials is None else requested_trials
        )
        if stage == "execute":
            self._load_existing_execution_observations(tasks)
        self.payload: dict[str, Any] = {
            "schema_version": 2 if stage is not None else 1,
            "run_id": spec.run_id,
            "updated_at": _utc_now(),
            "slots": slots,
        }
        self.initial_completed = self._progress_snapshot()["completed_slots"]
        if stage is not None:
            self.payload["stage"] = stage
            self.payload["progress"] = self._progress_snapshot()
        atomic_write_json(self.path, self.payload)
        if stage is not None:
            self._publish_event("stage_started")

    def update(
        self,
        task_id: str,
        trial: int,
        status: str,
        *,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        key = f"trial-{trial:02d}/{task_id}"
        with self.lock:
            active_status = self._ACTIVE.get(self.stage or "")
            if status == active_status:
                self.slot_started_at[key] = time.monotonic()
            self.payload["slots"][key] = {"status": status}
            self.payload["updated_at"] = _utc_now()
            if details is not None:
                self._observe_details(key, details)
            progress = self._progress_snapshot()
            if self.stage is not None:
                self.payload["progress"] = progress
            atomic_write_json(self.path, self.payload)
            event: dict[str, Any] = {
                "timestamp": self.payload["updated_at"],
                "event": "slot_state",
                "slot": key,
                "task_id": task_id,
                "trial": trial,
                "status": status,
            }
            if self.stage is not None:
                event.update(self._event_context(progress))
                started_at = self.slot_started_at.get(key)
                if started_at is not None and status != active_status:
                    event["slot_elapsed_seconds"] = round(
                        max(0.0, time.monotonic() - started_at),
                        3,
                    )
                    self.slot_started_at.pop(key, None)
            if details is not None:
                event.update(details)
            self._record_event(event)

    def finish(self, *, success: bool) -> None:
        if self.stage is None:
            return
        with self.lock:
            self.payload["updated_at"] = _utc_now()
            progress = self._progress_snapshot()
            self.payload["progress"] = progress
            atomic_write_json(self.path, self.payload)
            self._publish_event("stage_completed" if success else "stage_failed", progress)

    def _load_existing_execution_observations(self, tasks: tuple[Any, ...]) -> None:
        for task in tasks:
            for trial in self.spec.trial_slots:
                key = f"trial-{trial:02d}/{task.task_id}"
                if key not in self.tracked_keys:
                    continue
                result_path = (
                    self.spec.run_root / f"trial-{trial:02d}" / task.task_id / "result.json"
                )
                if result_path.is_symlink() or not result_path.is_file():
                    continue
                record = _read_trial_record(
                    result_path,
                    spec=self.spec,
                    task=task,
                    trial=trial,
                )
                self._observe_details(key, _execution_progress_details(record))

    def _observe_details(self, key: str, details: Mapping[str, Any]) -> None:
        score = details.get("score")
        if isinstance(score, (int, float)) and not isinstance(score, bool):
            self.observed_scores[key] = float(score)
        cost = details.get("cost_usd")
        if isinstance(cost, (int, float)) and not isinstance(cost, bool):
            self.observed_costs[key] = float(cost)

    def _progress_snapshot(self) -> dict[str, Any]:
        counts = Counter(self.payload["slots"][key]["status"] for key in self.tracked_keys)
        total = len(self.tracked_keys)
        nonterminal = self._NONTERMINAL.get(self.stage or "", frozenset({"pending"}))
        active_status = self._ACTIVE.get(self.stage or "")
        completed = total - sum(counts[status] for status in nonterminal)
        active = counts[active_status] if active_status is not None else 0
        elapsed = max(0.0, time.monotonic() - self.started_at)
        completed_now = max(0, completed - getattr(self, "initial_completed", completed))
        rate_per_second = completed_now / elapsed if completed_now and elapsed > 0 else None
        remaining = total - completed
        observed_scores = tuple(self.observed_scores.values())
        observed_costs = tuple(self.observed_costs.values())
        return {
            "total_slots": total,
            "completed_slots": completed,
            "active_slots": active,
            "pending_slots": max(0, remaining - active),
            "status_counts": dict(sorted(counts.items())),
            "elapsed_seconds": round(elapsed, 3),
            "throughput_slots_per_minute": (
                round(rate_per_second * 60.0, 3) if rate_per_second is not None else None
            ),
            "eta_seconds": (
                round(remaining / rate_per_second, 3)
                if rate_per_second is not None and remaining
                else 0.0
                if remaining == 0
                else None
            ),
            "observed_score_count": len(observed_scores),
            "observed_score_mean": (
                sum(observed_scores) / len(observed_scores) if observed_scores else None
            ),
            "observed_cost_usd": sum(observed_costs) if observed_costs else None,
        }

    def _event_context(self, progress: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "run_id": self.spec.run_id,
            "method_id": self.spec.method_id,
            "model": self.spec.model,
            "parallelism": self.parallelism,
            "requested_trials": list(self.requested_trials),
            **progress,
        }

    def _publish_event(
        self,
        event_name: str,
        progress: Mapping[str, Any] | None = None,
    ) -> None:
        snapshot = self._progress_snapshot() if progress is None else dict(progress)
        event = {
            "timestamp": self.payload["updated_at"],
            "event": event_name,
            **self._event_context(snapshot),
        }
        self._record_event(event)

    def _record_event(self, event: Mapping[str, Any]) -> None:
        _append_jsonl(self.spec.run_root / "events.jsonl", event)
        if self.progress_callback is None:
            return
        try:
            self.progress_callback(dict(event))
        except Exception:  # noqa: BLE001 - observability must not change trial outcomes.
            return


def _write_state_summary(
    spec: RunSpec,
    tasks: tuple[Any, ...],
    state: _StateStore,
) -> None:
    report = _summary(spec, tasks)
    report["slots"] = dict(
        sorted(Counter(item["status"] for item in state.payload["slots"].values()).items())
    )
    atomic_write_json(spec.run_root / "summary.json", report)


def _current_status(spec: RunSpec, task: Any, trial: int) -> str:
    root = spec.run_root / f"trial-{trial:02d}" / task.task_id
    result = root / "result.json"
    if result.is_file() and not result.is_symlink():
        return _read_trial_record(result, spec=spec, task=task, trial=trial).status
    prepared = root / "prepared.json"
    if prepared.is_file() and not prepared.is_symlink():
        _read_prepared(prepared, spec=spec, task=task, trial=trial)
        return "prepared"
    return "pending"


def _read_task_preparation(
    path: Path,
    *,
    spec: RunSpec,
    task: Any,
) -> TaskPreparation:
    preparation_root = _validated_task_preparation_root(
        spec,
        task.task_id,
        create=False,
    )
    if path != preparation_root / "prepared.json" or path.is_symlink() or not path.is_file():
        raise ResumeMismatchError(f"task preparation artifact is invalid: {path}")
    try:
        _validate_task_preparation_attempt(spec, task, preparation_root)
        prepared = TaskPreparation.from_dict(_read_json(path, "task preparation"))
        if (
            prepared.key != TaskPreparationKey(task.task_id, spec.method_id)
            or prepared.task_digest != task.digest
            or prepared.model != spec.model
            or prepared.reasoning_effort != spec.reasoning_effort
            or prepared.graph_build_id != spec.graph_build_id
            or prepared.planner_usage.attempts < 1
            or path.read_bytes() != json_bytes(prepared.to_dict())
        ):
            raise ValueError("task preparation identity mismatch")
    except (OSError, TypeError, ValueError) as exc:
        raise ResumeMismatchError(f"task preparation does not match run identity: {path}") from exc
    return prepared


def _validate_task_preparation_attempt(
    spec: RunSpec,
    task: Any,
    preparation_root: Path,
) -> None:
    attempt_path = preparation_root / "preparation_attempt.json"
    if _read_canonical_json(
        attempt_path,
        "task preparation attempt",
    ) != _task_preparation_attempt_payload(spec, task):
        raise ValueError("task preparation attempt identity mismatch")


def _read_task_preparation_failure(
    path: Path,
    *,
    spec: RunSpec,
    task: Any,
) -> _TaskPreparationFailure:
    preparation_root = _validated_task_preparation_root(
        spec,
        task.task_id,
        create=False,
    )
    if (
        path != preparation_root / "preparation_failure.json"
        or path.is_symlink()
        or not path.is_file()
    ):
        raise ResumeMismatchError(f"task preparation failure artifact is invalid: {path}")
    try:
        _validate_task_preparation_attempt(spec, task, preparation_root)
        payload = _read_json(path, "task preparation failure")
        if (
            set(payload)
            != {
                "schema_version",
                "key",
                "stage",
                "error",
                "telemetry_complete",
                "route_usage",
                "planner_usage",
                "artifact_paths",
            }
            or payload["schema_version"] != 1
        ):
            raise ValueError("task preparation failure must use canonical fields")
        key = TaskPreparationKey.from_dict(payload["key"])
        stage = payload["stage"]
        error = payload["error"]
        if (
            key != TaskPreparationKey(task.task_id, spec.method_id)
            or stage not in {"route", "planning"}
            or not isinstance(error, str)
            or not error.strip()
            or payload["telemetry_complete"] is not True
        ):
            raise ValueError("task preparation failure identity is invalid")
        artifact_paths = payload["artifact_paths"]
        if not isinstance(artifact_paths, list):
            raise ValueError("task preparation failure artifact_paths must be a list")
        for artifact_path in artifact_paths:
            _strict_relative_path(
                artifact_path,
                "task preparation failure artifact path",
            )
        route_usage = StageUsage.from_dict(payload["route_usage"])
        planner_usage = StageUsage.from_dict(payload["planner_usage"])
        selected_ids = _strict_selected_ids_from_route(
            preparation_root / "route" / "route.json",
            required=stage == "planning",
        )
        if path.read_bytes() != json_bytes(payload):
            raise ValueError("task preparation failure must use canonical JSON bytes")
    except (OSError, TypeError, ValueError) as exc:
        raise ResumeMismatchError(
            f"task preparation failure does not match run identity: {path}"
        ) from exc
    return _TaskPreparationFailure(
        status="planning_failed" if stage == "planning" else "route_failed",
        stage=stage,
        error=error,
        selected_canonical_ids=selected_ids,
        route_usage=route_usage,
        planner_usage=planner_usage,
        artifact_paths=tuple(artifact_paths),
    )


def _read_preparation_reference(
    spec: RunSpec,
    task: Any,
    trial: int,
    *,
    slot_root: Path,
) -> TaskPreparation:
    key = TrialKey(task.task_id, trial, spec.method_id)
    source_path = spec.run_root / "preparations" / task.task_id / "prepared.json"
    reference_path = slot_root / "preparation_reference.json"
    try:
        expected = {
            "schema_version": 1,
            "key": key.to_dict(),
            "source_path": source_path.relative_to(spec.run_root).as_posix(),
            "source_sha256": file_sha256(source_path),
        }
        reference = _read_canonical_json(reference_path, "preparation reference")
        if reference != expected:
            raise ValueError("preparation reference differs from its task-level source")
    except (OSError, TypeError, ValueError, ResumeMismatchError) as exc:
        raise ResumeMismatchError(
            f"preparation reference is invalid: trial-{trial:02d}/{task.task_id}"
        ) from exc
    return _read_task_preparation(source_path, spec=spec, task=task)


def _read_task_preparation_failure_reference(
    spec: RunSpec,
    task: Any,
    trial: int,
    *,
    slot_root: Path,
) -> _TaskPreparationFailure:
    key = TrialKey(task.task_id, trial, spec.method_id)
    source_path = spec.run_root / "preparations" / task.task_id / "preparation_failure.json"
    reference_path = slot_root / "preparation_failure_reference.json"
    try:
        expected = {
            "schema_version": 1,
            "key": key.to_dict(),
            "source_path": source_path.relative_to(spec.run_root).as_posix(),
            "source_sha256": file_sha256(source_path),
        }
        reference = _read_canonical_json(
            reference_path,
            "task preparation failure reference",
        )
        if reference != expected:
            raise ValueError(
                "task preparation failure reference differs from its task-level source"
            )
    except (OSError, TypeError, ValueError, ResumeMismatchError) as exc:
        raise ResumeMismatchError(
            f"task preparation failure reference is invalid: trial-{trial:02d}/{task.task_id}"
        ) from exc
    return _read_task_preparation_failure(source_path, spec=spec, task=task)


def _task_preparation_failure_record(
    spec: RunSpec,
    task: Any,
    key: TrialKey,
    failure: _TaskPreparationFailure,
) -> TrialRecord:
    return TrialRecord(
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


def _read_prepared(path: Path, *, spec: RunSpec, task: Any, trial: int) -> PreparedTrial:
    if spec.method_id not in _TASK_PREPARATION_METHODS:
        _validate_preparation_attempt_ledger(spec, task, trial)
    if path.is_symlink() or not path.is_file():
        raise ResumeMismatchError(f"prepared slot artifact is invalid: {path}")
    try:
        prepared = PreparedTrial.from_dict(_read_json(path, "prepared slot"))
        _validate_prepared(prepared, spec=spec, task=task, trial=trial)
        if path.read_bytes() != json_bytes(prepared.to_dict()):
            raise ValueError("prepared slot must use canonical JSON bytes")
    except (ValueError, OSError) as exc:
        raise ResumeMismatchError(f"prepared slot does not match run identity: {path}") from exc
    return prepared


def _validate_prepared(prepared: PreparedTrial, *, spec: RunSpec, task: Any, trial: int) -> None:
    expected_key = TrialKey(task.task_id, trial, spec.method_id)
    if spec.method_id in _TASK_PREPARATION_METHODS:
        source = _read_preparation_reference(
            spec,
            task,
            trial,
            slot_root=spec.run_root / expected_key.trial_name / task.task_id,
        )
        if (
            prepared.key != expected_key
            or prepared.task_digest != source.task_digest
            or prepared.model != source.model
            or prepared.reasoning_effort != source.reasoning_effort
            or prepared.graph_build_id != source.graph_build_id
            or prepared.selected_canonical_ids != source.selected_canonical_ids
            or prepared.method_prompt != source.method_prompt
            or prepared.prompt_sha256 != source.prompt_sha256
            or prepared.route_usage != StageUsage()
            or prepared.planner_usage != StageUsage()
            or prepared.artifact_paths != ("preparation_reference.json",)
        ):
            raise ResumeMismatchError(
                f"prepared slot identity mismatch: trial-{trial:02d}/{task.task_id}"
            )
        return
    expected_planner_attempts = 1 if condition_spec(spec.method_id).uses_planner else 0
    if (
        prepared.key != expected_key
        or prepared.task_digest != task.digest
        or prepared.model != spec.model
        or prepared.reasoning_effort != spec.reasoning_effort
        or prepared.graph_build_id != spec.graph_build_id
        or prepared.planner_usage.attempts != expected_planner_attempts
    ):
        raise ResumeMismatchError(
            f"prepared slot identity mismatch: trial-{trial:02d}/{task.task_id}"
        )


def _read_preparation_failure(
    path: Path,
    *,
    expected_key: TrialKey,
    expected_status: str,
    expected_error: str | None,
) -> tuple[StageUsage, StageUsage]:
    try:
        payload = _read_json(path, "preparation failure")
        if (
            set(payload)
            != {
                "schema_version",
                "key",
                "stage",
                "error",
                "telemetry_complete",
                "route_usage",
                "planner_usage",
                "artifact_paths",
            }
            or payload["schema_version"] != 1
        ):
            raise ValueError("preparation failure must use canonical fields")
        key = TrialKey.from_dict(payload["key"])
        expected_stage = "planning" if expected_status == "planning_failed" else "route"
        if (
            key != expected_key
            or payload["stage"] != expected_stage
            or payload["error"] != expected_error
            or payload["telemetry_complete"] is not True
        ):
            raise ValueError("preparation failure identity does not match terminal result")
        artifact_paths = payload["artifact_paths"]
        if not isinstance(artifact_paths, list):
            raise ValueError("preparation failure artifact_paths must be a list")
        for artifact_path in artifact_paths:
            _strict_relative_path(artifact_path, "preparation failure artifact path")
        route_usage = StageUsage.from_dict(payload["route_usage"])
        planner_usage = StageUsage.from_dict(payload["planner_usage"])
        if path.read_bytes() != json_bytes(payload):
            raise ValueError("preparation failure must use canonical JSON bytes")
    except (OSError, TypeError, ValueError) as exc:
        raise ResumeMismatchError(f"preparation failure is invalid: {path}") from exc
    return route_usage, planner_usage


def _read_trial_record(path: Path, *, spec: RunSpec, task: Any, trial: int) -> TrialRecord:
    if spec.method_id not in _TASK_PREPARATION_METHODS:
        _validate_preparation_attempt_ledger(spec, task, trial)
    if path.is_symlink() or not path.is_file():
        raise ResumeMismatchError(f"trial result is missing or invalid: {path}")
    try:
        record = TrialRecord.from_dict(_read_json(path, "trial result"))
    except ValueError as exc:
        raise ResumeMismatchError(f"trial result is invalid: {path}") from exc
    if (
        record.key != TrialKey(task.task_id, trial, spec.method_id)
        or record.model != spec.model
        or record.reasoning_effort != spec.reasoning_effort
        or record.task_digest != task.digest
        or record.graph_build_id != spec.graph_build_id
    ):
        raise ResumeMismatchError(f"trial result identity mismatch: {path}")
    if record.status == "completed" and (
        not record.attempts or record.attempts[-1].status != "completed"
    ):
        raise ResumeMismatchError(f"completed trial has no successful final attempt: {path}")
    if spec.method_id in _TASK_PREPARATION_METHODS and record.status in {
        "route_failed",
        "planning_failed",
    }:
        failure = _read_task_preparation_failure_reference(
            spec,
            task,
            trial,
            slot_root=path.parent,
        )
        expected = _task_preparation_failure_record(
            spec,
            task,
            TrialKey(task.task_id, trial, spec.method_id),
            failure,
        )
        if record != expected:
            raise ResumeMismatchError(
                f"task preparation result differs from source failure: {path}"
            )
    final_prompt_path = path.parent / "final_prompt.md"
    expects_final_prompt = record.status in {"completed", "verifier_failed"} or bool(
        record.attempts
    )
    if final_prompt_path.exists() or final_prompt_path.is_symlink() or expects_final_prompt:
        if final_prompt_path.is_symlink() or not final_prompt_path.is_file():
            raise ResumeMismatchError(f"final prompt is missing or invalid: {path}")
        actual_prompt_sha256 = file_sha256(final_prompt_path)
        if actual_prompt_sha256 != record.prompt_sha256:
            raise ResumeMismatchError(f"final prompt digest mismatch: {path}")
    return record


def _validated_roster(tasks: Sequence[Any]) -> tuple[Any, ...]:
    if isinstance(tasks, (str, bytes)) or not isinstance(tasks, Sequence) or not tasks:
        raise ValueError("task roster must be a non-empty sequence")
    by_id: dict[str, Any] = {}
    for task in tasks:
        task_id = getattr(task, "task_id", None)
        digest = getattr(task, "digest", None)
        difficulty = getattr(task, "difficulty", None)
        query = getattr(task, "route_query", None)
        if not isinstance(task_id, str) or _SAFE_ID.fullmatch(task_id) is None:
            raise ValueError("task_id must be a safe identifier")
        if task_id in by_id:
            raise ValueError(f"duplicate task ID: {task_id}")
        if not is_sha256_digest(digest):
            raise ValueError(f"task digest is invalid: {task_id}")
        if difficulty not in {"easy", "medium", "hard"}:
            raise ValueError(f"task difficulty is invalid: {task_id}")
        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"task route query is invalid: {task_id}")
        by_id[task_id] = task
    return tuple(by_id[task_id] for task_id in sorted(by_id))


def _strict_selected_ids_from_route(
    path: Path,
    *,
    required: bool,
) -> tuple[str, ...]:
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError(f"route evidence may not use symlinks: {path}")
    if not path.exists():
        if required:
            raise ValueError(f"planning failure route evidence is missing: {path}")
        return ()
    if not path.is_file():
        raise ValueError(f"route evidence is not a regular file: {path}")
    try:
        encoded = path.read_bytes()
        payload = json.loads(encoded.decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("route evidence must be a JSON object")
        route = RouteResult.from_dict(payload)
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
        raise ValueError(f"route evidence is malformed: {path}") from exc
    canonical = (json.dumps(route.to_dict(), ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    if encoded != canonical:
        raise ValueError(f"route evidence is not canonical JSON: {path}")
    selected_ids = tuple(route.selected_skill_ids)
    if len(selected_ids) > PreparedTrial.MAX_SELECTED:
        raise ValueError(f"route selects more than {PreparedTrial.MAX_SELECTED} canonical skills")
    if len(set(selected_ids)) != len(selected_ids):
        raise ValueError("route contains duplicate selected canonical skill IDs")
    return tuple(
        validate_canonical_id(
            skill_id,
            label="route selected canonical Skill ID",
        )
        for skill_id in selected_ids
    )


def _validated_secret_values(values: Sequence[str]) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError("secret_values must be a sequence of strings")
    if any(not isinstance(value, str) for value in values):
        raise TypeError("secret_values must contain only strings")
    return tuple(value for value in values if value)


def _sanitize_error(
    exc: BaseException,
    *,
    secret_values: Sequence[str] = (),
) -> str:
    message = f"{type(exc).__name__}: {exc!s}"
    return _sanitize_message(message, secret_values=secret_values)


def _sanitize_optional_message(
    message: str | None,
    *,
    secret_values: Sequence[str],
) -> str | None:
    if message is None:
        return None
    return _sanitize_message(message, secret_values=secret_values)


def _sanitize_message(
    message: str,
    *,
    secret_values: Sequence[str],
) -> str:
    sanitized = " ".join(message.split())
    secrets = sorted(
        {value for value in secret_values if isinstance(value, str) and value},
        key=len,
        reverse=True,
    )
    for secret in secrets:
        sanitized = sanitized.replace(secret, "[REDACTED]")
    for pattern in _SECRET_PATTERNS:
        sanitized = pattern.sub("[REDACTED]", sanitized)
    return sanitized[-2000:].strip()


def _read_json(path: Path, label: str) -> dict[str, Any]:
    if path.is_symlink():
        raise ValueError(f"{label} may not be a symlink: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read {label}: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must be a JSON object")
    return payload


def _read_canonical_json(path: Path, label: str) -> dict[str, Any]:
    payload = _read_json(path, label)
    if path.read_bytes() != json_bytes(payload):
        raise ValueError(f"{label} is not canonical JSON: {path}")
    return payload


def _write_immutable_json(path: Path, payload: dict[str, Any]) -> None:
    encoded = json_bytes(payload)
    _write_immutable_bytes(path, encoded)


def _write_immutable_bytes(path: Path, encoded: bytes) -> None:
    try:
        write_immutable_bytes(path, encoded)
    except (FileExistsError, ValueError) as exc:
        raise ResumeMismatchError(f"immutable artifact differs: {path}") from exc


def _append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()

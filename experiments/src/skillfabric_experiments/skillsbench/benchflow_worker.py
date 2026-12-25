"""Isolated one-slot BenchFlow worker with no implicit dotenv loading."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any

from skillfabric_experiments.core.artifacts import atomic_write_json, json_bytes
from skillfabric_experiments.skillsbench.benchflow import (
    BenchflowRequest,
    NativeBenchflowResult,
    build_agent_env,
    configure_benchflow_codex,
    evaluation_config_kwargs,
    parse_native_result,
    retry_config_kwargs,
    validate_native_result_timestamps,
)
from skillfabric_experiments.skillsbench.benchmark import task_directory_digest
from skillfabric_experiments.skillsbench.environment_repairs import apply_environment_repair
from skillfabric_experiments.skillsbench.models import StageUsage

EvaluationBackend = Callable[..., str]
CommandRunner = Callable[..., subprocess.CompletedProcess[str]]
_BENCHFLOW_JOB_METADATA = frozenset(
    {"adp.jsonl", "learner_store.json", "summary.json", "verifiers.jsonl"}
)
_BENCHFLOW_OWNED_LABEL = "benchflow.owned=true"
_COMPOSE_PROJECT_LABEL = "com.docker.compose.project"
logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class WorkerOutcome:
    final_rollout_name: str
    final_result_path: str
    final_config_path: str
    all_result_paths: tuple[str, ...]
    result: NativeBenchflowResult

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "final_rollout_name": self.final_rollout_name,
            "final_result_path": self.final_result_path,
            "final_config_path": self.final_config_path,
            "all_result_paths": list(self.all_result_paths),
            "result": {
                "status": self.result.status,
                "reward": self.result.reward,
                "error": self.result.error,
                "verifier_error": self.result.verifier_error,
                "usage": self.result.usage.to_dict(),
                "rollout_name": self.result.rollout_name,
            },
        }

    @classmethod
    def from_dict(cls, payload: Any) -> WorkerOutcome:
        fields = {
            "schema_version",
            "final_rollout_name",
            "final_result_path",
            "final_config_path",
            "all_result_paths",
            "result",
        }
        if not isinstance(payload, dict) or set(payload) != fields:
            raise ValueError("WorkerOutcome must use canonical fields")
        if type(payload["schema_version"]) is not int or payload["schema_version"] != 1:
            raise ValueError("WorkerOutcome schema_version must be 1")
        result = payload["result"]
        result_fields = {
            "status",
            "reward",
            "error",
            "verifier_error",
            "usage",
            "rollout_name",
        }
        if not isinstance(result, dict) or set(result) != result_fields:
            raise ValueError("WorkerOutcome result must use canonical fields")
        paths = payload["all_result_paths"]
        if not isinstance(paths, list) or any(not isinstance(path, str) for path in paths):
            raise ValueError("WorkerOutcome all_result_paths must be a string list")
        return cls(
            final_rollout_name=_required_string(
                payload["final_rollout_name"], "final_rollout_name"
            ),
            final_result_path=_required_string(payload["final_result_path"], "final_result_path"),
            final_config_path=_required_string(payload["final_config_path"], "final_config_path"),
            all_result_paths=tuple(paths),
            result=NativeBenchflowResult(
                status=_required_string(result["status"], "result status"),
                reward=result["reward"],
                error=result["error"],
                verifier_error=result["verifier_error"],
                usage=StageUsage.from_dict(result["usage"]),
                rollout_name=_required_string(result["rollout_name"], "result rollout_name"),
            ),
        )


@dataclass(frozen=True, slots=True)
class WorkerProgress:
    """Canonical callback history whose latest entry points to the final rollout."""

    task_id: str
    job_name: str
    rollout_names: tuple[str, ...]

    @property
    def result_paths(self) -> tuple[str, ...]:
        return tuple(
            f"{self.job_name}/{rollout_name}/result.json" for rollout_name in self.rollout_names
        )

    @property
    def final_rollout_name(self) -> str:
        return self.rollout_names[-1]

    @property
    def final_result_path(self) -> str:
        return self.result_paths[-1]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "task_id": self.task_id,
            "job_name": self.job_name,
            "callbacks": [
                {
                    "order": order,
                    "rollout_name": rollout_name,
                    "result_path": result_path,
                }
                for order, (rollout_name, result_path) in enumerate(
                    zip(self.rollout_names, self.result_paths, strict=True),
                    start=1,
                )
            ],
            "latest_final_rollout_name": self.final_rollout_name,
            "latest_final_result_path": self.final_result_path,
        }

    @classmethod
    def from_dict(cls, payload: Any, *, request: BenchflowRequest) -> WorkerProgress:
        fields = {
            "schema_version",
            "task_id",
            "job_name",
            "callbacks",
            "latest_final_rollout_name",
            "latest_final_result_path",
        }
        if not isinstance(payload, dict) or set(payload) != fields:
            raise ValueError("worker progress must use canonical fields")
        if type(payload["schema_version"]) is not int or payload["schema_version"] != 1:
            raise ValueError("worker progress schema_version must be 1")
        if payload["task_id"] != request.task_id or payload["job_name"] != request.job_name:
            raise ValueError("worker progress does not match the request task/job")
        callbacks = payload["callbacks"]
        if not isinstance(callbacks, list) or len(callbacks) != 1:
            raise ValueError("worker progress must contain exactly one final callback")
        rollout_names: list[str] = []
        for expected_order, callback in enumerate(callbacks, start=1):
            if not isinstance(callback, dict) or set(callback) != {
                "order",
                "rollout_name",
                "result_path",
            }:
                raise ValueError("worker progress callback must use canonical fields")
            rollout_name = _safe_path_component(
                callback["rollout_name"],
                "callback rollout_name",
            )
            expected_path = f"{request.job_name}/{rollout_name}/result.json"
            if (
                type(callback["order"]) is not int
                or callback["order"] != expected_order
                or callback["result_path"] != expected_path
            ):
                raise ValueError("worker progress callback order/path is invalid")
            rollout_names.append(rollout_name)
        if len(rollout_names) != len(set(rollout_names)):
            raise ValueError("worker progress contains duplicate rollout callbacks")
        progress = cls(
            task_id=request.task_id,
            job_name=request.job_name,
            rollout_names=tuple(rollout_names),
        )
        if (
            payload["latest_final_rollout_name"] != progress.final_rollout_name
            or payload["latest_final_result_path"] != progress.final_result_path
        ):
            raise ValueError("worker progress latest final pointer is invalid")
        return progress


def worker_progress_path(request: BenchflowRequest) -> Path:
    root = request.jobs_dir.parent
    if root.is_symlink():
        raise ValueError("BenchFlow artifact root may not be a symlink")
    return root / "worker_progress.json"


def read_worker_progress(request: BenchflowRequest) -> WorkerProgress | None:
    path = worker_progress_path(request)
    if not path.exists() and not path.is_symlink():
        return None
    if path.is_symlink() or not path.is_file():
        raise ValueError("worker progress path is invalid")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("worker progress is not valid JSON") from exc
    progress = WorkerProgress.from_dict(payload, request=request)
    if path.read_bytes() != json_bytes(progress.to_dict()):
        raise ValueError("worker progress is not canonical JSON")
    return progress


def run_worker(
    request: BenchflowRequest,
    *,
    source_env: Mapping[str, str] | None = None,
    evaluation_backend: EvaluationBackend | None = None,
) -> WorkerOutcome:
    """Execute exactly one task slot and resolve the final rollout by callback pointer."""

    request.validate_paths()
    request.jobs_dir.mkdir(parents=True, exist_ok=True)
    agent_env = build_agent_env(
        request.model,
        request.reasoning_effort,
        os.environ if source_env is None else source_env,
    )
    retry_kwargs = retry_config_kwargs()
    config_kwargs = evaluation_config_kwargs(
        request,
        agent_env=agent_env,
        retry=retry_kwargs,
    )
    backend = evaluation_backend or _run_evaluation
    rollout_name = backend(
        request,
        config_kwargs=config_kwargs,
        retry_kwargs=retry_kwargs,
        agent_env=agent_env,
    )
    if not isinstance(rollout_name, str) or not rollout_name:
        raise RuntimeError("BenchFlow worker did not return a final rollout pointer")
    rollout_name = _safe_path_component(rollout_name, "final rollout_name")
    progress = read_worker_progress(request)
    if evaluation_backend is None:
        if progress is None:
            raise RuntimeError("BenchFlow worker did not persist callback progress")
        if progress.final_rollout_name != rollout_name:
            raise RuntimeError("callback progress differs from final rollout pointer")
    job_root = request.jobs_dir / request.job_name
    final_root = job_root / rollout_name
    final_result = final_root / "result.json"
    final_config = final_root / "config.json"
    parsed = parse_native_result(final_result, final_config, request=request)
    if parsed.rollout_name != rollout_name:
        raise RuntimeError("BenchFlow callback rollout pointer does not match result.json")
    final_result_relative = final_result.relative_to(request.jobs_dir).as_posix()
    all_results = ordered_native_result_paths(
        request,
        final_result_path=final_result_relative,
    )
    if progress is not None and progress.final_result_path != final_result_relative:
        raise RuntimeError("callback progress final pointer differs from native final result")
    if final_result_relative not in all_results:
        raise RuntimeError("final BenchFlow result is missing from native artifacts")
    return WorkerOutcome(
        final_rollout_name=rollout_name,
        final_result_path=final_result_relative,
        final_config_path=final_config.relative_to(request.jobs_dir).as_posix(),
        all_result_paths=all_results,
        result=parsed,
    )


def _run_evaluation(
    request: BenchflowRequest,
    *,
    config_kwargs: dict[str, Any],
    retry_kwargs: dict[str, Any],
    agent_env: dict[str, str],
) -> str:
    try:
        from benchflow import Evaluation, EvaluationConfig, RetryConfig
        from benchflow.usage_tracking import UsageTrackingConfig
    except ImportError as exc:
        raise RuntimeError("BenchFlow 0.6.3 is not installed in the worker environment") from exc
    config_values = dict(config_kwargs)
    config_values["retry"] = RetryConfig(**retry_kwargs)
    config_values["usage_tracking"] = UsageTrackingConfig(mode="off")
    diagnostic_secrets = sorted(
        {
            agent_env[key]
            for key in ("HTTP_PROXY", "HTTPS_PROXY", "OPENAI_API_KEY", "OPENAI_BASE_URL")
            if isinstance(agent_env.get(key), str) and agent_env[key]
        },
        key=len,
        reverse=True,
    )
    callbacks: list[str] = []
    callback_failure: str | None = None

    def on_result(task_name: str, result: Any) -> None:
        nonlocal callback_failure
        rollout_name = getattr(result, "rollout_name", None)
        violation: str | None = None
        try:
            recorded_rollout = _safe_path_component(
                rollout_name,
                "callback rollout_name",
            )
        except ValueError:
            violation = "BenchFlow callback result has no valid rollout_name"
            recorded_rollout = f"invalid-callback-{len(callbacks) + 1}"
        if task_name != request.task_id:
            violation = "BenchFlow callback task does not match the selected task"
            recorded_rollout = f"invalid-callback-{len(callbacks) + 1}"
        callbacks.append(recorded_rollout)
        atomic_write_json(
            worker_progress_path(request),
            WorkerProgress(
                task_id=request.task_id,
                job_name=request.job_name,
                rollout_names=tuple(callbacks),
            ).to_dict(),
        )
        if len(callbacks) != 1:
            raise RuntimeError(
                "formal single-task BenchFlow worker requires exactly one result callback"
            )
        if violation is not None:
            result_error = getattr(result, "error", None)
            if isinstance(result_error, str) and result_error.strip():
                sanitized_error = " ".join(result_error.split())
                for secret in diagnostic_secrets:
                    sanitized_error = sanitized_error.replace(secret, "[REDACTED]")
                violation = f"{violation}: {sanitized_error[-2000:]}"
            callback_failure = violation
            raise RuntimeError(violation)

    with tempfile.TemporaryDirectory(prefix="skillsbench-task-") as temporary:
        isolated_tasks_dir = Path(temporary)
        isolated_task = isolated_tasks_dir / request.task_id
        try:
            shutil.copytree(
                request.tasks_dir / request.task_id,
                isolated_task,
                copy_function=shutil.copy2,
            )
            isolated_digest = task_directory_digest(isolated_task)
        except (OSError, UnicodeError) as exc:
            raise RuntimeError("cannot isolate the BenchFlow task source") from exc
        if isolated_digest != request.task_digest:
            raise RuntimeError("isolated BenchFlow task does not match the request digest")
        apply_environment_repair(
            isolated_task,
            task_id=request.task_id,
            official_task_digest=request.task_digest,
        )

        isolated_config_values = dict(config_values)
        source_provenance = isolated_config_values.get("source_provenance")
        if not isinstance(source_provenance, dict):
            raise RuntimeError("BenchFlow source provenance is missing")
        isolated_config_values["source_provenance"] = {
            **source_provenance,
            "local_path": str(isolated_tasks_dir),
        }
        with configure_benchflow_codex(request.model, request.reasoning_effort):
            evaluation = Evaluation(
                tasks_dir=isolated_tasks_dir,
                jobs_dir=request.jobs_dir,
                config=EvaluationConfig(**isolated_config_values),
                job_name=request.job_name,
                on_result=on_result,
            )
            _run_evaluation_guarded(evaluation, request)
    if len(callbacks) != 1:
        raise RuntimeError(
            "formal single-task BenchFlow worker requires exactly one result callback"
        )
    if callback_failure is not None:
        raise RuntimeError(callback_failure)
    return callbacks[-1]


def _run_evaluation_guarded(evaluation: Any, request: BenchflowRequest) -> None:
    """Run BenchFlow and reclaim this worker's Compose projects on every exit path."""

    with _termination_signals_as_exit():
        try:
            asyncio.run(evaluation.run())
        finally:
            _cleanup_benchflow_projects(request)


@contextmanager
def _termination_signals_as_exit():
    """Let worker-level finally blocks run when tmux or a parent sends TERM/HUP."""

    if threading.current_thread() is not threading.main_thread():
        yield
        return

    previous: dict[signal.Signals, Any] = {}

    def terminate(signum: int, _frame: Any) -> None:
        raise SystemExit(128 + signum)

    for name in ("SIGHUP", "SIGTERM"):
        candidate = getattr(signal, name, None)
        if candidate is None or candidate in previous:
            continue
        previous[candidate] = signal.getsignal(candidate)
        signal.signal(candidate, terminate)
    try:
        yield
    finally:
        for candidate, handler in previous.items():
            signal.signal(candidate, handler)


def _cleanup_benchflow_projects(
    request: BenchflowRequest,
    *,
    command_runner: CommandRunner | None = None,
) -> None:
    """Best-effort removal of Docker resources owned by this one worker."""

    runner = subprocess.run if command_runner is None else command_runner
    for project in _worker_compose_projects(request):
        project_filter = f"label={_COMPOSE_PROJECT_LABEL}={project}"
        found_containers = _remove_labeled_resources(
            runner,
            list_command=[
                "docker",
                "container",
                "ls",
                "--all",
                "--quiet",
                "--filter",
                f"label={_BENCHFLOW_OWNED_LABEL}",
                "--filter",
                project_filter,
            ],
            remove_prefix=["docker", "container", "rm", "--force", "--volumes"],
            project=project,
            resource="container",
        )
        if not found_containers:
            continue
        _remove_labeled_resources(
            runner,
            list_command=[
                "docker",
                "network",
                "ls",
                "--quiet",
                "--filter",
                f"label={_BENCHFLOW_OWNED_LABEL}",
                "--filter",
                project_filter,
            ],
            remove_prefix=["docker", "network", "rm"],
            project=project,
            resource="network",
        )
        _remove_labeled_resources(
            runner,
            list_command=[
                "docker",
                "volume",
                "ls",
                "--quiet",
                "--filter",
                project_filter,
            ],
            remove_prefix=["docker", "volume", "rm"],
            project=project,
            resource="volume",
        )


def _worker_compose_projects(request: BenchflowRequest) -> tuple[str, ...]:
    job_root = request.jobs_dir / request.job_name
    if job_root.is_symlink() or not job_root.is_dir():
        return ()
    projects: list[str] = []
    for path in job_root.iterdir():
        if path.name in _BENCHFLOW_JOB_METADATA or path.is_symlink() or not path.is_dir():
            continue
        try:
            rollout_name = _safe_path_component(path.name, "BenchFlow rollout path")
        except ValueError:
            continue
        projects.append(_docker_compose_project_name(rollout_name))
    return tuple(sorted(set(projects)))


def _docker_compose_project_name(value: str) -> str:
    normalized = value.lower()
    if not re.match(r"^[a-z0-9]", normalized):
        normalized = "0" + normalized
    return re.sub(r"[^a-z0-9_-]", "-", normalized)


def _remove_labeled_resources(
    runner: CommandRunner,
    *,
    list_command: list[str],
    remove_prefix: list[str],
    project: str,
    resource: str,
) -> bool:
    try:
        listed = runner(
            list_command,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning(
            "Cannot list %s resources for Compose project %s: %s", resource, project, exc
        )
        return False
    if listed.returncode != 0:
        logger.warning(
            "Cannot list %s resources for Compose project %s (docker exit %s)",
            resource,
            project,
            listed.returncode,
        )
        return False
    resource_ids = listed.stdout.split()
    if not resource_ids:
        return False
    try:
        removed = runner(
            [*remove_prefix, *resource_ids],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning(
            "Cannot remove %s resources for Compose project %s: %s", resource, project, exc
        )
        return True
    if removed.returncode != 0:
        logger.warning(
            "Cannot remove %s resources for Compose project %s (docker exit %s)",
            resource,
            project,
            removed.returncode,
        )
    return True


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if (Path.cwd() / ".env").exists():
        raise RuntimeError("BenchFlow worker cwd must not contain .env")
    if os.environ.get("BENCHFLOW_DOTENV_PATH"):
        raise RuntimeError("BENCHFLOW_DOTENV_PATH must be unset for formal workers")
    payload = json.loads(args.request.read_text(encoding="utf-8"))
    request = BenchflowRequest.from_dict(payload)
    outcome = run_worker(request)
    atomic_write_json(args.output, outcome.to_dict())
    return 0


def _ordered_result_paths(
    job_root: Path,
    *,
    jobs_root: Path,
    final_result: Path,
    progress_final_result_path: str | None,
) -> tuple[str, ...]:
    candidates: list[tuple[datetime, str, Path]] = []
    if job_root.is_symlink() or not job_root.is_dir():
        raise RuntimeError("BenchFlow job root is missing or invalid")
    for directory in job_root.iterdir():
        if directory.name in _BENCHFLOW_JOB_METADATA:
            if directory.is_symlink() or not directory.is_file():
                raise RuntimeError("BenchFlow job metadata path is invalid")
            continue
        result_path = directory / "result.json"
        config_path = directory / "config.json"
        if directory.is_symlink() or not directory.is_dir():
            raise RuntimeError("BenchFlow rollout path is invalid")
        if (
            result_path.is_symlink()
            or config_path.is_symlink()
            or not result_path.is_file()
            or not config_path.is_file()
        ):
            raise RuntimeError("BenchFlow rollout has incomplete native evidence")
        try:
            payload = json.loads(result_path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("result payload must be an object")
            started_at, _finished_at = validate_native_result_timestamps(payload)
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
            raise RuntimeError("BenchFlow result has invalid ordering metadata") from exc
        relative = result_path.relative_to(jobs_root).as_posix()
        candidates.append((started_at, relative, result_path))
    if not candidates:
        raise RuntimeError("BenchFlow job contains no complete native result")
    final_relative = final_result.relative_to(jobs_root).as_posix()
    if progress_final_result_path is not None and progress_final_result_path != final_relative:
        raise RuntimeError("callback progress final pointer differs from native final result")
    candidates.sort(key=lambda item: (item[0], item[1]))
    ordered = [item[2] for item in candidates if item[2] != final_result]
    if len(ordered) == len(candidates):
        raise RuntimeError("final BenchFlow result is absent from native attempts")
    ordered.append(final_result)
    return tuple(path.relative_to(jobs_root).as_posix() for path in ordered)


def ordered_native_result_paths(
    request: BenchflowRequest,
    *,
    final_result_path: str,
) -> tuple[str, ...]:
    relative = PurePosixPath(final_result_path)
    if (
        relative.is_absolute()
        or relative.as_posix() != final_result_path
        or "\\" in final_result_path
        or "\x00" in final_result_path
        or any(part in {".", ".."} for part in relative.parts)
        or len(relative.parts) != 3
        or relative.parts[0] != request.job_name
        or relative.parts[2] != "result.json"
    ):
        raise ValueError("final result pointer must match job_name/<rollout>/result.json")
    _safe_path_component(relative.parts[1], "final rollout path")
    final_result = request.jobs_dir / relative
    ordered = _ordered_result_paths(
        request.jobs_dir / request.job_name,
        jobs_root=request.jobs_dir,
        final_result=final_result,
        progress_final_result_path=final_result_path,
    )
    for relative_value in ordered:
        attempt_path = PurePosixPath(relative_value)
        if (
            len(attempt_path.parts) != 3
            or attempt_path.parts[0] != request.job_name
            or attempt_path.parts[2] != "result.json"
        ):
            raise RuntimeError("native attempt path must match job_name/<rollout>/result.json")
        rollout_name = _safe_path_component(
            attempt_path.parts[1],
            "native attempt rollout path",
        )
        result_path = request.jobs_dir / attempt_path
        parsed = parse_native_result(
            result_path,
            result_path.with_name("config.json"),
            request=request,
        )
        if parsed.rollout_name != rollout_name:
            raise RuntimeError("native rollout_name does not match its result path")
    return ordered


def _safe_path_component(value: Any, label: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or "\\" in value
        or "\x00" in value
        or PurePosixPath(value).parts != (value,)
        or value in {".", ".."}
    ):
        raise ValueError(f"{label} must be a safe path component")
    return value


def _required_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a non-empty string")
    return value


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "WorkerOutcome",
    "WorkerProgress",
    "main",
    "ordered_native_result_paths",
    "read_worker_progress",
    "run_worker",
    "worker_progress_path",
]

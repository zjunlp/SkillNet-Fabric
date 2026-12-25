"""SkillsBench trial execution and worker publication."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path, PurePosixPath
from typing import Any

from skillfabric_experiments.core.artifacts import atomic_write_json, bytes_sha256, json_bytes
from skillfabric_experiments.skillsbench.aggregate import (
    publish_terminal_result_manifest,
    validate_terminal_result_manifest,
)
from skillfabric_experiments.skillsbench.benchflow import (
    BenchflowRequest,
    parse_native_result,
)
from skillfabric_experiments.skillsbench.benchflow_worker import (
    WorkerOutcome,
    ordered_native_result_paths,
    read_worker_progress,
    worker_progress_path,
)
from skillfabric_experiments.skillsbench.benchmark import task_directory_digest
from skillfabric_experiments.skillsbench.identity import (
    canonical_runtime_folder,
    validate_canonical_id,
)
from skillfabric_experiments.skillsbench.models import (
    AttemptRecord,
    PreparedTrial,
    TrialRecord,
)
from skillfabric_experiments.skillsbench.package_check import (
    _package_check_process_lock,
    _record_package_resolution_failures,
    _resolve_frozen_package_store,
    _validate_package_failure_evidence,
    _validated_frozen_package_closure,
)
from skillfabric_experiments.skillsbench.packages import (
    PackageResolutionError,
    materialize_runtime_skills,
    package_tree_sha256,
)
from skillfabric_experiments.skillsbench.prompts import PromptArtifact, build_final_prompt
from skillfabric_experiments.skillsbench.state import (
    _clear_interrupted_directory,
    _ensure_run_manifest,
    _execution_progress_details,
    _native_artifact_path,
    _read_json,
    _read_prepared,
    _read_trial_record,
    _sanitize_error,
    _sanitize_message,
    _sanitize_optional_message,
    _slot_process_claim,
    _StateStore,
    _strict_relative_path,
    _summary,
    _validate_roster_slot_paths,
    _validated_roster,
    _validated_secret_values,
    _validated_selection_manifest,
    _validated_slot_root,
    _write_immutable_bytes,
    _write_immutable_json,
)
from skillfabric_experiments.skillsbench.workspace import ResumeMismatchError, RunSpec

_WORKER_ENV_KEYS = frozenset(
    {
        "HTTPS_PROXY",
        "HTTP_PROXY",
        "NO_PROXY",
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "PATH",
        "SSL_CERT_DIR",
        "SSL_CERT_FILE",
    }
)
_WORKER_SECRET_ENV_KEYS = frozenset(
    {"HTTP_PROXY", "HTTPS_PROXY", "OPENAI_API_KEY", "OPENAI_BASE_URL"}
)
_INTERNAL_PYTHONPATH = str(Path(__file__).resolve().parents[2])


def execute_run(
    spec: RunSpec,
    tasks: Sequence[Any],
    *,
    package_store: str | Path,
    graph_skill_digests: Mapping[str, str],
    tasks_dir: str | Path,
    worker_runner: Callable[[BenchflowRequest], WorkerOutcome] | None = None,
    source_env: Mapping[str, str] | None = None,
    secret_values: Sequence[str] = (),
    trial_slots: Sequence[int] | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Execute prepared slots using the resolved run configuration."""

    roster = _validated_roster(tasks)
    requested_trials = _validated_execution_trials(spec, trial_slots)
    terminal_manifest_path = spec.run_root / "terminal_results.json"
    if terminal_manifest_path.exists() or terminal_manifest_path.is_symlink():
        if requested_trials != spec.trial_slots:
            raise ValueError("sealed runs do not accept a partial trial selection")
        try:
            validate_terminal_result_manifest(
                spec.run_root,
                roster,
                expected_identity=spec.identity(),
                expected_parent_run_id=spec.parent_run_id,
            )
        except (FileNotFoundError, OSError, TypeError, ValueError) as exc:
            raise ResumeMismatchError("sealed run terminal result manifest is invalid") from exc
        expected_summary = _summary(spec, roster)
        summary_path = spec.run_root / "summary.json"
        try:
            if summary_path.read_bytes() != json_bytes(expected_summary):
                raise ResumeMismatchError("sealed run summary differs from terminal results")
        except OSError as exc:
            raise ResumeMismatchError("sealed run summary is unreadable") from exc
        return expected_summary

    _ensure_run_manifest(spec, roster)
    _validate_roster_slot_paths(spec, roster)
    _validated_selection_manifest(spec, roster)
    environment = os.environ if source_env is None else source_env
    if not isinstance(graph_skill_digests, Mapping):
        raise TypeError("graph_skill_digests must be a mapping")

    all_prepared_slots: list[tuple[Any, int, PreparedTrial]] = []
    for trial in spec.trial_slots:
        for task in roster:
            slot_root = spec.run_root / f"trial-{trial:02d}" / task.task_id
            prepared_path = slot_root / "prepared.json"
            if prepared_path.exists() or prepared_path.is_symlink():
                prepared = _read_prepared(
                    prepared_path,
                    spec=spec,
                    task=task,
                    trial=trial,
                )
                all_prepared_slots.append((task, trial, prepared))

    with _package_check_process_lock(spec.run_root):
        frozen = _validated_frozen_package_closure(
            spec,
            all_prepared_slots,
            graph_skill_digests=graph_skill_digests,
        )
        if frozen is None:
            raise ResumeMismatchError("frozen package closure is missing or invalid")
        resolved, unresolved = _resolve_frozen_package_store(
            frozen,
            package_store=package_store,
            graph_skill_digests=graph_skill_digests,
        )
        _record_package_resolution_failures(
            spec,
            roster,
            all_prepared_slots,
            frozen=frozen,
            unresolved_canonical_ids=unresolved,
        )

    prepared_slots: list[tuple[Any, int, PreparedTrial]] = []
    terminal_slots: list[tuple[Any, int, PreparedTrial, TrialRecord]] = []
    package_failure_slots: list[tuple[Any, int, PreparedTrial, TrialRecord]] = []
    for task, trial, prepared in all_prepared_slots:
        result_path = spec.run_root / f"trial-{trial:02d}" / task.task_id / "result.json"
        if not result_path.exists() and not result_path.is_symlink():
            if trial in requested_trials:
                prepared_slots.append((task, trial, prepared))
            continue
        result = _read_trial_record(
            result_path,
            spec=spec,
            task=task,
            trial=trial,
        )
        if not result.is_terminal:
            raise ResumeMismatchError(f"execute found nonterminal result: {result_path}")
        if result.status == "package_resolution_failed":
            package_failure_slots.append((task, trial, prepared, result))
            continue
        if result.status not in {"completed", "execution_failed", "verifier_failed"}:
            raise ResumeMismatchError(f"prepared slot has invalid execution status: {result_path}")
        terminal_slots.append((task, trial, prepared, result))

    _validate_package_failure_evidence(
        spec,
        all_prepared_slots,
        package_failure_slots,
        frozen=frozen,
    )
    closure_sha256 = frozen.sha256

    tasks_root = Path(tasks_dir).expanduser().resolve()
    if not tasks_root.is_dir():
        raise FileNotFoundError(f"BenchFlow tasks directory does not exist: {tasks_root}")
    for task in roster:
        task_root = tasks_root / task.task_id
        if task_root.is_symlink() or not task_root.is_dir():
            raise ResumeMismatchError(
                f"BenchFlow task directory is missing or invalid: {task.task_id}"
            )
        try:
            actual_task_digest = task_directory_digest(task_root)
        except (OSError, ValueError) as exc:
            raise ResumeMismatchError(
                f"cannot verify task directory digest: {task.task_id}"
            ) from exc
        if actual_task_digest != task.digest:
            raise ResumeMismatchError(f"task directory digest mismatch: {task.task_id}")
    resolved_by_id = {package.canonical_id: package for package in resolved}
    secret_values = _validated_secret_values(
        (
            *secret_values,
            *(
                environment[key]
                for key in _WORKER_SECRET_ENV_KEYS
                if isinstance(environment.get(key), str) and environment[key]
            ),
        )
    )
    for task, trial, prepared, record in terminal_slots:
        _validate_terminal_execution_artifacts(
            spec,
            task,
            trial,
            prepared,
            record,
            tasks_root=tasks_root,
            closure_sha256=closure_sha256,
            secret_values=secret_values,
        )
    runner = worker_runner
    if runner is None:

        def runner(request: BenchflowRequest) -> WorkerOutcome:
            return _run_worker_subprocess(request, source_env=environment)

    state = _StateStore(
        spec,
        roster,
        stage="execute",
        parallelism=spec.execute_parallel,
        tracked_slots=tuple((task.task_id, trial) for trial in requested_trials for task in roster),
        requested_trials=requested_trials,
        progress_callback=progress_callback,
    )
    slots = iter(prepared_slots)
    first_error: BaseException | None = None
    with ThreadPoolExecutor(max_workers=spec.execute_parallel) as pool:
        futures = {}

        def submit_next() -> bool:
            while True:
                try:
                    task, trial, prepared = next(slots)
                except StopIteration:
                    return False
                result_path = spec.run_root / f"trial-{trial:02d}" / task.task_id / "result.json"
                if result_path.exists() or result_path.is_symlink():
                    record = _read_trial_record(
                        result_path,
                        spec=spec,
                        task=task,
                        trial=trial,
                    )
                    state.update(
                        task.task_id,
                        trial,
                        record.status,
                        details=_execution_progress_details(record),
                    )
                    continue
                state.update(task.task_id, trial, "executing")
                future = pool.submit(
                    _execute_slot,
                    spec,
                    task,
                    trial,
                    prepared,
                    resolved_by_id,
                    tasks_root,
                    closure_sha256,
                    runner,
                    secret_values,
                )
                futures[future] = (task, trial)
                return True

        def stop_submission(exc: BaseException) -> None:
            nonlocal first_error
            if first_error is not None:
                return
            first_error = exc
            for pending in tuple(futures):
                if pending.cancel():
                    cancelled_task, cancelled_trial = futures.pop(pending)
                    state.update(
                        cancelled_task.task_id,
                        cancelled_trial,
                        "prepared",
                    )

        for _ in range(spec.execute_parallel):
            if not submit_next():
                break
        while futures:
            done, _ = wait(tuple(futures), return_when=FIRST_COMPLETED)
            for future in done:
                task, trial = futures.pop(future)
                if future.cancelled():
                    state.update(task.task_id, trial, "prepared")
                    continue
                try:
                    status = future.result()
                except BaseException as exc:  # noqa: BLE001 - settle launched workers first.
                    stop_submission(exc)
                    continue
                try:
                    record = _read_trial_record(
                        spec.run_root / f"trial-{trial:02d}" / task.task_id / "result.json",
                        spec=spec,
                        task=task,
                        trial=trial,
                    )
                    if record.status != status:
                        raise ResumeMismatchError("worker status differs from its terminal result")
                except BaseException as exc:  # noqa: BLE001 - settle launched workers first.
                    stop_submission(exc)
                    continue
                state.update(
                    task.task_id,
                    trial,
                    status,
                    details=_execution_progress_details(record),
                )
            if first_error is None:
                while len(futures) < spec.execute_parallel and submit_next():
                    pass
    if first_error is not None:
        state.finish(success=False)
        raise first_error

    try:
        summary = _summary(spec, roster)
        atomic_write_json(spec.run_root / "summary.json", summary)
        if _all_slots_terminal(spec, roster):
            publish_terminal_result_manifest(spec.run_root, roster)
    except BaseException:
        state.finish(success=False)
        raise
    state.finish(success=True)
    return summary


def _validated_execution_trials(
    spec: RunSpec,
    trial_slots: Sequence[int] | None,
) -> tuple[int, ...]:
    if trial_slots is None:
        return spec.trial_slots
    if isinstance(trial_slots, (str, bytes)) or not isinstance(trial_slots, Sequence):
        raise TypeError("trial_slots must be a sequence of formal trial numbers")
    requested = tuple(trial_slots)
    if not requested or any(type(trial) is not int for trial in requested):
        raise ValueError("trial_slots must contain formal trial numbers")
    if len(requested) != len(set(requested)):
        raise ValueError("trial_slots must not contain duplicates")
    unexpected = sorted(set(requested) - set(spec.trial_slots))
    if unexpected:
        raise ValueError(f"trial_slots are outside the run identity: {unexpected}")
    return tuple(trial for trial in spec.trial_slots if trial in requested)


def _all_slots_terminal(spec: RunSpec, tasks: tuple[Any, ...]) -> bool:
    for trial in spec.trial_slots:
        for task in tasks:
            path = spec.run_root / f"trial-{trial:02d}" / task.task_id / "result.json"
            if path.is_symlink() or not path.is_file():
                return False
            record = _read_trial_record(
                path,
                spec=spec,
                task=task,
                trial=trial,
            )
            if not record.is_terminal:
                return False
    return True


def _validate_terminal_execution_artifacts(
    spec: RunSpec,
    task: Any,
    trial: int,
    prepared: PreparedTrial,
    record: TrialRecord,
    *,
    tasks_root: Path,
    closure_sha256: str,
    secret_values: Sequence[str],
) -> None:
    slot_root = spec.run_root / f"trial-{trial:02d}" / task.task_id
    try:
        if record.selected_canonical_ids != prepared.selected_canonical_ids:
            raise ValueError("terminal result selected IDs differ from prepared selection")
        result_path = slot_root / "result.json"
        if result_path.read_bytes() != json_bytes(record.to_dict()):
            raise ValueError("terminal result is not canonical JSON")
        if record.status == "execution_failed" and not record.attempts:
            _validate_prelaunch_failure_artifacts(
                spec,
                task,
                trial,
                prepared,
                record,
                tasks_root=tasks_root,
                closure_sha256=closure_sha256,
                secret_values=secret_values,
            )
            return
        if not record.attempts:
            raise ValueError("worker terminal result has no native attempts")

        selected, prompt, request = _validated_execution_setup(
            spec,
            task,
            trial,
            prepared,
            slot_root=slot_root,
            tasks_root=tasks_root,
            closure_sha256=closure_sha256,
        )
        outcome_path = slot_root / "benchflow" / "worker_outcome.json"
        outcome_payload = _read_canonical_json(
            outcome_path,
            "worker outcome",
        )
        outcome = WorkerOutcome.from_dict(outcome_payload)
        progress_artifacts = _validated_worker_progress_artifacts(
            slot_root,
            request,
            outcome,
        )
        native_artifacts = _native_artifact_paths_from_outcome(
            slot_root,
            request,
            outcome,
        )
        expected_evidence_artifacts = (*progress_artifacts, *native_artifacts)
        _validate_native_artifact_manifest(
            slot_root,
            expected_evidence_artifacts,
        )
        attempts, parsed_native_artifacts, final_result = _execution_attempts(
            slot_root,
            request,
            outcome,
            secret_values=secret_values,
        )
        if parsed_native_artifacts != native_artifacts:
            raise ValueError("parsed native artifact order differs from evidence manifest")
        if outcome_payload != _public_worker_outcome_payload(
            outcome,
            secret_values=secret_values,
        ):
            raise ValueError("worker outcome is not a redacted public record")
        status = final_result.status
        expected = TrialRecord(
            key=prepared.key,
            model=prepared.model,
            reasoning_effort=prepared.reasoning_effort,
            task_digest=prepared.task_digest,
            prompt_sha256=prompt.sha256,
            graph_build_id=prepared.graph_build_id,
            status=status,
            reward=final_result.reward if status == "completed" else None,
            error=(
                _sanitize_optional_message(
                    final_result.error,
                    secret_values=secret_values,
                )
                if status == "execution_failed"
                else None
            ),
            verifier_error=(
                _sanitize_optional_message(
                    final_result.verifier_error,
                    secret_values=secret_values,
                )
                if status == "verifier_failed"
                else None
            ),
            selected_canonical_ids=prepared.selected_canonical_ids,
            attempts=attempts,
            artifact_paths=(
                "selected-packages.json",
                "final_prompt.md",
                "execution_package/skillsbench_execution.json",
                "benchflow/request.json",
                "benchflow/worker_outcome.json",
                *progress_artifacts,
                "benchflow/native_artifacts.json",
                *native_artifacts,
            ),
        )
        if record != expected:
            raise ValueError("terminal result differs from parsed native evidence")
        if selected.get("selected_canonical_ids") != list(prepared.selected_canonical_ids):
            raise ValueError("selected package manifest differs from prepared selection")
    except Exception as exc:
        raise ResumeMismatchError(
            f"terminal execution artifacts are invalid: trial-{trial:02d}/{task.task_id}"
        ) from exc


def _validated_execution_setup(
    spec: RunSpec,
    task: Any,
    trial: int,
    prepared: PreparedTrial,
    *,
    slot_root: Path,
    tasks_root: Path,
    closure_sha256: str,
) -> tuple[dict[str, Any], PromptArtifact, BenchflowRequest]:
    selected, runtime_names = _validated_selected_packages(
        spec,
        prepared,
        slot_root=slot_root,
        closure_sha256=closure_sha256,
    )
    prompt = _validated_final_prompt(
        prepared,
        runtime_names,
        slot_root=slot_root,
    )
    _validate_execution_metadata(
        prepared,
        prompt,
        runtime_names,
        slot_root=slot_root,
        closure_sha256=closure_sha256,
    )
    request = _validated_benchflow_request(
        spec,
        task,
        trial,
        prompt,
        slot_root=slot_root,
        tasks_root=tasks_root,
        closure_sha256=closure_sha256,
    )
    return selected, prompt, request


def _validated_selected_packages(
    spec: RunSpec,
    prepared: PreparedTrial,
    *,
    slot_root: Path,
    closure_sha256: str,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    selected_path = slot_root / "selected-packages.json"
    selected = _read_canonical_json(selected_path, "selected package manifest")
    closure_path = spec.run_root / "package_closure.json"
    if bytes_sha256(closure_path.read_bytes()) != closure_sha256:
        raise ValueError("frozen package closure digest changed")
    closure = _read_canonical_json(closure_path, "package closure")
    closure_packages = closure.get("packages")
    if not isinstance(closure_packages, list) or any(
        not isinstance(item, dict) for item in closure_packages
    ):
        raise ValueError("package closure records are invalid")
    closure_by_id: dict[str, dict[str, Any]] = {}
    for index, item in enumerate(closure_packages):
        try:
            canonical_id = validate_canonical_id(
                item.get("canonical_id"),
                label=f"package closure record {index} canonical ID",
            )
        except ValueError as exc:
            raise ValueError(f"package closure record {index} has an invalid canonical ID") from exc
        if canonical_id in closure_by_id:
            raise ValueError("package closure contains duplicate canonical IDs")
        closure_by_id[canonical_id] = item
    try:
        packages = [closure_by_id[canonical_id] for canonical_id in prepared.selected_canonical_ids]
    except KeyError as exc:
        raise ValueError("prepared package is absent from frozen closure") from exc
    runtime_names = tuple(package.get("folder_name") for package in packages)
    if any(not isinstance(name, str) for name in runtime_names):
        raise ValueError("selected package runtime names are invalid")
    expected_selected = {
        "schema_version": 1,
        "key": prepared.key.to_dict(),
        "package_closure_sha256": closure_sha256,
        "selected_canonical_ids": list(prepared.selected_canonical_ids),
        "runtime_names": list(runtime_names),
        "packages": packages,
    }
    if selected != expected_selected:
        raise ValueError("selected package manifest differs from prepared selection")

    runtime_root = slot_root / "runtime-skills"
    if runtime_root.is_symlink() or not runtime_root.is_dir():
        raise ValueError("runtime Skills directory is missing or invalid")
    if sorted(path.name for path in runtime_root.iterdir()) != sorted(runtime_names):
        raise ValueError("runtime Skills directory differs from selected packages")
    for package, runtime_name in zip(packages, runtime_names, strict=True):
        canonical_id = package["canonical_id"]
        _runtime_folder_binding(
            canonical_id,
            runtime_name,
            label="restored runtime package",
        )
        package_root = runtime_root / runtime_name
        skill_path = package_root / "SKILL.md"
        if (
            package_root.is_symlink()
            or not package_root.is_dir()
            or skill_path.is_symlink()
            or not skill_path.is_file()
        ):
            raise ValueError("runtime package path is invalid")
        skill_digest = bytes_sha256(skill_path.read_bytes())
        if skill_digest != package["skill_md_sha256"]:
            raise ValueError("runtime package SKILL.md digest changed")
        if package_tree_sha256(package_root) != package["tree_sha256"]:
            raise ValueError("runtime package tree digest changed")
    return selected, runtime_names


def _runtime_folder_binding(canonical_id: Any, folder_name: Any, *, label: str) -> str:
    expected = canonical_runtime_folder(
        canonical_id,
        label=f"{label} canonical ID",
    )
    if not isinstance(folder_name, str) or folder_name != expected:
        raise ValueError(f"{label} folder differs from canonical ID")
    return expected


def _validated_final_prompt(
    prepared: PreparedTrial,
    runtime_names: Sequence[str],
    *,
    slot_root: Path,
) -> PromptArtifact:
    prompt = build_final_prompt(prepared.method_prompt, runtime_names)
    final_prompt_path = slot_root / "final_prompt.md"
    if (
        final_prompt_path.is_symlink()
        or not final_prompt_path.is_file()
        or final_prompt_path.read_bytes() != prompt.prompt.encode("utf-8")
    ):
        raise ValueError("final prompt differs from selected runtime packages")
    return prompt


def _validate_execution_metadata(
    prepared: PreparedTrial,
    prompt: PromptArtifact,
    runtime_names: Sequence[str],
    *,
    slot_root: Path,
    closure_sha256: str,
) -> None:
    metadata_path = slot_root / "execution_package" / "skillsbench_execution.json"
    metadata = _read_canonical_json(metadata_path, "SkillsBench execution metadata")
    expected_metadata = {
        "schema_version": 1,
        "key": prepared.key.to_dict(),
        "model": prepared.model,
        "reasoning_effort": prepared.reasoning_effort,
        "task_digest": prepared.task_digest,
        "graph_build_id": prepared.graph_build_id,
        "method_prompt_sha256": prepared.prompt_sha256,
        "final_prompt_sha256": prompt.sha256,
        "execution_prompt_sha256": prompt.execution_prompt_sha256,
        "package_closure_sha256": closure_sha256,
        "selected_packages_path": "selected-packages.json",
        "final_prompt_path": "final_prompt.md",
        "runtime_skills_path": "runtime-skills",
        "runtime_names": list(runtime_names),
    }
    if metadata != expected_metadata:
        raise ValueError("SkillsBench execution metadata differs from setup")


def _validated_benchflow_request(
    spec: RunSpec,
    task: Any,
    trial: int,
    prompt: PromptArtifact,
    *,
    slot_root: Path,
    tasks_root: Path,
    closure_sha256: str,
) -> BenchflowRequest:
    selected_path = slot_root / "selected-packages.json"
    final_prompt_path = slot_root / "final_prompt.md"
    request_path = slot_root / "benchflow" / "request.json"
    request = BenchflowRequest.from_dict(_read_canonical_json(request_path, "BenchFlow request"))
    expected_request = BenchflowRequest(
        method_id=spec.method_id,
        task_id=task.task_id,
        task_digest=task.digest,
        tasks_dir=tasks_root,
        jobs_dir=slot_root / "benchflow" / "jobs",
        runtime_skills_dir=slot_root / "runtime-skills",
        prompt_path=final_prompt_path,
        prompt_sha256=prompt.sha256,
        selected_packages_path=selected_path,
        package_closure_path=spec.run_root / "package_closure.json",
        model=spec.model,
        reasoning_effort=spec.reasoning_effort,
        job_name=f"trial-{trial:02d}-{task.task_id}",
        package_closure_sha256=closure_sha256,
    )
    if request != expected_request:
        raise ValueError("BenchFlow request differs from terminal slot identity")
    request.validate_paths()
    return request


def _validate_prelaunch_failure_artifacts(
    spec: RunSpec,
    task: Any,
    trial: int,
    prepared: PreparedTrial,
    record: TrialRecord,
    *,
    tasks_root: Path,
    closure_sha256: str,
    secret_values: Sequence[str],
) -> None:
    slot_root = spec.run_root / f"trial-{trial:02d}" / task.task_id
    setup_paths = (
        "selected-packages.json",
        "final_prompt.md",
        "execution_package/skillsbench_execution.json",
        "benchflow/request.json",
    )
    declared = record.artifact_paths
    if declared != setup_paths[: len(declared)]:
        raise ValueError("prelaunch failure artifacts are not a setup prefix")
    if record.error is None or record.verifier_error is not None:
        raise ValueError("prelaunch failure must contain only an execution error")
    if record.error != _sanitize_optional_message(
        record.error,
        secret_values=secret_values,
    ):
        raise ValueError("prelaunch failure error is not redacted")
    for relative in setup_paths:
        path = slot_root / relative
        exists = path.exists() or path.is_symlink()
        if exists != (relative in declared):
            raise ValueError("prelaunch setup artifacts differ from terminal record")
    prompt_sha256 = prepared.prompt_sha256
    if declared:
        _, runtime_names = _validated_selected_packages(
            spec,
            prepared,
            slot_root=slot_root,
            closure_sha256=closure_sha256,
        )
        if len(declared) >= 2:
            prompt = _validated_final_prompt(
                prepared,
                runtime_names,
                slot_root=slot_root,
            )
            prompt_sha256 = prompt.sha256
        if len(declared) >= 3:
            _validate_execution_metadata(
                prepared,
                prompt,
                runtime_names,
                slot_root=slot_root,
                closure_sha256=closure_sha256,
            )
        if len(declared) >= 4:
            _validated_benchflow_request(
                spec,
                task,
                trial,
                prompt,
                slot_root=slot_root,
                tasks_root=tasks_root,
                closure_sha256=closure_sha256,
            )
    else:
        runtime_root = slot_root / "runtime-skills"
        if runtime_root.exists() or runtime_root.is_symlink():
            raise ValueError("prelaunch failure has undeclared runtime Skills")
    if record.prompt_sha256 != prompt_sha256:
        raise ValueError("prelaunch failure prompt digest is invalid")
    outcome_path = slot_root / "benchflow" / "worker_outcome.json"
    if outcome_path.exists() or outcome_path.is_symlink():
        raise ValueError("prelaunch failure unexpectedly has a worker outcome")
    jobs_root = slot_root / "benchflow" / "jobs"
    if jobs_root.exists() and any(
        path.name in {"result.json", "config.json"} for path in jobs_root.rglob("*")
    ):
        raise ValueError("prelaunch failure unexpectedly has native worker evidence")


def _read_canonical_json(path: Path, label: str) -> dict[str, Any]:
    payload = _read_json(path, label)
    if path.read_bytes() != json_bytes(payload):
        raise ValueError(f"{label} is not canonical JSON: {path}")
    return payload


def _execute_slot(
    spec: RunSpec,
    task: Any,
    trial: int,
    prepared: PreparedTrial,
    resolved_by_id: Mapping[str, Any],
    tasks_dir: Path,
    closure_sha256: str,
    worker_runner: Callable[[BenchflowRequest], Any],
    secret_values: Sequence[str],
) -> str:
    slot_root = _validated_slot_root(
        spec,
        task.task_id,
        trial,
        create=False,
    )
    with _slot_process_claim(slot_root):
        return _execute_claimed_slot(
            spec,
            task,
            trial,
            prepared,
            resolved_by_id,
            tasks_dir,
            closure_sha256,
            worker_runner,
            secret_values,
        )


def _execute_claimed_slot(
    spec: RunSpec,
    task: Any,
    trial: int,
    prepared: PreparedTrial,
    resolved_by_id: Mapping[str, Any],
    tasks_dir: Path,
    closure_sha256: str,
    worker_runner: Callable[[BenchflowRequest], Any],
    secret_values: Sequence[str],
) -> str:
    slot_root = spec.run_root / f"trial-{trial:02d}" / task.task_id
    result_path = slot_root / "result.json"
    if result_path.exists() or result_path.is_symlink():
        return _read_trial_record(
            result_path,
            spec=spec,
            task=task,
            trial=trial,
        ).status

    prompt_sha256 = prepared.prompt_sha256
    artifact_paths: list[str] = []
    runtime_root = slot_root / "runtime-skills"
    benchflow_root = slot_root / "benchflow"
    resumed_outcome: WorkerOutcome | None = None
    if _has_worker_model_evidence(benchflow_root):
        try:
            _, prompt, request = _validated_execution_setup(
                spec,
                task,
                trial,
                prepared,
                slot_root=slot_root,
                tasks_root=tasks_dir,
                closure_sha256=closure_sha256,
            )
            resumed_outcome = _recover_worker_outcome(
                request,
                benchflow_root,
                strict=True,
            )
        except Exception as exc:
            raise ResumeMismatchError(
                "interrupted worker evidence cannot be retried in place; "
                "create a new lineage or perform manual adjudication"
            ) from exc
        if resumed_outcome is None:
            raise ResumeMismatchError(
                "interrupted worker evidence has no trustworthy final pointer; "
                "create a new lineage or perform manual adjudication"
            )
        artifact_paths.extend(
            (
                "selected-packages.json",
                "final_prompt.md",
                "execution_package/skillsbench_execution.json",
                "benchflow/request.json",
            )
        )
        prompt_sha256 = prompt.sha256
    else:
        try:
            selected_packages = tuple(
                resolved_by_id[canonical_id] for canonical_id in prepared.selected_canonical_ids
            )
            for package in selected_packages:
                _runtime_folder_binding(
                    package.canonical_id,
                    package.folder_name,
                    label="materialized runtime package",
                )
            _clear_interrupted_directory(runtime_root, "runtime Skills")
            _clear_interrupted_directory(benchflow_root, "BenchFlow artifacts")
            runtime = materialize_runtime_skills(runtime_root, selected_packages)

            selected_payload = {
                "schema_version": 1,
                "key": prepared.key.to_dict(),
                "package_closure_sha256": closure_sha256,
                "selected_canonical_ids": list(prepared.selected_canonical_ids),
                "runtime_names": list(runtime.runtime_names),
                "packages": [package.closure_dict() for package in selected_packages],
            }
            selected_path = slot_root / "selected-packages.json"
            _write_immutable_json(selected_path, selected_payload)
            artifact_paths.append("selected-packages.json")

            prompt = build_final_prompt(prepared.method_prompt, runtime.runtime_names)
            final_prompt_path = slot_root / "final_prompt.md"
            _write_immutable_bytes(final_prompt_path, prompt.prompt.encode("utf-8"))
            artifact_paths.append("final_prompt.md")
            prompt_sha256 = prompt.sha256

            execution_metadata = {
                "schema_version": 1,
                "key": prepared.key.to_dict(),
                "model": prepared.model,
                "reasoning_effort": prepared.reasoning_effort,
                "task_digest": prepared.task_digest,
                "graph_build_id": prepared.graph_build_id,
                "method_prompt_sha256": prepared.prompt_sha256,
                "final_prompt_sha256": prompt.sha256,
                "execution_prompt_sha256": prompt.execution_prompt_sha256,
                "package_closure_sha256": closure_sha256,
                "selected_packages_path": "selected-packages.json",
                "final_prompt_path": "final_prompt.md",
                "runtime_skills_path": "runtime-skills",
                "runtime_names": list(runtime.runtime_names),
            }
            metadata_path = slot_root / "execution_package" / "skillsbench_execution.json"
            _write_immutable_json(metadata_path, execution_metadata)
            artifact_paths.append("execution_package/skillsbench_execution.json")

            request = BenchflowRequest(
                method_id=spec.method_id,
                task_id=task.task_id,
                task_digest=task.digest,
                tasks_dir=tasks_dir,
                jobs_dir=benchflow_root / "jobs",
                runtime_skills_dir=runtime.root,
                prompt_path=final_prompt_path,
                prompt_sha256=prompt.sha256,
                selected_packages_path=selected_path,
                package_closure_path=spec.run_root / "package_closure.json",
                model=spec.model,
                reasoning_effort=spec.reasoning_effort,
                job_name=f"trial-{trial:02d}-{task.task_id}",
                package_closure_sha256=closure_sha256,
            )
            request_path = benchflow_root / "request.json"
            _write_immutable_json(request_path, request.to_dict())
            artifact_paths.append("benchflow/request.json")
        except ResumeMismatchError:
            raise
        except PackageResolutionError as exc:
            raise ResumeMismatchError(
                "selected package integrity changed after execution preflight"
            ) from exc
        except Exception as exc:  # noqa: BLE001 - no worker was launched.
            record = TrialRecord(
                key=prepared.key,
                model=prepared.model,
                reasoning_effort=prepared.reasoning_effort,
                task_digest=prepared.task_digest,
                prompt_sha256=prompt_sha256,
                graph_build_id=prepared.graph_build_id,
                status="execution_failed",
                error=_sanitize_error(exc, secret_values=secret_values),
                selected_canonical_ids=prepared.selected_canonical_ids,
                artifact_paths=tuple(dict.fromkeys(artifact_paths)),
            )
            _write_immutable_json(result_path, record.to_dict())
            return record.status

    worker_error: Exception | None = None
    if resumed_outcome is not None:
        raw_outcome: Any = resumed_outcome
    else:
        try:
            raw_outcome = worker_runner(request)
        except Exception as exc:  # noqa: BLE001 - native artifacts may still be complete.
            worker_error = exc
            raw_outcome = _recover_worker_outcome(request, benchflow_root)
    if not isinstance(raw_outcome, WorkerOutcome):
        recovered = _recover_worker_outcome(request, benchflow_root)
        if recovered is None:
            failure = worker_error or TypeError(
                "worker_runner returned without a complete WorkerOutcome"
            )
            _raise_worker_interruption(
                benchflow_root,
                failure,
                secret_values=secret_values,
            )
        raw_outcome = recovered

    try:
        outcome = WorkerOutcome.from_dict(raw_outcome.to_dict())
        outcome_path = benchflow_root / "worker_outcome.json"
        artifact_paths.append("benchflow/worker_outcome.json")
        progress_artifacts = _validated_worker_progress_artifacts(
            slot_root,
            request,
            outcome,
        )
        attempts, native_artifacts, final_result = _execution_attempts(
            slot_root,
            request,
            outcome,
            secret_values=secret_values,
        )
        _write_immutable_json(
            outcome_path,
            _public_worker_outcome_payload(
                outcome,
                secret_values=secret_values,
            ),
        )
        _write_immutable_json(
            benchflow_root / "native_artifacts.json",
            _native_artifact_manifest_payload(
                slot_root,
                (*progress_artifacts, *native_artifacts),
            ),
        )
        artifact_paths.extend(progress_artifacts)
        artifact_paths.append("benchflow/native_artifacts.json")
        artifact_paths.extend(native_artifacts)
        status = final_result.status
        if status not in {"completed", "execution_failed", "verifier_failed"}:
            raise ValueError(f"unsupported worker terminal status: {status}")
        record = TrialRecord(
            key=prepared.key,
            model=prepared.model,
            reasoning_effort=prepared.reasoning_effort,
            task_digest=prepared.task_digest,
            prompt_sha256=prompt.sha256,
            graph_build_id=prepared.graph_build_id,
            status=status,
            reward=final_result.reward if status == "completed" else None,
            error=(
                _sanitize_optional_message(
                    final_result.error,
                    secret_values=secret_values,
                )
                if status == "execution_failed"
                else None
            ),
            verifier_error=(
                _sanitize_optional_message(
                    final_result.verifier_error,
                    secret_values=secret_values,
                )
                if status == "verifier_failed"
                else None
            ),
            selected_canonical_ids=prepared.selected_canonical_ids,
            attempts=attempts,
            artifact_paths=tuple(dict.fromkeys(artifact_paths)),
        )
    except Exception as exc:  # noqa: BLE001 - post-launch failures are nonterminal.
        _raise_worker_interruption(
            benchflow_root,
            exc,
            secret_values=secret_values,
        )
    _write_immutable_json(result_path, record.to_dict())
    return record.status


def _recover_worker_outcome(
    request: BenchflowRequest,
    benchflow_root: Path,
    *,
    strict: bool = False,
) -> WorkerOutcome | None:
    try:
        for path in (
            benchflow_root / "worker_outcome.json",
            benchflow_root / "worker-cwd" / "outcome.json",
        ):
            if not path.exists() and not path.is_symlink():
                continue
            if path.is_symlink() or not path.is_file():
                raise ValueError("worker outcome recovery path is invalid")
            return WorkerOutcome.from_dict(_read_canonical_json(path, "worker outcome recovery"))

        progress = read_worker_progress(request)
        if progress is None:
            return None
        ordered_results = ordered_native_result_paths(
            request,
            final_result_path=progress.final_result_path,
        )

        parsed_attempts = []
        for relative_value in ordered_results:
            relative = _strict_relative_path(relative_value, "worker progress result path")
            result_path = _native_artifact_path(request.jobs_dir, relative)
            config_path = _native_artifact_path(
                request.jobs_dir,
                relative.with_name("config.json"),
            )
            parsed_attempts.append(parse_native_result(result_path, config_path, request=request))
        final_result = parsed_attempts[-1]
        if final_result.rollout_name != progress.final_rollout_name:
            raise ValueError("worker progress final pointer differs from native result")
        final_relative = ordered_results[-1]
        return WorkerOutcome(
            final_rollout_name=progress.final_rollout_name,
            final_result_path=final_relative,
            final_config_path=(PurePosixPath(final_relative).with_name("config.json").as_posix()),
            all_result_paths=ordered_results,
            result=final_result,
        )
    except (OSError, TypeError, ValueError, RuntimeError, ResumeMismatchError) as exc:
        if strict:
            raise ResumeMismatchError("worker recovery evidence is invalid") from exc
        return None


def _has_worker_model_evidence(benchflow_root: Path) -> bool:
    if not benchflow_root.exists() and not benchflow_root.is_symlink():
        return False
    if benchflow_root.is_symlink() or not benchflow_root.is_dir():
        raise ResumeMismatchError("BenchFlow artifact root is invalid")
    for path in (
        benchflow_root / "worker_progress.json",
        benchflow_root / "worker_outcome.json",
        benchflow_root / "worker-cwd" / "outcome.json",
    ):
        if path.exists() or path.is_symlink():
            return True
    jobs_root = benchflow_root / "jobs"
    if jobs_root.is_symlink():
        raise ResumeMismatchError("BenchFlow jobs root may not be a symlink")
    if not jobs_root.exists():
        return False
    if not jobs_root.is_dir():
        raise ResumeMismatchError("BenchFlow jobs root must be a directory")
    try:
        return any(path.is_file() or path.is_symlink() for path in jobs_root.rglob("*"))
    except OSError as exc:
        raise ResumeMismatchError("cannot inspect interrupted BenchFlow evidence") from exc


def _raise_worker_interruption(
    benchflow_root: Path,
    exc: BaseException,
    *,
    secret_values: Sequence[str],
) -> None:
    error = _sanitize_error(exc, secret_values=secret_values)
    atomic_write_json(
        benchflow_root / "interruption.json",
        {
            "schema_version": 1,
            "status": "interrupted",
            "worker_launched": True,
            "error": error,
        },
    )
    raise RuntimeError(f"worker failed after launch: {error}") from None


def _execution_attempts(
    slot_root: Path,
    request: BenchflowRequest,
    outcome: WorkerOutcome,
    *,
    secret_values: Sequence[str],
) -> tuple[tuple[AttemptRecord, ...], tuple[str, ...], Any]:
    if not outcome.all_result_paths:
        raise ValueError("worker outcome contains no attempts")
    if outcome.final_result_path != outcome.all_result_paths[-1]:
        raise ValueError("final worker result must be the final attempt pointer")
    final_parts = PurePosixPath(outcome.final_result_path).parts
    if len(final_parts) != 3 or final_parts[1] != outcome.final_rollout_name:
        raise ValueError("final result path does not match final_rollout_name")
    scanned_result_paths = ordered_native_result_paths(
        request,
        final_result_path=outcome.final_result_path,
    )
    if scanned_result_paths != outcome.all_result_paths:
        raise ValueError("worker outcome attempt list differs from native job closure")

    attempts: list[AttemptRecord] = []
    artifacts: list[str] = []
    final_result = None
    for attempt_number, relative_value in enumerate(outcome.all_result_paths, start=1):
        relative = _strict_relative_path(relative_value, "worker result path")
        native_result_path = _native_artifact_path(request.jobs_dir, relative)
        native_config_path = _native_artifact_path(
            request.jobs_dir,
            relative.with_name("config.json"),
        )
        parsed = parse_native_result(
            native_result_path,
            native_config_path,
            request=request,
        )
        result_artifact = native_result_path.relative_to(slot_root).as_posix()
        config_artifact = native_config_path.relative_to(slot_root).as_posix()
        artifacts.extend((result_artifact, config_artifact))
        is_final = relative_value == outcome.final_result_path
        completed = is_final and parsed.status == "completed"
        attempt_error = (
            None
            if completed
            else parsed.error
            or parsed.verifier_error
            or ("superseded non-final BenchFlow attempt" if not is_final else None)
            or f"BenchFlow attempt status: {parsed.status}"
        )
        attempts.append(
            AttemptRecord(
                attempt=attempt_number,
                status="completed" if completed else "failed",
                artifact_paths=(result_artifact, config_artifact),
                usage=parsed.usage,
                error=_sanitize_optional_message(
                    attempt_error,
                    secret_values=secret_values,
                ),
            )
        )
        if is_final:
            final_result = parsed
    if final_result is None:
        raise ValueError("final worker result pointer was not parsed")
    expected_config = (
        (request.jobs_dir / _strict_relative_path(outcome.final_result_path, "final result"))
        .with_name("config.json")
        .relative_to(request.jobs_dir)
        .as_posix()
    )
    if outcome.final_config_path != expected_config:
        raise ValueError("final worker config pointer does not match final result")
    if outcome.final_rollout_name != final_result.rollout_name:
        raise ValueError("final rollout pointer does not match native result")
    if _native_result_identity(
        outcome.result,
        secret_values=secret_values,
    ) != _native_result_identity(
        final_result,
        secret_values=secret_values,
    ):
        raise ValueError("worker outcome does not match final native result")
    return tuple(attempts), tuple(artifacts), final_result


def _native_artifact_paths_from_outcome(
    slot_root: Path,
    request: BenchflowRequest,
    outcome: WorkerOutcome,
) -> tuple[str, ...]:
    if not outcome.all_result_paths:
        raise ValueError("worker outcome contains no attempts")
    if outcome.final_result_path != outcome.all_result_paths[-1]:
        raise ValueError("final worker result must be the final attempt pointer")
    artifacts: list[str] = []
    for relative_value in outcome.all_result_paths:
        relative = _strict_relative_path(relative_value, "worker result path")
        result_path = _native_artifact_path(request.jobs_dir, relative)
        config_path = _native_artifact_path(
            request.jobs_dir,
            relative.with_name("config.json"),
        )
        artifacts.extend(
            (
                result_path.relative_to(slot_root).as_posix(),
                config_path.relative_to(slot_root).as_posix(),
            )
        )
    if len(artifacts) != len(set(artifacts)):
        raise ValueError("native artifact paths must be unique")
    return tuple(artifacts)


def _validated_worker_progress_artifacts(
    slot_root: Path,
    request: BenchflowRequest,
    outcome: WorkerOutcome,
) -> tuple[str, ...]:
    progress = read_worker_progress(request)
    if progress is None:
        return ()
    if (
        progress.final_rollout_name != outcome.final_rollout_name
        or progress.final_result_path != outcome.final_result_path
    ):
        raise ValueError("worker progress differs from worker outcome")
    path = worker_progress_path(request)
    relative = path.relative_to(slot_root).as_posix()
    if relative != "benchflow/worker_progress.json":
        raise ValueError("worker progress path differs from the canonical slot path")
    return (relative,)


def _native_artifact_manifest_payload(
    slot_root: Path,
    artifact_paths: Sequence[str],
) -> dict[str, Any]:
    if not artifact_paths or len(artifact_paths) != len(set(artifact_paths)):
        raise ValueError("native artifact paths must be non-empty and unique")
    artifacts = []
    for relative_value in artifact_paths:
        relative = _strict_relative_path(relative_value, "native artifact path")
        path = _native_artifact_path(slot_root, relative)
        if not path.is_file():
            raise ValueError(f"native artifact is missing: {relative_value}")
        artifacts.append(
            {
                "relative_path": relative_value,
                "sha256": bytes_sha256(path.read_bytes()),
            }
        )
    return {
        "schema_version": 1,
        "artifacts": artifacts,
    }


def _validate_native_artifact_manifest(
    slot_root: Path,
    expected_artifact_paths: Sequence[str],
) -> None:
    manifest_path = slot_root / "benchflow" / "native_artifacts.json"
    payload = _read_canonical_json(manifest_path, "native artifact manifest")
    expected = _native_artifact_manifest_payload(
        slot_root,
        expected_artifact_paths,
    )
    if payload != expected:
        raise ValueError("native artifact manifest differs from current evidence bytes")


def _public_worker_outcome_payload(
    outcome: WorkerOutcome,
    *,
    secret_values: Sequence[str],
) -> dict[str, Any]:
    payload = outcome.to_dict()
    result = payload["result"]
    result["error"] = _sanitize_optional_message(
        result["error"],
        secret_values=secret_values,
    )
    result["verifier_error"] = _sanitize_optional_message(
        result["verifier_error"],
        secret_values=secret_values,
    )
    return payload


def _native_result_identity(
    result: Any,
    *,
    secret_values: Sequence[str],
) -> tuple[Any, ...]:
    return (
        result.status,
        result.reward,
        _sanitize_optional_message(result.error, secret_values=secret_values),
        _sanitize_optional_message(result.verifier_error, secret_values=secret_values),
        result.usage,
        result.rollout_name,
    )


def _run_worker_subprocess(
    request: BenchflowRequest,
    *,
    source_env: Mapping[str, str],
) -> WorkerOutcome:
    if not isinstance(source_env, Mapping):
        raise TypeError("source_env must be a mapping")
    worker_root = request.jobs_dir.parent / "worker-cwd"
    _clear_interrupted_directory(worker_root, "worker cwd")
    worker_root.mkdir(parents=True)
    if (worker_root / ".env").exists():
        raise RuntimeError("worker cwd must not contain .env")
    raw_output = worker_root / "outcome.json"
    environment = {
        key: source_env[key]
        for key in _WORKER_ENV_KEYS
        if isinstance(source_env.get(key), str) and source_env[key]
    }
    environment.setdefault("PATH", "/usr/local/bin:/usr/bin:/bin")
    environment["PYTHONPATH"] = _INTERNAL_PYTHONPATH
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "skillfabric_experiments.skillsbench.benchflow_worker",
            "--request",
            str(request.jobs_dir.parent / "request.json"),
            "--output",
            str(raw_output),
        ],
        cwd=worker_root,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raw_diagnostic = completed.stderr.strip() or completed.stdout.strip()
        diagnostic = _sanitize_message(
            raw_diagnostic,
            secret_values=_validated_secret_values(
                tuple(
                    source_env[key]
                    for key in _WORKER_SECRET_ENV_KEYS
                    if isinstance(source_env.get(key), str) and source_env[key]
                )
            ),
        )
        detail = f": {diagnostic}" if diagnostic else ""
        raise RuntimeError(f"BenchFlow worker exited with {completed.returncode}{detail}")
    return WorkerOutcome.from_dict(_read_json(raw_output, "worker outcome"))

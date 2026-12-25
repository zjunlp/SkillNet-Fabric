from __future__ import annotations

import fcntl
import os
import stat
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from skillfabric_experiments.core.artifacts import atomic_write_bytes, file_sha256, json_bytes
from skillfabric_experiments.skillsbench.identity import validate_canonical_id
from skillfabric_experiments.skillsbench.models import PreparedTrial, TrialRecord
from skillfabric_experiments.skillsbench.packages import (
    PackageIntegrityError,
    load_package_catalog,
    normalize_sha256,
    resolve_package_batch,
    validate_closure_package_record,
    write_closure_report,
)
from skillfabric_experiments.skillsbench.state import (
    SlotClaimUnavailable,
    _ensure_run_manifest,
    _read_canonical_json,
    _read_prepared,
    _read_trial_record,
    _slot_process_claim,
    _StateStore,
    _validated_roster,
    _validated_selection_manifest,
    _write_immutable_json,
    _write_state_summary,
)
from skillfabric_experiments.skillsbench.workspace import ResumeMismatchError, RunSpec


def package_check_run(
    spec: RunSpec,
    tasks: Sequence[Any],
    *,
    package_store: str | Path,
    graph_skill_digests: Mapping[str, str],
    freeze_missing: bool = False,
) -> dict[str, Any]:
    """Resolve the package closure under one persistent process lock."""

    if not isinstance(graph_skill_digests, Mapping):
        raise TypeError("graph_skill_digests must be a mapping")
    with _package_check_process_lock(spec.run_root):
        return _package_check_run_locked(
            spec,
            tasks,
            freeze_missing=freeze_missing,
            package_store=package_store,
            graph_skill_digests=graph_skill_digests,
        )


def _package_check_run_locked(
    spec: RunSpec,
    tasks: Sequence[Any],
    *,
    package_store: str | Path,
    graph_skill_digests: Mapping[str, str],
    freeze_missing: bool = False,
) -> dict[str, Any]:
    """Resolve the unique package closure selected by all prepared slots."""

    roster = _validated_roster(tasks)
    _ensure_run_manifest(spec, roster)
    _validated_selection_manifest(spec, roster)

    all_prepared_slots: list[tuple[Any, int, PreparedTrial]] = []
    prepared_slots: list[tuple[Any, int, PreparedTrial]] = []
    prepared_result_paths: list[Path] = []
    for task in roster:
        for trial in spec.trial_slots:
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
                result_path = slot_root / "result.json"
                if result_path.exists() or result_path.is_symlink():
                    prepared_result_paths.append(result_path)
                    result = _read_trial_record(
                        result_path,
                        spec=spec,
                        task=task,
                        trial=trial,
                    )
                    if not result.is_terminal:
                        raise ResumeMismatchError(
                            f"package check found nonterminal result: {result_path}"
                        )
                    continue
                prepared_slots.append((task, trial, prepared))

    frozen = _validated_frozen_package_closure(
        spec,
        all_prepared_slots,
        graph_skill_digests=graph_skill_digests,
    )
    if frozen is not None:
        _resolved, unresolved = _resolve_frozen_package_store(
            frozen,
            package_store=package_store,
            graph_skill_digests=graph_skill_digests,
        )
        report = _record_package_resolution_failures(
            spec,
            roster,
            all_prepared_slots,
            frozen=frozen,
            unresolved_canonical_ids=unresolved,
        )
        return report if report is not None else frozen.report

    if prepared_result_paths:
        raise ResumeMismatchError(
            "prepared terminal result exists before a complete package closure freeze: "
            f"{prepared_result_paths[0]}"
        )
    missing_report_path = spec.run_root / "missing_packages.json"
    if missing_report_path.exists() or missing_report_path.is_symlink():
        raise ResumeMismatchError("missing package report exists before a complete closure freeze")

    canonical_ids = tuple(
        sorted(
            {
                canonical_id
                for _, _, prepared in prepared_slots
                for canonical_id in prepared.selected_canonical_ids
            }
        )
    )
    try:
        catalog = load_package_catalog(package_store)
    except FileNotFoundError:
        catalog = None
    if catalog is None:
        resolved = []
        unresolved = list(canonical_ids)
    elif canonical_ids:
        initial = resolve_package_batch(catalog, canonical_ids, graph_skill_digests)
        resolved = list(initial.resolved)
        unresolved = list(initial.unresolved_canonical_ids)
    else:
        resolved = []
        unresolved = []

    if catalog is not None and resolved:
        previous_by_id = {package.canonical_id: package for package in resolved}
        current = resolve_package_batch(
            catalog,
            tuple(previous_by_id),
            graph_skill_digests,
        )
        for package in current.resolved:
            if package.closure_dict() != previous_by_id[package.canonical_id].closure_dict():
                raise PackageIntegrityError(
                    f"package changed during closure check: {package.canonical_id}"
                )
        resolved = list(current.resolved)
        unresolved = sorted({*unresolved, *current.unresolved_canonical_ids})

    if unresolved:
        state = _StateStore(spec, roster)
        report = write_closure_report(
            spec.run_root,
            canonical_ids,
            resolved,
            unresolved,
            freeze_missing=freeze_missing,
        )
        if freeze_missing:
            # Missing packages in a frozen catalog yield zero at execution time.
            return report
        missing = set(unresolved)
        for task, trial, prepared in prepared_slots:
            if missing.intersection(prepared.selected_canonical_ids):
                state.update(task.task_id, trial, "awaiting_materialization")
        _write_state_summary(spec, roster, state)
        return report

    state = _StateStore(spec, roster)
    report = write_closure_report(
        spec.run_root,
        canonical_ids,
        resolved,
        (),
    )
    _write_state_summary(spec, roster, state)
    return report


@contextmanager
def _package_check_process_lock(run_root: Path) -> Iterator[None]:
    root = Path(os.path.abspath(Path(run_root).expanduser()))
    if not root.name:
        raise ResumeMismatchError(f"package-check run root is invalid: {root}")
    parent = root.parent
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW
    try:
        parent_descriptor = os.open(parent, directory_flags)
    except OSError as exc:
        raise ResumeMismatchError(f"package-check namespace parent is invalid: {parent}") from exc
    parent_stat = os.fstat(parent_descriptor)
    parent_locked = False
    lock_descriptor: int | None = None
    lock_locked = False
    root_descriptor: int | None = None
    try:
        try:
            fcntl.flock(parent_descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            parent_locked = True
        except BlockingIOError as exc:
            raise SlotClaimUnavailable(
                f"package-check namespace is already claimed: {parent}"
            ) from exc
        lock_flags = os.O_CREAT | os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW
        try:
            lock_descriptor = os.open(
                ".package-check.lock",
                lock_flags,
                0o600,
                dir_fd=parent_descriptor,
            )
        except OSError as exc:
            raise ResumeMismatchError(f"cannot open package-check lock: {parent}") from exc
        lock_stat = os.fstat(lock_descriptor)
        if not stat.S_ISREG(lock_stat.st_mode) or lock_stat.st_nlink != 1:
            raise ResumeMismatchError(f"package-check lock is not a private regular file: {parent}")
        try:
            fcntl.flock(lock_descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            lock_locked = True
        except BlockingIOError as exc:
            raise SlotClaimUnavailable(f"package-check lock is already claimed: {parent}") from exc
        try:
            root_descriptor = os.open(
                root.name,
                directory_flags,
                dir_fd=parent_descriptor,
            )
        except OSError as exc:
            raise ResumeMismatchError(f"package-check run root is invalid: {root}") from exc
        root_stat = os.fstat(root_descriptor)
        _validate_package_check_namespace(
            parent,
            parent_descriptor,
            parent_stat,
            root.name,
            root_stat,
            lock_stat,
        )
        try:
            yield
        finally:
            _validate_package_check_namespace(
                parent,
                parent_descriptor,
                parent_stat,
                root.name,
                root_stat,
                lock_stat,
            )
    finally:
        if root_descriptor is not None:
            os.close(root_descriptor)
        if lock_descriptor is not None:
            try:
                if lock_locked:
                    fcntl.flock(lock_descriptor, fcntl.LOCK_UN)
            finally:
                os.close(lock_descriptor)
        try:
            if parent_locked:
                fcntl.flock(parent_descriptor, fcntl.LOCK_UN)
        finally:
            os.close(parent_descriptor)


def _validate_package_check_namespace(
    parent: Path,
    parent_descriptor: int,
    parent_stat: os.stat_result,
    root_name: str,
    root_stat: os.stat_result,
    lock_stat: os.stat_result,
) -> None:
    try:
        named_parent = os.stat(parent, follow_symlinks=False)
        named_root = os.stat(
            root_name,
            dir_fd=parent_descriptor,
            follow_symlinks=False,
        )
        named_lock = os.stat(
            ".package-check.lock",
            dir_fd=parent_descriptor,
            follow_symlinks=False,
        )
    except OSError as exc:
        raise ResumeMismatchError("package-check namespace identity changed") from exc
    if (
        not stat.S_ISDIR(named_parent.st_mode)
        or (named_parent.st_dev, named_parent.st_ino) != (parent_stat.st_dev, parent_stat.st_ino)
        or not stat.S_ISDIR(named_root.st_mode)
        or (named_root.st_dev, named_root.st_ino) != (root_stat.st_dev, root_stat.st_ino)
        or not stat.S_ISREG(named_lock.st_mode)
        or named_lock.st_nlink != 1
        or (named_lock.st_dev, named_lock.st_ino) != (lock_stat.st_dev, lock_stat.st_ino)
    ):
        raise ResumeMismatchError("package-check namespace identity changed")


@dataclass(frozen=True, slots=True)
class _FrozenPackageClosure:
    payload: Mapping[str, Any]
    report: Mapping[str, Any]
    sha256: str
    records_by_id: Mapping[str, Mapping[str, str]]


def _validated_frozen_package_closure(
    spec: RunSpec,
    prepared_slots: Sequence[tuple[Any, int, PreparedTrial]],
    *,
    graph_skill_digests: Mapping[str, str],
) -> _FrozenPackageClosure | None:
    closure_path = spec.run_root / "package_closure.json"
    if not closure_path.exists() and not closure_path.is_symlink():
        return None
    if closure_path.is_symlink() or not closure_path.is_file():
        raise ResumeMismatchError("frozen package closure is missing or invalid")

    expected_ids = tuple(
        sorted(
            {
                canonical_id
                for _, _, prepared in prepared_slots
                for canonical_id in prepared.selected_canonical_ids
            }
        )
    )
    try:
        closure = _read_canonical_json(closure_path, "frozen package closure")
        fields = {"schema_version", "canonical_ids", "package_count", "packages"}
        missing = closure.get("unresolved_canonical_ids", [])
        if missing:
            fields.add("unresolved_canonical_ids")
        available = [key for key in expected_ids if key not in set(missing)]
        if (
            set(closure) != fields
            or missing != sorted(set(expected_ids) - set(available))
            or closure.get("schema_version") != 1
            or isinstance(closure.get("schema_version"), bool)
            or closure.get("canonical_ids") != list(expected_ids)
            or closure.get("package_count") != len(available)
            or isinstance(closure.get("package_count"), bool)
            or not isinstance(closure.get("packages"), list)
            or len(closure["packages"]) != len(available)
        ):
            raise ValueError("frozen package closure schema or selection differs")
        records: list[dict[str, str]] = []
        records_by_id: dict[str, dict[str, str]] = {}
        for index, value in enumerate(closure["packages"]):
            record = validate_closure_package_record(
                value,
                label=f"frozen package closure record {index}",
            )
            canonical_id = record["canonical_id"]
            if canonical_id in records_by_id:
                raise ValueError("frozen package closure contains duplicate canonical IDs")
            records.append(record)
            records_by_id[canonical_id] = record
        if [record["canonical_id"] for record in records] != available:
            raise ValueError("frozen package closure record order differs from selection")
        for canonical_id, record in records_by_id.items():
            if canonical_id not in graph_skill_digests:
                continue
            graph_digest = normalize_sha256(
                graph_skill_digests[canonical_id],
                label=f"graph content digest for {canonical_id}",
            )
            if graph_digest != record["skill_md_sha256"]:
                raise ValueError("frozen package closure differs from graph content digests")
        closure_sha256 = file_sha256(closure_path)
        report = _read_canonical_json(
            spec.run_root / "closure_report.json",
            "frozen package closure report",
        )
        expected_report = {
            "schema_version": 1,
            "status": "partial" if missing else "resolved",
            "frozen": True,
            "canonical_ids": list(expected_ids),
            "resolved": records,
            "unresolved_canonical_ids": missing,
            "package_closure_sha256": closure_sha256,
        }
        if report != expected_report:
            raise ValueError("frozen package closure report differs")
    except (FileNotFoundError, OSError, TypeError, ValueError) as exc:
        raise ResumeMismatchError("frozen package closure is invalid") from exc
    return _FrozenPackageClosure(
        payload=closure,
        report=report,
        sha256=closure_sha256,
        records_by_id=records_by_id,
    )


def _resolve_frozen_package_store(
    frozen: _FrozenPackageClosure,
    *,
    package_store: str | Path,
    graph_skill_digests: Mapping[str, str],
) -> tuple[tuple[Any, ...], tuple[str, ...]]:
    missing = tuple(frozen.payload.get("unresolved_canonical_ids", ()))
    canonical_ids = tuple(frozen.records_by_id)
    if not canonical_ids:
        return (), missing
    try:
        catalog = load_package_catalog(package_store)
    except FileNotFoundError:
        return (), (*canonical_ids, *missing)
    except (PackageIntegrityError, ValueError) as exc:
        raise ResumeMismatchError("frozen package store integrity validation failed") from exc

    try:
        result = resolve_package_batch(catalog, canonical_ids, graph_skill_digests)
        for package in result.resolved:
            canonical_id = package.canonical_id
            if package.closure_dict() != frozen.records_by_id[canonical_id]:
                raise PackageIntegrityError(
                    f"package record drift after closure freeze: {canonical_id}"
                )
    except (PackageIntegrityError, ValueError) as exc:
        raise ResumeMismatchError("frozen package store integrity validation failed") from exc
    return result.resolved, (*result.unresolved_canonical_ids, *missing)


def _missing_package_report(
    frozen: _FrozenPackageClosure,
    failures: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    affected_slots = sorted(
        (dict(item) for item in failures),
        key=lambda item: (item["task_id"], item["trial"]),
    )
    unresolved = sorted(
        {
            canonical_id
            for item in affected_slots
            for canonical_id in item["unresolved_canonical_ids"]
        }
    )
    return {
        "schema_version": 2,
        "status": "package_resolution_failed",
        "frozen": True,
        "package_closure_sha256": frozen.sha256,
        "requested_canonical_ids": list(frozen.payload["canonical_ids"]),
        "unresolved_canonical_ids": unresolved,
        "affected_slots": affected_slots,
    }


def _validate_missing_package_report(
    payload: Mapping[str, Any],
    *,
    spec: RunSpec,
    prepared_slots: Sequence[tuple[Any, int, PreparedTrial]],
    frozen: _FrozenPackageClosure,
) -> Mapping[tuple[str, int], Mapping[str, Any]]:
    fields = {
        "schema_version",
        "status",
        "frozen",
        "package_closure_sha256",
        "requested_canonical_ids",
        "unresolved_canonical_ids",
        "affected_slots",
    }
    if set(payload) != fields:
        raise ResumeMismatchError("missing package report uses an invalid schema")
    unresolved = payload.get("unresolved_canonical_ids")
    affected_slots = payload.get("affected_slots")
    if (
        payload.get("schema_version") != 2
        or payload.get("status") != "package_resolution_failed"
        or payload.get("frozen") is not True
        or payload.get("package_closure_sha256") != frozen.sha256
        or payload.get("requested_canonical_ids") != list(frozen.payload["canonical_ids"])
        or not isinstance(unresolved, list)
        or not unresolved
        or any(not isinstance(item, str) for item in unresolved)
        or unresolved != sorted(set(unresolved))
        or not isinstance(affected_slots, list)
        or not affected_slots
    ):
        raise ResumeMismatchError("missing package report is invalid")
    prepared_by_key = {(task.task_id, trial): prepared for task, trial, prepared in prepared_slots}
    failures_by_key: dict[tuple[str, int], Mapping[str, Any]] = {}
    try:
        for index, item in enumerate(affected_slots):
            item_fields = {
                "task_id",
                "trial",
                "method_id",
                "selected_canonical_ids",
                "unresolved_canonical_ids",
            }
            if not isinstance(item, dict) or set(item) != item_fields:
                raise ValueError(f"affected slot {index} uses an invalid schema")
            task_id = item["task_id"]
            trial = item["trial"]
            if not isinstance(task_id, str) or type(trial) is not int:
                raise ValueError(f"affected slot {index} identity is invalid")
            key = (task_id, trial)
            prepared = prepared_by_key.get(key)
            if prepared is None or key in failures_by_key:
                raise ValueError(f"affected slot {index} is absent or duplicated")
            selected = item["selected_canonical_ids"]
            affected = item["unresolved_canonical_ids"]
            if (
                item["method_id"] != spec.method_id
                or selected != list(prepared.selected_canonical_ids)
                or not isinstance(affected, list)
                or not affected
                or affected
                != [
                    canonical_id
                    for canonical_id in prepared.selected_canonical_ids
                    if canonical_id in affected
                ]
                or len(set(affected)) != len(affected)
            ):
                raise ValueError(f"affected slot {index} selection is invalid")
            for canonical_id in affected:
                validate_canonical_id(
                    canonical_id,
                    label=f"affected slot {index} unresolved canonical ID",
                )
            failures_by_key[key] = item
    except ValueError as exc:
        raise ResumeMismatchError("missing package report contains invalid slot evidence") from exc
    expected = _missing_package_report(
        frozen,
        tuple(failures_by_key.values()),
    )
    if dict(payload) != expected:
        raise ResumeMismatchError("missing package report differs from original selection")
    return failures_by_key


def _package_failure_record(
    prepared: PreparedTrial,
    unresolved_canonical_ids: Sequence[str],
) -> TrialRecord:
    unresolved = set(unresolved_canonical_ids)
    affected = tuple(
        canonical_id
        for canonical_id in prepared.selected_canonical_ids
        if canonical_id in unresolved
    )
    if not affected:
        raise ValueError("package failure slot has no unresolved selected IDs")
    return TrialRecord(
        key=prepared.key,
        model=prepared.model,
        reasoning_effort=prepared.reasoning_effort,
        task_digest=prepared.task_digest,
        prompt_sha256=prepared.prompt_sha256,
        graph_build_id=prepared.graph_build_id,
        status="package_resolution_failed",
        error="unresolved selected package IDs: " + ", ".join(affected),
        selected_canonical_ids=prepared.selected_canonical_ids,
        artifact_paths=("missing_packages.json",),
    )


def _validate_package_failure_evidence(
    spec: RunSpec,
    prepared_slots: Sequence[tuple[Any, int, PreparedTrial]],
    failed_slots: Sequence[tuple[Any, int, PreparedTrial, TrialRecord]],
    *,
    frozen: _FrozenPackageClosure,
) -> None:
    report_path = spec.run_root / "missing_packages.json"
    if not failed_slots and not report_path.exists() and not report_path.is_symlink():
        return
    try:
        payload = _read_canonical_json(
            report_path,
            "missing package report",
        )
        failures_by_key = _validate_missing_package_report(
            payload,
            spec=spec,
            prepared_slots=prepared_slots,
            frozen=frozen,
        )
        failed_by_key = {
            (task.task_id, trial): (task, trial, prepared, actual)
            for task, trial, prepared, actual in failed_slots
        }
        if set(failed_by_key) != set(failures_by_key):
            raise ValueError("package failure results differ from missing package report slots")
        for task, trial, prepared, actual in failed_slots:
            evidence = failures_by_key[(task.task_id, trial)]
            expected = _package_failure_record(
                prepared,
                evidence["unresolved_canonical_ids"],
            )
            result_path = spec.run_root / f"trial-{trial:02d}" / task.task_id / "result.json"
            if actual != expected or result_path.read_bytes() != json_bytes(expected.to_dict()):
                raise ValueError(
                    "package failure result differs from missing package report: "
                    f"trial-{trial:02d}/{task.task_id}"
                )
    except (OSError, TypeError, ValueError, ResumeMismatchError) as exc:
        raise ResumeMismatchError("package failure evidence is missing or invalid") from exc


def _record_package_resolution_failures(
    spec: RunSpec,
    roster: tuple[Any, ...],
    prepared_slots: Sequence[tuple[Any, int, PreparedTrial]],
    *,
    frozen: _FrozenPackageClosure,
    unresolved_canonical_ids: Sequence[str],
) -> dict[str, Any] | None:
    report_path = spec.run_root / "missing_packages.json"
    existing_failed_slots: list[tuple[Any, int, PreparedTrial, TrialRecord]] = []
    for task, trial, prepared in prepared_slots:
        result_path = spec.run_root / f"trial-{trial:02d}" / task.task_id / "result.json"
        if not result_path.exists() and not result_path.is_symlink():
            continue
        actual = _read_trial_record(
            result_path,
            spec=spec,
            task=task,
            trial=trial,
        )
        if actual.status == "package_resolution_failed":
            existing_failed_slots.append((task, trial, prepared, actual))

    failures: list[dict[str, Any]] = []
    if report_path.exists() or report_path.is_symlink():
        payload = _read_canonical_json(report_path, "missing package report")
        _validate_missing_package_report(
            payload,
            spec=spec,
            prepared_slots=prepared_slots,
            frozen=frozen,
        )
        failures.extend(dict(item) for item in payload["affected_slots"])

    failure_keys = {(item["task_id"], item["trial"]) for item in failures}
    unresolved = set(unresolved_canonical_ids)
    for task, trial, prepared in prepared_slots:
        key = (task.task_id, trial)
        if key in failure_keys:
            continue
        result_path = spec.run_root / f"trial-{trial:02d}" / task.task_id / "result.json"
        if result_path.exists() or result_path.is_symlink():
            continue
        affected = [
            canonical_id
            for canonical_id in prepared.selected_canonical_ids
            if canonical_id in unresolved
        ]
        if not affected:
            continue
        failures.append(
            {
                "task_id": task.task_id,
                "trial": trial,
                "method_id": spec.method_id,
                "selected_canonical_ids": list(prepared.selected_canonical_ids),
                "unresolved_canonical_ids": affected,
            }
        )
        failure_keys.add(key)

    if not failures:
        if existing_failed_slots:
            _validate_package_failure_evidence(
                spec,
                prepared_slots,
                existing_failed_slots,
                frozen=frozen,
            )
        return None
    report = _missing_package_report(frozen, failures)
    failures_by_key = {(item["task_id"], item["trial"]): item for item in report["affected_slots"]}
    existing_failure_keys = {
        (task.task_id, trial) for task, trial, _prepared, _actual in existing_failed_slots
    }
    if not existing_failure_keys <= set(failures_by_key):
        raise ResumeMismatchError("package failure evidence is missing or invalid")

    slots_by_key = {
        (task.task_id, trial): (task, trial, prepared) for task, trial, prepared in prepared_slots
    }
    claim_roots = []
    for key in failures_by_key:
        task, trial, _prepared = slots_by_key[key]
        result_path = spec.run_root / f"trial-{trial:02d}" / task.task_id / "result.json"
        if not result_path.exists() and not result_path.is_symlink():
            claim_roots.append(result_path.parent)

    with _package_failure_slot_claims(claim_roots):
        _validate_failure_publication_snapshot(
            spec,
            prepared_slots,
            failures_by_key,
        )
        encoded_report = json_bytes(report)
        if (
            not report_path.exists()
            or report_path.is_symlink()
            or report_path.read_bytes() != encoded_report
        ):
            atomic_write_bytes(report_path, encoded_report)

        for key, evidence in failures_by_key.items():
            task, trial, prepared = slots_by_key[key]
            expected = _package_failure_record(prepared, evidence["unresolved_canonical_ids"])
            result_path = spec.run_root / f"trial-{trial:02d}" / task.task_id / "result.json"
            try:
                _write_immutable_json(result_path, expected.to_dict())
            except ResumeMismatchError as exc:
                raise ResumeMismatchError("package failure evidence is missing or invalid") from exc

    failed_slots = _package_failure_result_slots(spec, prepared_slots)

    _validate_package_failure_evidence(
        spec,
        prepared_slots,
        failed_slots,
        frozen=frozen,
    )
    current_state = _StateStore(spec, roster)
    _write_state_summary(spec, roster, current_state)
    return report


@contextmanager
def _package_failure_slot_claims(slot_roots: Sequence[Path]) -> Iterator[None]:
    unique_roots = sorted({Path(root) for root in slot_roots}, key=lambda path: path.as_posix())
    with ExitStack() as stack:
        for root in unique_roots:
            stack.enter_context(_slot_process_claim(root))
        yield


def _validate_failure_publication_snapshot(
    spec: RunSpec,
    prepared_slots: Sequence[tuple[Any, int, PreparedTrial]],
    failures_by_key: Mapping[tuple[str, int], Mapping[str, Any]],
) -> None:
    prepared_by_key = {
        (task.task_id, trial): (task, trial, prepared) for task, trial, prepared in prepared_slots
    }
    for key, (task, trial, prepared) in prepared_by_key.items():
        result_path = spec.run_root / f"trial-{trial:02d}" / task.task_id / "result.json"
        if not result_path.exists() and not result_path.is_symlink():
            continue
        actual = _read_trial_record(
            result_path,
            spec=spec,
            task=task,
            trial=trial,
        )
        evidence = failures_by_key.get(key)
        if actual.status != "package_resolution_failed":
            if evidence is not None:
                raise ResumeMismatchError("package failure publication raced a terminal slot")
            continue
        if evidence is None:
            raise ResumeMismatchError("package failure evidence is missing or invalid")
        expected = _package_failure_record(prepared, evidence["unresolved_canonical_ids"])
        if actual != expected or result_path.read_bytes() != json_bytes(expected.to_dict()):
            raise ResumeMismatchError("package failure evidence is missing or invalid")


def _package_failure_result_slots(
    spec: RunSpec,
    prepared_slots: Sequence[tuple[Any, int, PreparedTrial]],
) -> list[tuple[Any, int, PreparedTrial, TrialRecord]]:
    failed_slots = []
    for task, trial, prepared in prepared_slots:
        result_path = spec.run_root / f"trial-{trial:02d}" / task.task_id / "result.json"
        if not result_path.exists() and not result_path.is_symlink():
            continue
        actual = _read_trial_record(
            result_path,
            spec=spec,
            task=task,
            trial=trial,
        )
        if actual.status == "package_resolution_failed":
            failed_slots.append((task, trial, prepared, actual))
    return failed_slots

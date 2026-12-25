"""Average SkillsBench scores by task, counting failed trials as zero."""

from __future__ import annotations

import json
import math
import os
import posixpath
import random
import stat
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from skillfabric_experiments.core.artifacts import (
    atomic_write_json,
    bytes_sha256,
    is_sha256_digest,
    json_bytes,
)
from skillfabric_experiments.skillsbench.config import (
    BOOTSTRAP_CONFIDENCE_LEVEL,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    RUN_MANIFEST_SCHEMA_VERSION,
    RUN_MANIFEST_SUPPORTED_FIELD_SETS,
    TASK_COUNT,
    TRIAL_SLOTS,
    condition_spec,
)
from skillfabric_experiments.skillsbench.models import TrialRecord

SCHEMA_VERSION = 1
TERMINAL_RESULTS_SCHEMA_VERSION = 3
_SUPPORTED_TERMINAL_RESULTS_SCHEMA_VERSIONS = frozenset({2, 3})
_DIFFICULTIES = ("easy", "medium", "hard")
_EXCLUDED_SLOT_LOCKS = frozenset({".prepare.lock", ".execute.lock"})
_TERMINAL_FAILURES = frozenset(
    {
        "route_failed",
        "package_resolution_failed",
        "planning_failed",
        "execution_failed",
        "verifier_failed",
    }
)
_NONTERMINAL = frozenset(
    {
        "pending",
        "preparing",
        "prepared",
        "awaiting",
        "awaiting_materialization",
        "executing",
        "running",
    }
)


@dataclass(frozen=True)
class _TerminalResultClosure:
    result_digests: Mapping[str, str]
    run_identity: Mapping[str, Any]


def aggregate_run(
    run_root: str | Path,
    tasks: Sequence[Any] | Mapping[str, Any],
    *,
    bootstrap_samples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Aggregate one sealed SkillsBench run."""

    if type(bootstrap_samples) is not int or bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be a positive integer")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    roster = _task_roster(tasks)
    root = Path(run_root).expanduser()
    if root.is_symlink():
        raise ValueError(f"run root may not be a symlink: {root}")
    root = root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"run root does not exist: {root}")
    manifest_path = root / "run_manifest.json"
    formal_layout = (
        manifest_path.exists()
        or manifest_path.is_symlink()
        or any((root / f"trial-{slot:02d}").exists() for slot in TRIAL_SLOTS)
    )
    if formal_layout:
        if manifest_path.is_symlink() or not manifest_path.is_file():
            raise ValueError("formal run is missing run_manifest.json")
        if len(roster) != TASK_COUNT:
            raise ValueError(f"formal run must contain exactly {TASK_COUNT} tasks")
    terminal_closure = _load_terminal_result_manifest(root, roster) if formal_layout else None
    formal_identity = dict(terminal_closure.run_identity) if terminal_closure is not None else None
    if formal_identity is not None and len(roster) != TASK_COUNT:
        raise ValueError(f"formal run must contain exactly {TASK_COUNT} tasks")
    trial_slots = (
        tuple(formal_identity["trial_slots"]) if formal_identity is not None else TRIAL_SLOTS
    )
    terminal_manifest = terminal_closure.result_digests if terminal_closure is not None else None

    consumed: set[Path] = set()
    task_rows: list[dict[str, Any]] = []
    for task_id, difficulty, task_digest in roster:
        scores: list[float] = []
        statuses: list[str] = []
        for slot in trial_slots:
            path = _terminal_result_path(
                root,
                task_id,
                slot,
                formal_layout=formal_layout,
            )
            consumed.add(path)
            status, score = _read_terminal_result(
                path,
                task_id=task_id,
                slot=slot,
                formal_layout=formal_layout,
                formal_identity=formal_identity,
                task_digest=task_digest,
                expected_sha256=(
                    terminal_manifest[path.relative_to(root).as_posix()]
                    if terminal_manifest is not None
                    else None
                ),
            )
            statuses.append(status)
            scores.append(score)
        task_rows.append(
            {
                "task_id": task_id,
                "difficulty": difficulty,
                "trial_scores": scores,
                "trial_statuses": statuses,
                "mean": _mean(scores),
            }
        )

    discovered = {
        path for path in root.glob("*/*/result.json") if path.is_file() or path.is_symlink()
    }
    extras = sorted(discovered - consumed)
    if extras:
        relative = ", ".join(path.relative_to(root).as_posix() for path in extras)
        raise ValueError(f"unexpected terminal result outside exact roster: {relative}")
    aggregates = summarize_tasks(task_rows, bootstrap_samples, seed)
    status_counts = Counter(status for row in task_rows for status in row["trial_statuses"])
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_identity": formal_identity,
        "task_count": len(task_rows),
        "trial_slots": list(trial_slots),
        "terminal_result_count": len(task_rows) * len(trial_slots),
        "status_counts": dict(sorted(status_counts.items())),
        "bootstrap": {
            "confidence_level": BOOTSTRAP_CONFIDENCE_LEVEL,
            "resamples": bootstrap_samples,
            "seed": seed,
            "unit": "task",
        },
        "aggregates": aggregates,
        "tasks": task_rows,
    }
    atomic_write_json(root / "aggregate.json", report)
    return report


def publish_terminal_result_manifest(
    run_root: str | Path,
    tasks: Sequence[Any] | Mapping[str, Any],
) -> dict[str, Any]:
    """Record digests of run inputs and terminal trial files for aggregation."""

    root = Path(run_root).expanduser()
    if root.is_symlink():
        raise ValueError(f"run root may not be a symlink: {root}")
    root = root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"run root does not exist: {root}")
    roster = _task_roster(tasks)
    manifest_bytes = _read_regular_path(root / "run_manifest.json", label="run manifest")
    run_identity = _load_formal_manifest(manifest_bytes, roster)
    trial_slots = tuple(run_identity["trial_slots"])
    required = {
        "run_manifest_sha256": root / "run_manifest.json",
        "selection_manifest_sha256": root / "selection_manifest.json",
        "package_closure_sha256": root / "package_closure.json",
    }
    source_digests = {
        label: _digest_direct_file(root, path.name, label=label) for label, path in required.items()
    }
    preparation_task_ids = (
        tuple(task_id for task_id, _, _ in roster)
        if run_identity["method_id"] == "skillfabric"
        else ()
    )
    run_evidence = _capture_run_evidence(
        root,
        preparation_task_ids=preparation_task_ids,
    )
    slots = _capture_slots(
        root,
        roster,
        trial_slots,
        schema_version=TERMINAL_RESULTS_SCHEMA_VERSION,
    )
    payload = {
        "schema_version": TERMINAL_RESULTS_SCHEMA_VERSION,
        **source_digests,
        "run_evidence": run_evidence,
        "slot_count": len(slots),
        "slots": slots,
    }
    _write_immutable_json(root / "terminal_results.json", payload)
    return payload


def validate_terminal_result_manifest(
    run_root: str | Path,
    tasks: Sequence[Any] | Mapping[str, Any],
    *,
    expected_identity: Mapping[str, Any] | None = None,
    expected_parent_run_id: str | None = None,
) -> dict[str, str]:
    """Verify the terminal result manifest and return the trial result digests."""

    root = Path(run_root).expanduser()
    if root.is_symlink():
        raise ValueError(f"run root may not be a symlink: {root}")
    root = root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"run root does not exist: {root}")
    roster = _task_roster(tasks)
    closure = _load_terminal_result_manifest(
        root,
        roster,
        expected_identity=expected_identity,
        expected_parent_run_id=expected_parent_run_id,
    )
    return dict(closure.result_digests)


def _task_roster(
    tasks: Sequence[Any] | Mapping[str, Any],
) -> list[tuple[str, str, str | None]]:
    if isinstance(tasks, Mapping):
        raw_items: Sequence[Any] = [
            {"task_id": task_id, "difficulty": difficulty} for task_id, difficulty in tasks.items()
        ]
    elif isinstance(tasks, Sequence) and not isinstance(tasks, (str, bytes)):
        raw_items = tasks
    else:
        raise TypeError("tasks must be a sequence or task-to-difficulty mapping")
    roster: list[tuple[str, str, str | None]] = []
    for item in raw_items:
        if isinstance(item, Mapping):
            task_id = item.get("task_id", item.get("name"))
            difficulty = item.get("difficulty")
            digest = item.get("digest")
        else:
            task_id = getattr(item, "task_id", None)
            difficulty = getattr(item, "difficulty", None)
            digest = getattr(item, "digest", None)
        if (
            not isinstance(task_id, str)
            or not task_id
            or task_id != task_id.strip()
            or task_id in {".", ".."}
            or "/" in task_id
            or "\\" in task_id
        ):
            raise ValueError("task_id must be a safe first-level directory name")
        if not isinstance(difficulty, str) or difficulty.lower() not in _DIFFICULTIES:
            raise ValueError(f"invalid task difficulty for {task_id}")
        if digest is not None and not is_sha256_digest(digest):
            raise ValueError(f"invalid task digest for {task_id}")
        roster.append((task_id, difficulty.lower(), digest))
    if not roster:
        raise ValueError("task roster must not be empty")
    task_ids = [task_id for task_id, _, _ in roster]
    if len(task_ids) != len(set(task_ids)):
        raise ValueError("task roster contains duplicate task IDs")
    return sorted(roster)


def _terminal_result_path(
    root: Path,
    task_id: str,
    slot: int,
    *,
    formal_layout: bool,
) -> Path:
    trial_names = (
        (f"trial-{slot:02d}",)
        if formal_layout
        else (
            str(slot),
            f"{slot:02d}",
            f"trial-{slot}",
            f"run-{slot:02d}",
            f"run-{slot}",
        )
    )
    candidates = [root / trial_name / task_id / "result.json" for trial_name in trial_names]
    present = [path for path in candidates if path.exists() or path.is_symlink()]
    if not present:
        raise ValueError(f"missing terminal result for task {task_id}, slot {slot}")
    if len(present) != 1:
        raise ValueError(f"duplicate terminal results for task {task_id}, slot {slot}")
    path = present[0]
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"invalid terminal result for task {task_id}, slot {slot}")
    return path


def _read_terminal_result(
    path: Path,
    *,
    task_id: str,
    slot: int,
    formal_layout: bool,
    formal_identity: dict[str, Any] | None,
    task_digest: str | None,
    expected_sha256: str | None,
) -> tuple[str, float]:
    try:
        encoded = _read_regular_path(path, label="terminal result")
        if expected_sha256 is not None and bytes_sha256(encoded) != expected_sha256:
            raise ValueError(f"terminal result manifest digest mismatch: {path.as_posix()}")
        payload = json.loads(encoded.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid terminal result: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"invalid terminal result: {path}")
    if formal_layout:
        assert formal_identity is not None
        attempts = payload.get("attempts")
        if payload.get("status") == "completed" and (
            not isinstance(attempts, list)
            or not attempts
            or not isinstance(attempts[-1], dict)
            or attempts[-1].get("status") != "completed"
        ):
            raise ValueError(f"completed result has no successful execution attempt: {path}")
        try:
            record = TrialRecord.from_dict(payload)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid terminal result: {path}") from exc
        if record.key.task_id != task_id or record.key.trial != slot:
            raise ValueError(f"terminal result identity mismatch: {path}")
        if (
            record.key.method_id != formal_identity["method_id"]
            or record.model != formal_identity["model"]
            or record.reasoning_effort != formal_identity["reasoning_effort"]
            or record.graph_build_id != formal_identity["graph_build_id"]
            or task_digest is None
            or record.task_digest != task_digest
        ):
            raise ValueError(f"terminal result does not match run manifest: {path}")
        if not record.is_terminal:
            raise ValueError(f"trial result is not terminal ({record.status}): {path}")
        if record.status == "completed":
            if not record.attempts or record.attempts[-1].status != "completed":
                raise ValueError(f"completed result has no successful execution attempt: {path}")
            assert record.reward is not None
            return record.status, float(record.reward)
        return record.status, 0.0
    if "schema_version" in payload and payload["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"invalid terminal result schema_version: {path}")

    key = payload.get("key")
    if key is not None:
        if not isinstance(key, dict):
            raise ValueError(f"invalid terminal result key: {path}")
        recorded_task = key.get("task_id")
        recorded_slot = key.get("trial")
    else:
        recorded_task = payload.get("task_id", payload.get("task_name"))
        recorded_slot = payload.get("trial_slot", payload.get("trial"))
    if recorded_task is not None and recorded_task != task_id:
        raise ValueError(f"terminal result task identity mismatch: {path}")
    if recorded_slot is not None and recorded_slot != slot:
        raise ValueError(f"terminal result slot identity mismatch: {path}")
    if "error" not in payload or "verifier_error" not in payload:
        raise ValueError(f"invalid terminal result missing error fields: {path}")
    error = payload["error"]
    verifier_error = payload["verifier_error"]
    status = payload.get("status")
    reward = _reward(payload)

    if status is None:
        if error is not None:
            status = "execution_failed"
        elif verifier_error is not None:
            status = "verifier_failed"
        else:
            status = "completed"
    if not isinstance(status, str):
        raise ValueError(f"invalid terminal result status: {path}")
    if status in _NONTERMINAL:
        raise ValueError(f"trial result is not terminal ({status}): {path}")
    if status == "completed":
        if error is not None or verifier_error is not None or not _unit_reward(reward):
            raise ValueError(f"completed terminal result is invalid: {path}")
        return status, float(reward)
    if status in _TERMINAL_FAILURES:
        return status, 0.0
    raise ValueError(f"unsupported terminal result status {status!r}: {path}")


def _load_formal_manifest(
    encoded: bytes,
    roster: list[tuple[str, str, str | None]],
    *,
    expected_identity: Mapping[str, Any] | None = None,
    expected_parent_run_id: str | None = None,
) -> dict[str, Any]:
    try:
        payload = json.loads(encoded.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("formal run manifest is invalid") from exc
    if not isinstance(payload, dict) or frozenset(payload) not in RUN_MANIFEST_SUPPORTED_FIELD_SETS:
        raise ValueError("formal run manifest must use canonical fields")
    if payload["schema_version"] != RUN_MANIFEST_SCHEMA_VERSION:
        raise ValueError("formal run manifest schema_version mismatch")
    identity = payload["identity"]
    identity_fields = {
        "run_id",
        "method_id",
        "condition",
        "model",
        "reasoning_effort",
        "candidate_corpus_sha256",
        "method_metadata",
        "graph_build_id",
        "graph_workspace",
        "benchmark_roster_sha256",
        "embedding",
        "trials",
        "max_selected_skills",
        "routing",
        "parallelism",
    }
    if not isinstance(identity, dict) or set(identity) != identity_fields:
        raise ValueError("formal run manifest identity is invalid")
    try:
        condition = condition_spec(identity["method_id"])
    except (TypeError, ValueError) as exc:
        raise ValueError("formal run manifest condition ID is invalid") from exc
    if identity["condition"] != condition.to_dict():
        raise ValueError("formal run manifest condition capabilities are invalid")
    if not isinstance(identity["method_metadata"], dict):
        raise ValueError("run manifest method metadata is invalid")
    candidate_corpus_sha256 = identity["candidate_corpus_sha256"]
    if condition.requires_corpus:
        if not is_sha256_digest(candidate_corpus_sha256):
            raise ValueError("formal run manifest candidate corpus identity is invalid")
    elif candidate_corpus_sha256 is not None:
        raise ValueError("formal run manifest has an unexpected candidate corpus")
    embedding = identity["embedding"]
    if condition.requires_graph:
        if (
            not isinstance(identity["graph_build_id"], str)
            or not identity["graph_build_id"].strip()
            or identity["graph_build_id"] != identity["graph_build_id"].strip()
            or not isinstance(identity["graph_workspace"], str)
            or not identity["graph_workspace"].strip()
            or not isinstance(embedding, dict)
            or set(embedding) != {"model_id", "dimension"}
            or not isinstance(embedding.get("model_id"), str)
            or not embedding["model_id"].strip()
            or embedding["model_id"] != embedding["model_id"].strip()
            or type(embedding.get("dimension")) is not int
            or embedding["dimension"] < 1
        ):
            raise ValueError("formal run manifest graph identity is invalid")
    elif any(
        value is not None
        for value in (
            identity["graph_build_id"],
            identity["graph_workspace"],
            embedding,
        )
    ):
        raise ValueError("formal run manifest has an unexpected graph identity")
    lineage = payload["lineage"]
    if (
        not isinstance(lineage, dict)
        or set(lineage) != {"parent_run_id"}
        or (lineage["parent_run_id"] is not None and not isinstance(lineage["parent_run_id"], str))
    ):
        raise ValueError("formal run manifest lineage is invalid")
    raw_trial_slots = identity.get("trials")
    if (
        not isinstance(raw_trial_slots, list)
        or not raw_trial_slots
        or any(type(slot) is not int or slot < 1 for slot in raw_trial_slots)
        or len(set(raw_trial_slots)) != len(raw_trial_slots)
    ):
        raise ValueError("run manifest trial scope is invalid")
    trial_slots = tuple(raw_trial_slots)
    manifest_tasks = payload["tasks"]
    expected_tasks = [
        {"task_id": task_id, "digest": digest, "difficulty": difficulty}
        for task_id, difficulty, digest in roster
    ]
    if any(digest is None for _, _, digest in roster) or manifest_tasks != expected_tasks:
        raise ValueError("formal run manifest task roster mismatch")
    if expected_identity is not None and (
        identity != dict(expected_identity) or lineage["parent_run_id"] != expected_parent_run_id
    ):
        raise ValueError("formal run manifest identity or lineage mismatch")
    return {
        "run_id": identity["run_id"],
        "trial_slots": list(trial_slots),
        "method_id": identity["method_id"],
        "condition": dict(identity["condition"]),
        "model": identity["model"],
        "reasoning_effort": identity["reasoning_effort"],
        "candidate_corpus_sha256": candidate_corpus_sha256,
        "method_metadata": dict(identity["method_metadata"]),
        "graph_build_id": identity["graph_build_id"],
        "graph_workspace": identity["graph_workspace"],
        "benchmark_roster_sha256": identity["benchmark_roster_sha256"],
        "embedding": dict(embedding) if embedding is not None else None,
    }


def _load_terminal_result_manifest(
    root: Path,
    roster: list[tuple[str, str, str | None]],
    *,
    expected_identity: Mapping[str, Any] | None = None,
    expected_parent_run_id: str | None = None,
) -> _TerminalResultClosure:
    path = root / "terminal_results.json"
    if path.is_symlink() or not path.is_file():
        raise ValueError("formal run is missing terminal result manifest")
    try:
        encoded = _read_regular_path(path, label="terminal result manifest")
        payload = json.loads(encoded.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("terminal result manifest is invalid") from exc
    fields = {
        "schema_version",
        "run_manifest_sha256",
        "selection_manifest_sha256",
        "package_closure_sha256",
        "run_evidence",
        "slot_count",
        "slots",
    }
    if not isinstance(payload, dict) or set(payload) != fields:
        raise ValueError("terminal result manifest uses an invalid schema")
    schema_version = payload["schema_version"]
    if (
        type(schema_version) is not int
        or schema_version not in _SUPPORTED_TERMINAL_RESULTS_SCHEMA_VERSIONS
    ):
        raise ValueError("terminal result manifest schema_version mismatch")
    if encoded != json_bytes(payload):
        raise ValueError("terminal result manifest is not canonical JSON")

    sources = {
        "run_manifest_sha256": root / "run_manifest.json",
        "selection_manifest_sha256": root / "selection_manifest.json",
        "package_closure_sha256": root / "package_closure.json",
    }
    source_bytes: dict[str, bytes] = {}
    root_fd = _open_directory(root, label="run root")
    try:
        for label, source in sources.items():
            if not is_sha256_digest(payload[label]):
                raise ValueError(f"terminal result manifest source digest is invalid: {label}")
            encoded_source = _read_regular_at(root_fd, source.name, label=label)
            if payload[label] != bytes_sha256(encoded_source):
                raise ValueError(f"terminal result manifest source digest mismatch: {label}")
            source_bytes[label] = encoded_source
    finally:
        os.close(root_fd)

    run_identity = _load_formal_manifest(
        source_bytes["run_manifest_sha256"],
        roster,
        expected_identity=expected_identity,
        expected_parent_run_id=expected_parent_run_id,
    )
    trial_slots = tuple(run_identity["trial_slots"])

    _validate_run_evidence_manifest(payload["run_evidence"])
    preparation_task_ids = (
        tuple(task_id for task_id, _, _ in roster)
        if run_identity["method_id"] == "skillfabric"
        else ()
    )
    actual_run_evidence = _capture_run_evidence(
        root,
        preparation_task_ids=preparation_task_ids,
    )
    if payload["run_evidence"] != actual_run_evidence:
        raise ValueError("terminal result manifest run evidence closure mismatch")

    expected_slots = [(task_id, trial) for task_id, _, _ in roster for trial in trial_slots]
    slots = payload["slots"]
    if (
        type(payload["slot_count"]) is not int
        or payload["slot_count"] != len(expected_slots)
        or not isinstance(slots, list)
        or len(slots) != len(expected_slots)
    ):
        raise ValueError("terminal result manifest count mismatch")
    for index, (item, (task_id, trial)) in enumerate(zip(slots, expected_slots, strict=True)):
        _validate_slot_manifest(
            item,
            task_id=task_id,
            trial=trial,
            index=index,
            schema_version=schema_version,
        )

    actual_slots = _capture_slots(
        root,
        roster,
        trial_slots,
        schema_version=schema_version,
    )
    if slots != actual_slots:
        raise ValueError("terminal result manifest slot evidence closure mismatch")

    digests: dict[str, str] = {}
    for item in slots:
        root_relative = item["root"]
        result = next(file for file in item["files"] if file["path"] == "result.json")
        digests[f"{root_relative}/result.json"] = result["sha256"]
    return _TerminalResultClosure(
        result_digests=digests,
        run_identity=run_identity,
    )


def _capture_run_evidence(
    root: Path,
    *,
    preparation_task_ids: Sequence[str] = (),
) -> dict[str, Any]:
    root_fd = _open_directory(root, label="run root")
    try:
        files: list[dict[str, str]] = []
        for name in ("closure_report.json", "summary.json"):
            encoded = _read_regular_at(root_fd, name, label=f"run evidence {name}")
            files.append({"path": name, "sha256": bytes_sha256(encoded)})

        missing_stat = _lstat_at(root_fd, "missing_packages.json", allow_missing=True)
        if missing_stat is not None:
            encoded = _read_regular_at(
                root_fd,
                "missing_packages.json",
                label="run evidence missing_packages.json",
            )
            files.append({"path": "missing_packages.json", "sha256": bytes_sha256(encoded)})

        preparation_stat = _lstat_at(
            root_fd,
            "preparations",
            allow_missing=True,
        )
        if preparation_stat is not None and preparation_task_ids:
            files.extend(
                _capture_task_preparation_evidence(
                    root_fd,
                    preparation_task_ids,
                )
            )
    finally:
        os.close(root_fd)
    files.sort(key=lambda item: item["path"])
    return {"file_count": len(files), "files": files}


def _capture_task_preparation_evidence(
    root_fd: int,
    task_ids: Sequence[str],
) -> list[dict[str, str]]:
    preparations_fd = _open_directory_at(
        root_fd,
        "preparations",
        label="task preparation evidence",
    )
    files: list[dict[str, str]] = []
    try:
        entries = _scandir_entries(
            preparations_fd,
            label="task preparation evidence",
        )
        task_entries = [entry for entry in entries if entry.name != "_reuse_manifest.json"]
        if [entry.name for entry in task_entries] != list(task_ids):
            raise ValueError("terminal result manifest task preparation roster mismatch")
        before = _entry_snapshots(entries, label="task preparation evidence")
        if len(task_entries) != len(entries):
            encoded = _read_regular_at(
                preparations_fd,
                "_reuse_manifest.json",
                label="task preparation reuse manifest",
            )
            files.append(
                {
                    "path": "preparations/_reuse_manifest.json",
                    "sha256": bytes_sha256(encoded),
                }
            )
        for task_id in task_ids:
            task_fd = _open_directory_at(
                preparations_fd,
                task_id,
                label=f"task preparation {task_id}",
            )
            try:
                _, task_files, links = _scan_slot_tree(
                    task_fd,
                    allow_links=False,
                )
            finally:
                os.close(task_fd)
            if links:
                raise ValueError("terminal result manifest task preparation contains a symlink")
            files.extend(
                {
                    "path": f"preparations/{task_id}/{item['path']}",
                    "sha256": item["sha256"],
                }
                for item in task_files
            )
        after = _entry_snapshots(
            _scandir_entries(
                preparations_fd,
                label="task preparation evidence",
            ),
            label="task preparation evidence",
        )
        if after != before:
            raise ValueError(
                "terminal result manifest task preparation roster changed while scanning"
            )
    finally:
        os.close(preparations_fd)
    return files


def _capture_slots(
    root: Path,
    roster: list[tuple[str, str, str | None]],
    trial_slots: Sequence[int],
    *,
    schema_version: int,
) -> list[dict[str, Any]]:
    root_fd = _open_directory(root, label="run root")
    slots: list[dict[str, Any]] = []
    task_ids = [task_id for task_id, _, _ in roster]
    try:
        initial_trial_snapshots: dict[int, list[tuple[Any, ...]]] = {}
        for trial in trial_slots:
            initial_trial_snapshots[trial] = _trial_roster_snapshot(
                root_fd,
                trial,
                task_ids,
            )

        for task_id, _, _ in roster:
            for trial in trial_slots:
                trial_name = f"trial-{trial:02d}"
                trial_fd = _open_directory_at(root_fd, trial_name, label=f"trial {trial}")
                try:
                    slot_fd = _open_directory_at(
                        trial_fd,
                        task_id,
                        label=f"slot {trial_name}/{task_id}",
                    )
                    try:
                        directories, files, links = _scan_slot_tree(
                            slot_fd,
                            allow_links=schema_version >= 3,
                        )
                    finally:
                        os.close(slot_fd)
                finally:
                    os.close(trial_fd)
                if not any(item["path"] == "result.json" for item in files):
                    raise ValueError(
                        "terminal result manifest found missing terminal result: "
                        f"{trial_name}/{task_id}"
                    )
                slot = {
                    "task_id": task_id,
                    "trial": trial,
                    "root": f"{trial_name}/{task_id}",
                    "directory_count": len(directories),
                    "directories": directories,
                    "file_count": len(files),
                    "files": files,
                }
                if schema_version >= 3:
                    slot["link_count"] = len(links)
                    slot["links"] = links
                slots.append(slot)
        for trial in trial_slots:
            if _trial_roster_snapshot(root_fd, trial, task_ids) != initial_trial_snapshots[trial]:
                raise ValueError(
                    "terminal result manifest trial evidence changed while scanning: "
                    f"trial-{trial:02d}"
                )
    finally:
        os.close(root_fd)
    return slots


def _trial_roster_snapshot(
    root_fd: int,
    trial: int,
    task_ids: Sequence[str],
) -> list[tuple[Any, ...]]:
    trial_name = f"trial-{trial:02d}"
    trial_fd = _open_directory_at(root_fd, trial_name, label=f"trial {trial}")
    try:
        entries = _scandir_entries(trial_fd, label=f"trial {trial}")
        if [entry.name for entry in entries] != list(task_ids):
            raise ValueError(f"terminal result manifest trial roster mismatch: {trial_name}")
        return _entry_snapshots(entries, label=f"trial {trial}")
    finally:
        os.close(trial_fd)


def _scan_slot_tree(
    root_fd: int,
    *,
    allow_links: bool,
) -> tuple[list[str], list[dict[str, str]], list[dict[str, str]]]:
    directories: list[str] = []
    files: list[dict[str, str]] = []
    links: list[dict[str, str]] = []

    def visit(directory_fd: int, prefix: str, *, is_root: bool) -> None:
        entries = _scandir_entries(directory_fd, label="slot evidence")
        before = _entry_snapshots(entries, label=f"slot evidence {prefix or '.'}")
        for entry in entries:
            relative = f"{prefix}/{entry.name}" if prefix else entry.name
            if is_root and entry.name in _EXCLUDED_SLOT_LOCKS:
                _read_regular_at(
                    directory_fd,
                    entry.name,
                    label=f"excluded slot lock {entry.name}",
                )
                continue
            try:
                metadata = entry.stat(follow_symlinks=False)
            except OSError as exc:
                raise ValueError(
                    f"terminal result manifest cannot inspect slot evidence: {relative}"
                ) from exc
            if stat.S_ISDIR(metadata.st_mode):
                child_fd = _open_directory_at(
                    directory_fd,
                    entry.name,
                    label=f"slot directory {relative}",
                )
                try:
                    directories.append(relative)
                    visit(child_fd, relative, is_root=False)
                finally:
                    os.close(child_fd)
                _assert_entry_identity(directory_fd, entry.name, metadata, relative)
            elif stat.S_ISREG(metadata.st_mode):
                encoded = _read_regular_at(
                    directory_fd,
                    entry.name,
                    label=f"slot evidence {relative}",
                )
                files.append({"path": relative, "sha256": bytes_sha256(encoded)})
            elif stat.S_ISLNK(metadata.st_mode) and allow_links:
                if not _is_allowed_slot_link(relative):
                    raise ValueError(
                        f"terminal result manifest slot evidence symlink is not allowed: {relative}"
                    )
                try:
                    target = os.readlink(entry.name, dir_fd=directory_fd)
                except OSError as exc:
                    raise ValueError(
                        f"terminal result manifest cannot read slot evidence symlink: {relative}"
                    ) from exc
                _normalize_slot_link_target(
                    PurePosixPath(relative).parent.as_posix(),
                    target,
                )
                _assert_entry_identity(directory_fd, entry.name, metadata, relative)
                links.append({"path": relative, "target": target})
            else:
                raise ValueError(
                    f"terminal result manifest slot evidence is not regular: {relative}"
                )
        after = _entry_snapshots(
            _scandir_entries(directory_fd, label="slot evidence"),
            label=f"slot evidence {prefix or '.'}",
        )
        if after != before:
            raise ValueError(
                f"terminal result manifest slot directory changed while scanning: {prefix or '.'}"
            )

    visit(root_fd, "", is_root=True)
    directories.sort()
    files.sort(key=lambda item: item["path"])
    links.sort(key=lambda item: item["path"])
    captured_paths = {*directories, *(item["path"] for item in files)}
    for link in links:
        target = _normalize_slot_link_target(
            PurePosixPath(link["path"]).parent.as_posix(),
            link["target"],
        )
        if target not in captured_paths:
            raise ValueError(
                "terminal result manifest slot evidence symlink target is not captured: "
                f"{link['path']}"
            )
    return directories, files, links


def _validate_run_evidence_manifest(value: Any) -> None:
    if not isinstance(value, dict) or set(value) != {"file_count", "files"}:
        raise ValueError("terminal result manifest run evidence schema is invalid")
    _validate_file_manifest(
        value["files"],
        value["file_count"],
        label="run evidence",
    )


def _is_allowed_slot_link(relative: str) -> bool:
    parts = PurePosixPath(relative).parts
    return (
        _is_canonical_relative_path(relative)
        and len(parts) > 7
        and parts[:2] == ("benchflow", "jobs")
        and parts[4:7] == ("verifier", "outputs", "links")
    )


def _normalize_slot_link_target(base: str, target: Any) -> str:
    if (
        not isinstance(target, str)
        or not target
        or "\x00" in target
        or "\\" in target
        or posixpath.isabs(target)
    ):
        raise ValueError("terminal result manifest slot evidence symlink target is invalid")
    normalized = posixpath.normpath(posixpath.join(base, target))
    if (
        normalized in {"", ".", ".."}
        or normalized.startswith("../")
        or not _is_canonical_relative_path(normalized)
    ):
        raise ValueError("terminal result manifest slot evidence symlink target escapes slot")
    return normalized


def _validate_link_manifest(value: Any, count: Any, *, label: str) -> None:
    if type(count) is not int or not isinstance(value, list) or count != len(value):
        raise ValueError(f"terminal result manifest {label} count mismatch")
    paths: list[str] = []
    for index, item in enumerate(value):
        if (
            not isinstance(item, dict)
            or set(item) != {"path", "target"}
            or not _is_canonical_relative_path(item["path"])
            or not _is_allowed_slot_link(item["path"])
        ):
            raise ValueError(f"terminal result manifest {label} entry is invalid: {index}")
        _normalize_slot_link_target(
            PurePosixPath(item["path"]).parent.as_posix(),
            item["target"],
        )
        paths.append(item["path"])
    if paths != sorted(set(paths)):
        raise ValueError(f"terminal result manifest {label} order is invalid")


def _validate_slot_manifest(
    value: Any,
    *,
    task_id: str,
    trial: int,
    index: int,
    schema_version: int,
) -> None:
    fields = {
        "task_id",
        "trial",
        "root",
        "directory_count",
        "directories",
        "file_count",
        "files",
    }
    if schema_version >= 3:
        fields.update({"link_count", "links"})
    expected_root = f"trial-{trial:02d}/{task_id}"
    if (
        not isinstance(value, dict)
        or set(value) != fields
        or value["task_id"] != task_id
        or type(value["trial"]) is not int
        or value["trial"] != trial
        or value["root"] != expected_root
    ):
        raise ValueError(f"terminal result manifest slot entry is invalid: {index}")
    directories = value["directories"]
    if (
        type(value["directory_count"]) is not int
        or not isinstance(directories, list)
        or value["directory_count"] != len(directories)
        or any(not _is_canonical_relative_path(path) for path in directories)
        or directories != sorted(set(directories))
    ):
        raise ValueError(f"terminal result manifest slot directories are invalid: {index}")
    _validate_file_manifest(value["files"], value["file_count"], label=f"slot {index}")
    if schema_version >= 3:
        _validate_link_manifest(
            value["links"],
            value["link_count"],
            label=f"slot {index} links",
        )
    if not any(item["path"] == "result.json" for item in value["files"]):
        raise ValueError(f"terminal result manifest slot has no result.json: {index}")


def _validate_file_manifest(value: Any, count: Any, *, label: str) -> None:
    if type(count) is not int or not isinstance(value, list) or count != len(value):
        raise ValueError(f"terminal result manifest {label} count mismatch")
    paths: list[str] = []
    for index, item in enumerate(value):
        if (
            not isinstance(item, dict)
            or set(item) != {"path", "sha256"}
            or not _is_canonical_relative_path(item["path"])
            or not is_sha256_digest(item["sha256"])
        ):
            raise ValueError(f"terminal result manifest {label} file entry is invalid: {index}")
        paths.append(item["path"])
    if paths != sorted(set(paths)):
        raise ValueError(f"terminal result manifest {label} file order is invalid")


def _is_canonical_relative_path(value: Any) -> bool:
    if not isinstance(value, str) or not value or "\\" in value or "\x00" in value:
        return False
    path = PurePosixPath(value)
    return (
        not path.is_absolute()
        and all(part not in {"", ".", ".."} for part in path.parts)
        and path.as_posix() == value
    )


def _digest_direct_file(root: Path, name: str, *, label: str) -> str:
    root_fd = _open_directory(root, label="run root")
    try:
        return bytes_sha256(_read_regular_at(root_fd, name, label=label))
    finally:
        os.close(root_fd)


def _open_directory(path: Path, *, label: str) -> int:
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise ValueError(f"terminal result manifest {label} is not a safe directory") from exc
    if not stat.S_ISDIR(os.fstat(descriptor).st_mode):
        os.close(descriptor)
        raise ValueError(f"terminal result manifest {label} is not a directory")
    return descriptor


def _open_directory_at(parent_fd: int, name: str, *, label: str) -> int:
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(name, flags, dir_fd=parent_fd)
    except OSError as exc:
        raise ValueError(f"terminal result manifest {label} is not a safe directory") from exc
    if not stat.S_ISDIR(os.fstat(descriptor).st_mode):
        os.close(descriptor)
        raise ValueError(f"terminal result manifest {label} is not a directory")
    return descriptor


def _scandir_entries(directory_fd: int, *, label: str) -> list[os.DirEntry[str]]:
    try:
        with os.scandir(directory_fd) as iterator:
            return sorted(iterator, key=lambda entry: entry.name)
    except OSError as exc:
        raise ValueError(f"terminal result manifest cannot inspect {label}") from exc


def _entry_snapshots(
    entries: Sequence[os.DirEntry[str]],
    *,
    label: str,
) -> list[tuple[Any, ...]]:
    snapshots: list[tuple[Any, ...]] = []
    for entry in entries:
        try:
            metadata = entry.stat(follow_symlinks=False)
        except OSError as exc:
            raise ValueError(f"terminal result manifest cannot inspect {label}") from exc
        snapshots.append(
            (
                entry.name,
                metadata.st_dev,
                metadata.st_ino,
                stat.S_IFMT(metadata.st_mode),
                metadata.st_mode,
                metadata.st_size,
                metadata.st_mtime_ns,
                metadata.st_ctime_ns,
            )
        )
    return snapshots


def _lstat_at(parent_fd: int, name: str, *, allow_missing: bool = False) -> os.stat_result | None:
    try:
        return os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        if allow_missing:
            return None
        raise
    except OSError as exc:
        raise ValueError(f"terminal result manifest cannot inspect {name}") from exc


def _read_regular_at(parent_fd: int, name: str, *, label: str) -> bytes:
    flags = os.O_RDONLY | os.O_CLOEXEC | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        descriptor = os.open(name, flags, dir_fd=parent_fd)
    except OSError as exc:
        raise ValueError(f"terminal result manifest {label} is not a safe regular file") from exc
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"terminal result manifest {label} is not a regular file")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        after = os.fstat(descriptor)
        if _regular_file_snapshot(after) != _regular_file_snapshot(before):
            raise ValueError(f"terminal result manifest evidence changed while reading: {label}")
        _assert_entry_identity(parent_fd, name, before, label)
        return b"".join(chunks)
    finally:
        os.close(descriptor)


def _regular_file_snapshot(metadata: os.stat_result) -> tuple[int, ...]:
    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_mode,
        metadata.st_size,
        metadata.st_mtime_ns,
        metadata.st_ctime_ns,
    )


def _assert_entry_identity(
    parent_fd: int,
    name: str,
    expected: os.stat_result,
    label: str,
) -> None:
    try:
        actual = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except OSError as exc:
        raise ValueError(
            f"terminal result manifest evidence changed while reading: {label}"
        ) from exc
    if (
        actual.st_dev != expected.st_dev
        or actual.st_ino != expected.st_ino
        or stat.S_IFMT(actual.st_mode) != stat.S_IFMT(expected.st_mode)
    ):
        raise ValueError(f"terminal result manifest evidence changed while reading: {label}")


def _read_regular_path(path: Path, *, label: str) -> bytes:
    parent_fd = _open_directory(path.parent, label=f"{label} parent")
    try:
        return _read_regular_at(parent_fd, path.name, label=label)
    finally:
        os.close(parent_fd)


def _reward(payload: dict[str, Any]) -> Any:
    if "reward" in payload:
        return payload["reward"]
    rewards = payload.get("rewards")
    if isinstance(rewards, dict):
        return rewards.get("reward")
    if isinstance(rewards, (int, float)) and not isinstance(rewards, bool):
        return rewards
    return None


def _unit_reward(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and 0.0 <= value <= 1.0
    )


def _mean(values: Sequence[float]) -> float:
    return math.fsum(values) / len(values)


def _bootstrap_ci(
    task_scores: Sequence[float],
    samples: int,
    rng: random.Random,
) -> tuple[float, float]:
    if len(task_scores) == 1:
        score = float(task_scores[0])
        return score, score
    count = len(task_scores)
    distribution = sorted(
        _mean([task_scores[rng.randrange(count)] for _ in range(count)]) for _ in range(samples)
    )
    alpha = (1.0 - BOOTSTRAP_CONFIDENCE_LEVEL) / 2.0
    return _percentile(distribution, alpha), _percentile(distribution, 1.0 - alpha)


def _percentile(sorted_values: Sequence[float], quantile: float) -> float:
    position = (len(sorted_values) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(sorted_values[lower])
    fraction = position - lower
    return float(sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * fraction)


def _write_immutable_json(path: Path, payload: dict[str, Any]) -> None:
    data = json_bytes(payload)
    parent_fd = _open_directory(path.parent, label="terminal result manifest parent")
    try:
        if _lstat_at(parent_fd, path.name, allow_missing=True) is not None:
            _validate_immutable_bytes_at(parent_fd, path.name, data, path)
            return
        with tempfile.NamedTemporaryFile(
            "wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            delete=False,
        ) as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
            temporary = Path(handle.name)
        try:
            try:
                os.link(
                    temporary,
                    path.name,
                    dst_dir_fd=parent_fd,
                    follow_symlinks=False,
                )
                os.fsync(parent_fd)
            except FileExistsError:
                _validate_immutable_bytes_at(parent_fd, path.name, data, path)
        finally:
            temporary.unlink(missing_ok=True)
    finally:
        os.close(parent_fd)


def _validate_immutable_bytes_at(
    parent_fd: int,
    name: str,
    expected: bytes,
    path: Path,
) -> None:
    try:
        actual = _read_regular_at(
            parent_fd,
            name,
            label="immutable terminal result manifest",
        )
    except ValueError as exc:
        raise ValueError(f"immutable terminal result manifest differs: {path}") from exc
    if actual != expected:
        raise ValueError(f"immutable terminal result manifest differs: {path}")


__all__ = [
    "TERMINAL_RESULTS_SCHEMA_VERSION",
    "aggregate_run",
    "publish_terminal_result_manifest",
    "validate_terminal_result_manifest",
]


def summarize_tasks(
    task_rows: list[dict], bootstrap_samples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED
) -> dict:
    rng = random.Random(seed)
    groups = {
        "Overall": [row["mean"] for row in task_rows],
        "Easy": [row["mean"] for row in task_rows if row["difficulty"] == "easy"],
        "Medium": [row["mean"] for row in task_rows if row["difficulty"] == "medium"],
        "Hard": [row["mean"] for row in task_rows if row["difficulty"] == "hard"],
    }
    aggregates: dict[str, dict[str, Any]] = {}
    for label, scores in groups.items():
        if not scores:
            raise ValueError(f"task roster has no {label.lower()} tasks")
        mean = _mean(scores)
        low, high = _bootstrap_ci(scores, bootstrap_samples, rng)
        aggregates[label] = {
            "mean": mean,
            "ci95": [low, high],
            "task_count": len(scores),
        }

    return aggregates

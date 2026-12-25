"""Separate method-native execution state from artifact ranking eligibility."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from skillfabric_experiments.agentskillos.evaluation.agentskillos_official.compare import (
    collect_evaluator_paths,
    discover_artifacts,
)
from skillfabric_experiments.core.artifacts import read_json_object

RECORDED_NATIVE_EXECUTION_STATUSES = frozenset({"completed", "partial", "failed"})
UNRECORDED_NATIVE_EXECUTION_STATUS = "unrecorded"
NATIVE_EXECUTION_STATUSES = RECORDED_NATIVE_EXECUTION_STATUSES | {
    UNRECORDED_NATIVE_EXECUTION_STATUS
}
RANKING_STATUSES = frozenset({"evaluable", "failed"})


@dataclass(frozen=True, slots=True)
class AgentSkillOSTaskOutcome:
    native_execution_status: str
    ranking_status: str

    def __post_init__(self) -> None:
        if (
            not isinstance(self.native_execution_status, str)
            or self.native_execution_status not in NATIVE_EXECUTION_STATUSES
        ):
            raise ValueError(
                f"unsupported native execution status: {self.native_execution_status!r}"
            )
        if not isinstance(self.ranking_status, str) or self.ranking_status not in RANKING_STATUSES:
            raise ValueError(f"unsupported ranking status: {self.ranking_status!r}")


def inspect_run_outcomes(
    run_root: str | Path,
    task_ids: Sequence[str],
    tasks_dir: str | Path,
    *,
    label: str,
) -> dict[str, tuple[Path, AgentSkillOSTaskOutcome]]:
    """Resolve one task directory and its two independent statuses per official task."""

    root = Path(run_root)
    task_root = Path(tasks_dir)
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"{label} must be a regular non-symlink directory")
    candidates: dict[str, list[Path]] = {task_id: [] for task_id in task_ids}
    longest_first = sorted(task_ids, key=len, reverse=True)
    for child in sorted(root.iterdir()):
        if not child.is_dir() or child.is_symlink():
            continue
        task_id = child.name if child.name in candidates else None
        if task_id is None:
            task_id = next((item for item in longest_first if item in child.name), None)
        if task_id is not None:
            candidates[task_id].append(child)

    missing = [task_id for task_id, paths in candidates.items() if not paths]
    if missing:
        raise ValueError(f"{label} is missing task(s): {', '.join(missing)}")
    duplicates = [task_id for task_id, paths in candidates.items() if len(paths) > 1]
    if duplicates:
        raise ValueError(f"{label} has duplicate task outcome(s): {', '.join(duplicates)}")

    return {
        task_id: (
            candidates[task_id][0],
            inspect_task_outcome(candidates[task_id][0], task_id, task_root, label=label),
        )
        for task_id in task_ids
    }


def inspect_task_outcome(
    task_root: str | Path,
    task_id: str,
    tasks_dir: str | Path,
    *,
    label: str,
) -> AgentSkillOSTaskOutcome:
    """Read native state and independently decide whether official artifacts are evaluable."""

    root = Path(task_root)
    workspace = root / "workspace"
    if workspace.is_symlink() or (workspace.exists() and not workspace.is_dir()):
        raise ValueError(f"{label} task {task_id} has an invalid workspace path")

    result_path = root / "result.json"
    if result_path.exists() or result_path.is_symlink():
        try:
            result = read_json_object(result_path, label=f"{label} task {task_id} result")
        except ValueError as exc:
            raise ValueError(f"{label} task {task_id} has an invalid result.json") from exc
        recorded_task_id = result.get("task_id")
        if recorded_task_id is not None and recorded_task_id != task_id:
            raise ValueError(
                f"{label} task {task_id} result.json names a different task: {recorded_task_id}"
            )
        native_status: Any = result.get("status")
        if (
            not isinstance(native_status, str)
            or native_status not in RECORDED_NATIVE_EXECUTION_STATUSES
        ):
            raise ValueError(
                f"{label} task {task_id} has unsupported native execution status: {native_status!r}"
            )
    else:
        native_status = UNRECORDED_NATIVE_EXECUTION_STATUS

    ranking_status = "failed"
    if workspace.is_dir():
        evaluator_paths = collect_evaluator_paths(Path(tasks_dir), task_id, workspace=workspace)
        if discover_artifacts(workspace, evaluator_paths):
            ranking_status = "evaluable"
    return AgentSkillOSTaskOutcome(
        native_execution_status=native_status,
        ranking_status=ranking_status,
    )


__all__ = [
    "NATIVE_EXECUTION_STATUSES",
    "RANKING_STATUSES",
    "RECORDED_NATIVE_EXECUTION_STATUSES",
    "UNRECORDED_NATIVE_EXECUTION_STATUS",
    "AgentSkillOSTaskOutcome",
    "inspect_run_outcomes",
    "inspect_task_outcome",
]

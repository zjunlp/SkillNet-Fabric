"""Validated fixed SkillRouter selections for SkillsBench execution."""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from skillfabric_experiments.core.artifacts import bytes_sha256
from skillfabric_experiments.skillsbench.methods import RecordedSkillRouterMethod

_SELECTION_FIELDS = {
    "schema_version",
    "method_id",
    "selection_mode",
    "tasks",
}


@dataclass(frozen=True, slots=True)
class SkillRouterSelection:
    task_to_canonical_ids: Mapping[str, tuple[str, ...]]
    source_name: str
    sha256: str

    @property
    def metadata(self) -> dict[str, str]:
        return {
            "query_source": "task.md",
            "selection": "recorded-skillrouter-top-10",
            "selection_source": self.source_name,
            "selection_sha256": self.sha256,
        }


def load_skillrouter_selection(
    source: str | Path,
    *,
    expected_task_ids: Sequence[str],
    candidate_ids: Collection[str],
) -> SkillRouterSelection:
    path = Path(source)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"SkillRouter selection must be a regular file: {path}")
    content = path.read_bytes()
    try:
        payload: Any = json.loads(content.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("SkillRouter selection must contain UTF-8 JSON") from exc
    if not isinstance(payload, Mapping):
        raise ValueError("SkillRouter selection must be an object")
    if set(payload) != _SELECTION_FIELDS:
        raise ValueError("SkillRouter selection must use the canonical fields")
    if (
        type(payload["schema_version"]) is not int
        or payload["schema_version"] != 1
        or payload["method_id"] != "skillrouter"
        or payload["selection_mode"] != "fixed"
    ):
        raise ValueError("SkillRouter selection identity is invalid")
    tasks = payload["tasks"]
    if not isinstance(tasks, Mapping):
        raise ValueError("SkillRouter selection tasks must be a mapping")

    method = RecordedSkillRouterMethod(tasks)
    mapping = method.task_to_canonical_ids
    expected_tasks = tuple(expected_task_ids)
    if len(expected_tasks) != len(set(expected_tasks)):
        raise ValueError("expected SkillRouter task roster contains duplicate IDs")
    if set(mapping) != set(expected_tasks):
        raise ValueError("SkillRouter selection task roster differs from SkillsBench")

    candidates = set(candidate_ids)
    missing = sorted(
        {
            canonical_id
            for selected in mapping.values()
            for canonical_id in selected
            if canonical_id not in candidates
        }
    )
    if missing:
        raise ValueError(
            "SkillRouter selection contains IDs outside the candidate corpus: " + ", ".join(missing)
        )

    return SkillRouterSelection(
        task_to_canonical_ids=mapping,
        source_name=path.name,
        sha256=bytes_sha256(content),
    )


__all__ = ["SkillRouterSelection", "load_skillrouter_selection"]

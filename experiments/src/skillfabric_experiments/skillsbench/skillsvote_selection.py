"""Recorded SkillsVote selections used by the SkillsBench baseline."""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from skillfabric_experiments.core.artifacts import (
    atomic_write_json,
    bytes_sha256,
    canonical_json_sha256,
)
from skillfabric_experiments.skillsbench.identity import validate_canonical_id
from skillfabric_experiments.skillsbench.models import PreparedTrial, StageUsage, TrialContext


@dataclass(frozen=True, slots=True)
class SkillsVoteSource:
    model: str
    reasoning_effort: str
    run_id: str


@dataclass(frozen=True, slots=True)
class SkillsVoteSlot:
    source: SkillsVoteSource
    task_id: str
    trial: int
    task_digest: str
    selected_canonical_ids: tuple[str, ...]
    route_usage: StageUsage


@dataclass(frozen=True, slots=True)
class SkillsVoteSelection:
    slots: Mapping[tuple[str, str, int], SkillsVoteSlot]
    sources: Mapping[str, SkillsVoteSource]
    source_name: str
    sha256: str
    sources_sha256: str

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "query_source": "task.md",
            "selection": "recorded-skillsvote",
            "selection_source": self.source_name,
            "selection_sha256": self.sha256,
            "models": sorted(self.sources),
        }

    def verify_metadata(self, metadata: object, *, path: Path) -> None:
        """Check the selection file and any routing sources copied into the run manifest."""
        if not isinstance(metadata, dict) or metadata.get("selection_sha256") != self.sha256:
            raise ValueError(f"SkillsVote selection_sha256 differs from {self.source_name}: {path}")
        if metadata.get("selection") == "recorded-skillsvote" and "sources" not in metadata:
            return
        if canonical_json_sha256(metadata.get("sources")) != self.sources_sha256:
            raise ValueError(f"SkillsVote sources differ from {self.source_name}: {path}")

    def slot_for(
        self,
        *,
        model: str,
        reasoning_effort: str,
        task_id: str,
        trial: int,
        task_digest: str,
    ) -> SkillsVoteSlot:
        try:
            slot = self.slots[(model, task_id, trial)]
        except KeyError as error:
            raise KeyError(
                f"SkillsVote selection has no slot for {model}/{task_id}/trial-{trial:02d}"
            ) from error
        if slot.source.reasoning_effort != reasoning_effort:
            raise ValueError("SkillsVote source reasoning effort does not match")
        if slot.task_digest != task_digest:
            raise ValueError("SkillsVote task digest does not match the recorded selection")
        return slot


class RecordedSkillsVoteMethod:
    """Use recorded SkillsVote outputs without another routing call."""

    method_id = "skillsvote"

    def __init__(self, selection: SkillsVoteSelection) -> None:
        if not isinstance(selection, SkillsVoteSelection):
            raise TypeError("selection must be SkillsVoteSelection")
        self.selection = selection

    def prepare_trial(self, context: TrialContext) -> PreparedTrial:
        if context.key.method_id != self.method_id:
            raise ValueError("TrialContext method does not match RecordedSkillsVoteMethod")
        slot = self.selection.slot_for(
            model=context.model,
            reasoning_effort=context.reasoning_effort,
            task_id=context.key.task_id,
            trial=context.key.trial,
            task_digest=context.task_digest,
        )
        relative_path = "route/skillsvote_selection.json"
        atomic_write_json(
            context.artifact_root / relative_path,
            {
                "schema_version": 1,
                "method_id": self.method_id,
                "selection_mode": "recorded",
                "task_id": slot.task_id,
                "trial": slot.trial,
                "task_digest": slot.task_digest,
                "model": slot.source.model,
                "reasoning_effort": slot.source.reasoning_effort,
                "selected_canonical_ids": list(slot.selected_canonical_ids),
                "route_usage": slot.route_usage.to_dict(),
                "selection_sha256": self.selection.sha256,
                "source_run_id": slot.source.run_id,
            },
        )
        return PreparedTrial.create(
            key=context.key,
            task_digest=context.task_digest,
            model=context.model,
            reasoning_effort=context.reasoning_effort,
            graph_build_id=None,
            selected_canonical_ids=slot.selected_canonical_ids,
            method_prompt=context.task_query,
            route_usage=slot.route_usage,
            planner_usage=StageUsage(),
            artifact_paths=(relative_path,),
        )


def load_skillsvote_selection(
    source: str | Path,
    *,
    expected_task_ids: Sequence[str],
    candidate_ids: Collection[str],
) -> SkillsVoteSelection:
    """Load the recorded SkillsVote task/trial selections used by the baseline."""

    path = Path(source).expanduser()
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"SkillsVote selection must be a regular file: {path}")
    content = path.read_bytes()
    try:
        payload = json.loads(content.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("SkillsVote selection must contain UTF-8 JSON") from error
    if not isinstance(payload, dict):
        raise ValueError("SkillsVote selection must be an object")
    if (
        payload.get("schema_version") != 1
        or payload.get("method_id") != "skillsvote"
        or payload.get("selection_mode") not in {"frozen", "recorded"}
    ):
        raise ValueError("SkillsVote selection identity is invalid")

    sources = _load_sources(payload.get("sources"))
    expected_tasks = tuple(expected_task_ids)
    if not expected_tasks or len(expected_tasks) != len(set(expected_tasks)):
        raise ValueError("expected SkillsVote task roster is empty or contains duplicates")
    candidates = set(candidate_ids)
    slots = _load_slots(payload.get("slots"), sources=sources, candidates=candidates)
    _validate_slot_roster(
        slots,
        models=tuple(sources),
        expected_tasks=expected_tasks,
    )
    return SkillsVoteSelection(
        slots=MappingProxyType(slots),
        sources=MappingProxyType(sources),
        source_name=path.name,
        sha256=bytes_sha256(content),
        sources_sha256=canonical_json_sha256(payload["sources"]),
    )


def _load_sources(value: Any) -> dict[str, SkillsVoteSource]:
    records = _sequence(value, "SkillsVote sources")
    sources: dict[str, SkillsVoteSource] = {}
    for raw in records:
        record = _mapping(raw, "SkillsVote source")
        model = _text(record.get("model"), "source model")
        if model in sources:
            raise ValueError(f"duplicate SkillsVote source model: {model}")
        sources[model] = SkillsVoteSource(
            model=model,
            reasoning_effort=_text(
                record.get("reasoning_effort"),
                "source reasoning effort",
            ),
            run_id=_text(record.get("run_id"), "source run_id"),
        )
    if not sources:
        raise ValueError("SkillsVote selection must contain at least one source")
    return sources


def _load_slots(
    value: Any,
    *,
    sources: Mapping[str, SkillsVoteSource],
    candidates: set[str],
) -> dict[tuple[str, str, int], SkillsVoteSlot]:
    slots: dict[tuple[str, str, int], SkillsVoteSlot] = {}
    for raw in _sequence(value, "SkillsVote slots"):
        record = _mapping(raw, "SkillsVote slot")
        model = _text(record.get("model"), "slot model")
        try:
            source = sources[model]
        except KeyError as error:
            raise ValueError(f"SkillsVote slot uses unknown source model: {model}") from error
        effort = _text(record.get("reasoning_effort"), "slot reasoning effort")
        if effort != source.reasoning_effort:
            raise ValueError("SkillsVote slot reasoning effort differs from its source")
        task_id = _text(record.get("task_id"), "slot task_id")
        trial = record.get("trial")
        if isinstance(trial, bool) or not isinstance(trial, int) or trial < 1:
            raise ValueError("SkillsVote slot trial must be a positive integer")
        key = (model, task_id, trial)
        if key in slots:
            raise ValueError(f"duplicate SkillsVote slot: {key}")
        selected = _canonical_ids(record.get("selected_canonical_ids"), task_id=task_id)
        outside = sorted(set(selected).difference(candidates))
        if outside:
            raise ValueError(
                "SkillsVote selection contains IDs outside the candidate corpus: "
                + ", ".join(outside)
            )
        slots[key] = SkillsVoteSlot(
            source=source,
            task_id=task_id,
            trial=trial,
            task_digest=_digest(record.get("task_digest"), "slot task digest"),
            selected_canonical_ids=selected,
            route_usage=StageUsage.from_dict(record.get("route_usage")),
        )
    return slots


def _validate_slot_roster(
    slots: Mapping[tuple[str, str, int], SkillsVoteSlot],
    *,
    models: tuple[str, ...],
    expected_tasks: tuple[str, ...],
) -> None:
    trials_by_model = {
        model: {trial for slot_model, _task_id, trial in slots if slot_model == model}
        for model in models
    }
    if any(not trials for trials in trials_by_model.values()):
        raise ValueError("each SkillsVote source must contain at least one trial")
    expected = {
        (model, task_id, trial)
        for model, trials in trials_by_model.items()
        for task_id in expected_tasks
        for trial in trials
    }
    if set(slots) != expected:
        raise ValueError("SkillsVote slot roster differs from the configured experiment")


def _canonical_ids(value: Any, *, task_id: str) -> tuple[str, ...]:
    raw_ids = _sequence(value, f"SkillsVote selected IDs for {task_id}")
    if len(raw_ids) > PreparedTrial.MAX_SELECTED:
        raise ValueError(f"SkillsVote selection for {task_id} exceeds ten skills")
    selected: list[str] = []
    for canonical_id in raw_ids:
        validate_canonical_id(canonical_id, label=f"SkillsVote selected ID for {task_id}")
        selected.append(canonical_id)
    if len(selected) != len(set(selected)):
        raise ValueError(f"SkillsVote selection for {task_id} contains duplicate IDs")
    return tuple(selected)


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value


def _sequence(value: Any, label: str) -> Sequence[Any]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{label} must be an array")
    return value


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{label} must be non-empty trimmed text")
    return value


def _digest(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.startswith("sha256:") or len(value) != 71:
        raise ValueError(f"{label} must be a sha256 digest")
    try:
        int(value.removeprefix("sha256:"), 16)
    except ValueError as error:
        raise ValueError(f"{label} must be a sha256 digest") from error
    return value


__all__ = [
    "RecordedSkillsVoteMethod",
    "SkillsVoteSelection",
    "SkillsVoteSlot",
    "SkillsVoteSource",
    "load_skillsvote_selection",
]

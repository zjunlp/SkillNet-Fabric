"""Common method boundary for SkillsBench routing conditions."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Protocol, runtime_checkable

from skillfabric_experiments.skillsbench.config import condition_spec
from skillfabric_experiments.skillsbench.identity import validate_canonical_id
from skillfabric_experiments.skillsbench.models import PreparedTrial, StageUsage, TrialContext

_DISPLAY_NAMES = {
    "without_skills": "WithoutSkills",
    "golden_skills": "GoldenSkills",
    "skillrouter": "SkillRouter",
    "skillsvote": "SkillsVote",
    "skillfabric": "SkillFabric",
}


class AdapterNotInstalledError(RuntimeError):
    """Raised when a reserved experimental method has no installed adapter."""


@runtime_checkable
class RoutingMethod(Protocol):
    method_id: str

    def prepare_trial(self, context: TrialContext) -> PreparedTrial: ...


class WithoutSkillsMethod:
    """Deterministic control condition with no selected or injected Skills."""

    method_id = "without_skills"

    def prepare_trial(self, context: TrialContext) -> PreparedTrial:
        if context.key.method_id != self.method_id:
            raise ValueError("TrialContext method does not match WithoutSkillsMethod")
        return _deterministic_trial(context, selected_canonical_ids=())


class GoldenSkillsMethod:
    """Deterministic oracle-context condition backed by a task mapping."""

    method_id = "golden_skills"

    def __init__(self, task_to_canonical_ids: Mapping[str, Sequence[str]]) -> None:
        self.task_to_canonical_ids = _normalize_task_mapping(
            task_to_canonical_ids,
            label="gold",
        )

    def prepare_trial(self, context: TrialContext) -> PreparedTrial:
        if context.key.method_id != self.method_id:
            raise ValueError("TrialContext method does not match GoldenSkillsMethod")
        try:
            selected = self.task_to_canonical_ids[context.key.task_id]
        except KeyError as exc:
            raise KeyError(f"gold mapping does not contain task: {context.key.task_id}") from exc
        return _deterministic_trial(context, selected_canonical_ids=selected)


class RecordedSkillRouterMethod:
    """Use the recorded top-10 SkillRouter selection for each task."""

    method_id = "skillrouter"

    def __init__(self, task_to_canonical_ids: Mapping[str, Sequence[str]]) -> None:
        self.task_to_canonical_ids = _normalize_task_mapping(
            task_to_canonical_ids,
            label="SkillRouter",
            expected_count=10,
        )

    def prepare_trial(self, context: TrialContext) -> PreparedTrial:
        if context.key.method_id != self.method_id:
            raise ValueError("TrialContext method does not match RecordedSkillRouterMethod")
        try:
            selected = self.task_to_canonical_ids[context.key.task_id]
        except KeyError as exc:
            raise KeyError(
                f"SkillRouter mapping does not contain task: {context.key.task_id}"
            ) from exc
        return _deterministic_trial(context, selected_canonical_ids=selected)


def _deterministic_trial(
    context: TrialContext,
    *,
    selected_canonical_ids: tuple[str, ...],
) -> PreparedTrial:
    return PreparedTrial.create(
        key=context.key,
        task_digest=context.task_digest,
        model=context.model,
        reasoning_effort=context.reasoning_effort,
        graph_build_id=context.graph_build_id,
        selected_canonical_ids=selected_canonical_ids,
        method_prompt=context.task_query,
        route_usage=StageUsage(),
        planner_usage=StageUsage(),
        artifact_paths=(),
    )


def _normalize_task_mapping(
    value: Mapping[str, Sequence[str]],
    *,
    label: str,
    expected_count: int | None = None,
) -> Mapping[str, tuple[str, ...]]:
    if not isinstance(value, Mapping) or not value:
        raise ValueError(f"{label} mapping must contain at least one task")
    normalized: dict[str, tuple[str, ...]] = {}
    for task_id, raw_ids in value.items():
        if not isinstance(task_id, str) or not task_id or task_id != task_id.strip():
            raise ValueError(f"{label} mapping task IDs must be non-empty trimmed strings")
        if isinstance(raw_ids, (str, bytes)) or not isinstance(raw_ids, Sequence):
            raise TypeError(f"{label} mapping entry for {task_id} must be a sequence")
        canonical_ids = tuple(raw_ids)
        if not canonical_ids:
            raise ValueError(f"{label} mapping entry for {task_id} must not be empty")
        if expected_count is not None and len(canonical_ids) != expected_count:
            raise ValueError(
                f"{label} mapping entry for {task_id} must contain exactly {expected_count} Skills"
            )
        if len(canonical_ids) > PreparedTrial.MAX_SELECTED:
            raise ValueError(
                f"{label} mapping entry for {task_id} exceeds {PreparedTrial.MAX_SELECTED} Skills"
            )
        for canonical_id in canonical_ids:
            validate_canonical_id(
                canonical_id,
                label=f"{label} mapping canonical ID for {task_id}",
            )
        if len(canonical_ids) != len(set(canonical_ids)):
            raise ValueError(f"{label} mapping entry for {task_id} contains duplicate IDs")
        normalized[task_id] = canonical_ids
    return MappingProxyType(normalized)


def create_method(
    method_id: str,
    *,
    factories: Mapping[str, Callable[[], RoutingMethod]],
) -> RoutingMethod:
    """Resolve a condition only when its adapter factory is installed."""

    condition_spec(method_id)
    if not isinstance(factories, Mapping):
        raise TypeError("factories must be a mapping")
    factory = factories.get(method_id)
    if factory is None:
        raise AdapterNotInstalledError(f"{_DISPLAY_NAMES[method_id]} adapter not installed")
    method = factory()
    if not isinstance(method, RoutingMethod) or method.method_id != method_id:
        raise TypeError(f"{method_id} factory returned an incompatible routing method")
    return method


__all__ = [
    "AdapterNotInstalledError",
    "GoldenSkillsMethod",
    "RecordedSkillRouterMethod",
    "RoutingMethod",
    "WithoutSkillsMethod",
    "create_method",
]

from __future__ import annotations

from pathlib import Path

import pytest

from skillfabric_experiments.skillsbench.methods import (
    AdapterNotInstalledError,
    GoldenSkillsMethod,
    RecordedSkillRouterMethod,
    RoutingMethod,
    WithoutSkillsMethod,
    create_method,
)
from skillfabric_experiments.skillsbench.models import (
    PreparedTrial,
    StageUsage,
    TrialContext,
    TrialKey,
)


class FakeMethod:
    def __init__(self, method_id: str = "skillfabric") -> None:
        self.method_id = method_id

    def prepare_trial(self, context: TrialContext) -> PreparedTrial:
        raise NotImplementedError


def _context(tmp_path: Path, method_id: str) -> TrialContext:
    return TrialContext(
        run_id="formal-deterministic",
        key=TrialKey("task-a", 1, method_id),
        task_digest="sha256:" + "a" * 64,
        task_query="Preserve this task body byte-for-byte.\n\n- Including Markdown.",
        model="gpt-5.4-mini",
        reasoning_effort="medium",
        artifact_root=tmp_path / "trial-01" / "task-a",
        graph_build_id=None,
    )


def test_without_skills_prepares_an_empty_zero_usage_trial(tmp_path: Path) -> None:
    context = _context(tmp_path, "without_skills")

    prepared = WithoutSkillsMethod().prepare_trial(context)

    assert prepared.key == context.key
    assert prepared.selected_canonical_ids == ()
    assert prepared.method_prompt == context.task_query
    assert (
        prepared.prompt_sha256
        == PreparedTrial.create(
            key=context.key,
            task_digest=context.task_digest,
            model=context.model,
            reasoning_effort=context.reasoning_effort,
            graph_build_id=None,
            selected_canonical_ids=(),
            method_prompt=context.task_query,
            route_usage=StageUsage(),
            planner_usage=StageUsage(),
            artifact_paths=(),
        ).prompt_sha256
    )
    assert prepared.route_usage == StageUsage()
    assert prepared.planner_usage == StageUsage()
    assert prepared.artifact_paths == ()
    assert not context.artifact_root.exists()


def test_golden_skills_uses_only_the_frozen_task_mapping(tmp_path: Path) -> None:
    context = _context(tmp_path, "golden_skills")
    selected = (
        "skill:first-1111111111111111",
        "skill:second-2222222222222222",
    )
    method = GoldenSkillsMethod({"task-a": selected})

    prepared = method.prepare_trial(context)

    assert prepared.selected_canonical_ids == selected
    assert prepared.method_prompt == context.task_query
    assert prepared.route_usage == StageUsage()
    assert prepared.planner_usage == StageUsage()
    assert prepared.artifact_paths == ()
    assert not context.artifact_root.exists()


def test_frozen_skillrouter_uses_the_same_top_ten_without_runtime_routing(
    tmp_path: Path,
) -> None:
    context = _context(tmp_path, "skillrouter")
    selected = tuple(f"skill:selected-{index:02d}-{index:016x}" for index in range(10))
    method = RecordedSkillRouterMethod({"task-a": selected})

    prepared = method.prepare_trial(context)

    assert prepared.selected_canonical_ids == selected
    assert prepared.route_usage == StageUsage()
    assert prepared.planner_usage == StageUsage()
    assert prepared.artifact_paths == ()
    assert not context.artifact_root.exists()


def test_frozen_skillrouter_requires_exactly_ten_unique_skills() -> None:
    selected = tuple(f"skill:selected-{index:02d}-{index:016x}" for index in range(9))

    with pytest.raises(ValueError, match="exactly 10"):
        RecordedSkillRouterMethod({"task-a": selected})


def test_deterministic_methods_reject_cross_condition_contexts(tmp_path: Path) -> None:
    without_context = _context(tmp_path, "without_skills")
    golden_context = _context(tmp_path, "golden_skills")

    with pytest.raises(ValueError, match="does not match WithoutSkillsMethod"):
        WithoutSkillsMethod().prepare_trial(golden_context)
    with pytest.raises(ValueError, match="does not match GoldenSkillsMethod"):
        GoldenSkillsMethod({"task-a": ("skill:first-1111111111111111",)}).prepare_trial(
            without_context
        )


def test_golden_skills_rejects_unknown_task_and_invalid_mapping(tmp_path: Path) -> None:
    context = _context(tmp_path, "golden_skills")

    with pytest.raises(ValueError, match="at least one task"):
        GoldenSkillsMethod({})
    with pytest.raises(ValueError, match="duplicate"):
        GoldenSkillsMethod(
            {
                "task-a": (
                    "skill:first-1111111111111111",
                    "skill:first-1111111111111111",
                )
            }
        )
    with pytest.raises(KeyError, match="task-a"):
        GoldenSkillsMethod({"task-b": ("skill:first-1111111111111111",)}).prepare_trial(context)


def test_routing_method_is_runtime_checkable() -> None:
    assert isinstance(FakeMethod(), RoutingMethod)


def test_method_registry_installs_only_skillfabric() -> None:
    fake = FakeMethod()

    assert create_method("skillfabric", factories={"skillfabric": lambda: fake}) is fake
    with pytest.raises(AdapterNotInstalledError, match="adapter not installed"):
        create_method("skillsvote", factories={"skillfabric": lambda: fake})
    with pytest.raises(ValueError, match="unknown SkillsBench condition"):
        create_method("golden", factories={"skillfabric": lambda: fake})


@pytest.mark.parametrize(
    "condition_id",
    [
        "without_skills",
        "golden_skills",
        "skillrouter",
        "skillsvote",
        "skillfabric",
    ],
)
def test_method_registry_can_install_each_frozen_condition(condition_id: str) -> None:
    fake = FakeMethod(condition_id)

    assert create_method(condition_id, factories={condition_id: lambda: fake}) is fake


def test_method_registry_rejects_factory_identity_mismatch() -> None:
    with pytest.raises(TypeError, match="incompatible routing method"):
        create_method(
            "without_skills",
            factories={"without_skills": lambda: FakeMethod("skillfabric")},
        )


def test_method_protocol_does_not_accept_runtime_package_path() -> None:
    annotations = RoutingMethod.prepare_trial.__annotations__

    assert set(annotations) == {"context", "return"}
    assert Path not in annotations.values()

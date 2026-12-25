from __future__ import annotations

import random
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from skillfabric.graph.models import EvidenceRef
from skillfabric.graph.semantic.models import CandidateHit, CandidatePair, RelationDecision
from skillfabric.graph.semantic.projection import (
    DependencyCycleError,
    project_relation_decisions,
)
from skillfabric.registry.models import SkillNode

import skillfabric_experiments.graph_build.large_scale.projection as projection_module
from skillfabric_experiments.graph_build.large_scale.projection import (
    _first_dependency_cycle_iterative,
    project_relation_decisions_large_scale,
)


def _skill(name: str) -> SkillNode:
    return SkillNode(
        id=f"skill:{name}",
        type="skill",
        name=name,
        description=f"Process {name}.",
        raw_text=f"# {name}\nProcess {name}.\n",
        content_hash=f"hash-{name}",
    )


def _decision(
    source: SkillNode,
    target: SkillNode,
    *,
    relation: str = "depend_on",
) -> RelationDecision:
    skill_a, skill_b = sorted((source.id, target.id))
    evidence = (
        EvidenceRef(skill=source.id, line=2, text=source.raw_text.splitlines()[1]),
        EvidenceRef(skill=target.id, line=2, text=target.raw_text.splitlines()[1]),
    )
    pair = CandidatePair(
        skill_a=skill_a,
        skill_b=skill_b,
        hits=(
            CandidateHit(
                channel="handoff",
                query_skill=source.id,
                matched_skill=target.id,
                rank=1,
                evidence=evidence,
            ),
        ),
    )
    return RelationDecision(
        candidate=pair,
        relation=relation,  # type: ignore[arg-type]
        source_skill=source.id if relation not in {"none", "similar_to"} else skill_a,
        target_skill=target.id if relation not in {"none", "similar_to"} else skill_b,
        confidence=0.8,
        reason="Fixture relation.",
        evidence=() if relation == "none" else evidence,
    )


class _DowngradeFirst:
    def __init__(self) -> None:
        self.cycles: list[tuple[tuple[str, str], ...]] = []

    def adjudicate(
        self,
        decisions: tuple[RelationDecision, ...],
        _skills: dict[str, SkillNode],
    ) -> list[RelationDecision]:
        self.cycles.append(tuple(item.candidate.key for item in decisions))
        return [
            replace(item, relation="compose_with") if index == 0 else item
            for index, item in enumerate(decisions)
        ]


def test_large_scale_projection_is_byte_semantically_equal_to_product_on_small_graphs() -> None:
    rng = random.Random(2027)
    skills = [_skill(f"node-{index:02d}") for index in range(18)]
    pairs = [(left, right) for left in range(len(skills)) for right in range(left + 1, len(skills))]
    rng.shuffle(pairs)
    decisions: list[RelationDecision] = []
    for left, right in pairs[:45]:
        relation = rng.choice(("depend_on", "compose_with", "similar_to", "none"))
        source, target = skills[left], skills[right]
        if relation == "depend_on" and rng.random() < 0.5:
            source, target = target, source
        decisions.append(_decision(source, target, relation=relation))

    expected_judge = _DowngradeFirst()
    actual_judge = _DowngradeFirst()
    expected = project_relation_decisions(
        decisions,
        skills,
        cycle_adjudicator=expected_judge,
    )
    actual = project_relation_decisions_large_scale(
        decisions,
        skills,
        cycle_adjudicator=actual_judge,
    )

    assert [item.to_dict() for item in actual.edges] == [item.to_dict() for item in expected.edges]
    assert [item.to_dict() for item in actual.decisions] == [
        item.to_dict() for item in expected.decisions
    ]
    assert actual.cycle_review_count == expected.cycle_review_count
    assert actual_judge.cycles == expected_judge.cycles


def test_iterative_cycle_detection_handles_a_100000_node_chain() -> None:
    decisions = [
        _LightDecision(f"skill:{index:06d}", f"skill:{index + 1:06d}") for index in range(100_000)
    ]

    assert _first_dependency_cycle_iterative(decisions) == ()


def test_iterative_cycle_detection_preserves_first_dfs_cycle_order() -> None:
    decisions = [
        _LightDecision("skill:a", "skill:b"),
        _LightDecision("skill:b", "skill:d"),
        _LightDecision("skill:d", "skill:a"),
        _LightDecision("skill:a", "skill:c"),
        _LightDecision("skill:c", "skill:a"),
    ]

    assert _first_dependency_cycle_iterative(decisions) == (
        ("skill:a", "skill:b"),
        ("skill:b", "skill:d"),
        ("skill:a", "skill:d"),
    )


def test_large_scale_projection_fails_closed_when_cycle_does_not_weaken() -> None:
    skills = [_skill(name) for name in ("a", "b", "c")]
    decisions = [
        _decision(skills[0], skills[1]),
        _decision(skills[1], skills[2]),
        _decision(skills[2], skills[0]),
    ]

    class KeepAll:
        def adjudicate(
            self,
            cycle: tuple[RelationDecision, ...],
            _skills: dict[str, SkillNode],
        ) -> list[RelationDecision]:
            return list(cycle)

    with pytest.raises(DependencyCycleError, match="remained unresolved"):
        project_relation_decisions_large_scale(
            decisions,
            skills,
            cycle_adjudicator=KeepAll(),
        )


def test_large_scale_projection_dispatches_only_when_batch_options_are_explicit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    skills = [_skill(name) for name in ("a", "b", "c")]
    decisions = [
        _decision(skills[0], skills[1]),
        _decision(skills[1], skills[2]),
        _decision(skills[2], skills[0]),
    ]
    expected = SimpleNamespace(edges=(), decisions=(), cycle_review_count=7)
    captured: dict[str, object] = {}

    def batched(actual_decisions, actual_skills, **kwargs):
        captured.update(kwargs)
        assert actual_decisions is decisions
        assert actual_skills is skills
        return expected

    monkeypatch.setattr(projection_module, "project_relation_decisions_batched", batched)
    options = SimpleNamespace(name="batch-options")

    actual = project_relation_decisions_large_scale(
        decisions,
        skills,
        cycle_adjudicator=SimpleNamespace(model_id="test-model"),
        cycle_options=options,
        checkpoint_root=tmp_path / "checkpoint",
        report_path=tmp_path / "report.json",
        base_relation_sha256="sha256:" + "a" * 64,
    )

    assert actual is expected
    assert captured == {
        "cycle_adjudicator": captured["cycle_adjudicator"],
        "options": options,
        "checkpoint_root": tmp_path / "checkpoint",
        "report_path": tmp_path / "report.json",
        "base_relation_sha256": "sha256:" + "a" * 64,
    }


def test_large_scale_projection_rejects_partial_batch_configuration(
    tmp_path: Path,
) -> None:
    skills = [_skill(name) for name in ("a", "b")]
    decisions = [_decision(skills[0], skills[1], relation="compose_with")]

    with pytest.raises(ValueError, match="cycle_options"):
        project_relation_decisions_large_scale(
            decisions,
            skills,
            checkpoint_root=tmp_path / "checkpoint",
        )


class _LightCandidate:
    def __init__(self, source: str, target: str) -> None:
        self.key = tuple(sorted((source, target)))


class _LightDecision:
    relation = "depend_on"

    def __init__(self, source: str, target: str) -> None:
        self.source_skill = source
        self.target_skill = target
        self.candidate = _LightCandidate(source, target)

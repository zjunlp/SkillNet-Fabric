from __future__ import annotations

import json
from dataclasses import dataclass, field

import pytest
from skillfabric.graph.models import EvidenceRef
from skillfabric.graph.semantic.models import CandidateHit, CandidatePair, RelationDecision
from skillfabric.graph.semantic.projection import (
    DependencyCycleError,
    project_relation_decisions,
)
from skillfabric.registry.models import SkillNode
from skillfabric.runtime.llm import LLMConfig, LLMRequestError

import skillfabric_experiments.graph_build.large_scale.cycles as cycles_module
from skillfabric_experiments.graph_build.large_scale.cycles import LargeScaleCycleAdjudicator


@dataclass
class _RecordingRequestGate:
    prompt_tokens: list[int] = field(default_factory=list)
    transport_errors: list[Exception] = field(default_factory=list)

    def before_request(self, prompt_tokens: int) -> None:
        self.prompt_tokens.append(prompt_tokens)

    def on_transport_error(self, error: Exception) -> None:
        self.transport_errors.append(error)


def _cycle() -> tuple[tuple[RelationDecision, ...], list[SkillNode]]:
    skills = [
        SkillNode(
            id=f"skill:{name}",
            type="skill",
            name=name,
            description=f"Process {name}.",
            raw_text=f"# {name}\nProduce {name} output.\nConsume prior output.\n",
            content_hash=f"hash-{name}",
        )
        for name in ("alpha", "beta", "gamma")
    ]
    by_id = {skill.id: skill for skill in skills}

    def decision(source: str, target: str) -> RelationDecision:
        skill_a, skill_b = sorted((source, target))
        pair = CandidatePair(
            skill_a=skill_a,
            skill_b=skill_b,
            hits=(
                CandidateHit(
                    channel="handoff",
                    query_skill=source,
                    matched_skill=target,
                    rank=1,
                    query_field="produces:output",
                    matched_field="requires:input",
                    evidence=(
                        EvidenceRef(
                            skill=source,
                            line=2,
                            text=by_id[source].raw_text.splitlines()[1],
                        ),
                        EvidenceRef(
                            skill=target,
                            line=3,
                            text=by_id[target].raw_text.splitlines()[2],
                        ),
                    ),
                ),
            ),
        )
        return RelationDecision(
            candidate=pair,
            relation="depend_on",
            source_skill=source,
            target_skill=target,
            confidence=0.8,
            reason="The source output is claimed as a hard prerequisite.",
            evidence=pair.hits[0].evidence,
        )

    return (
        (
            decision("skill:alpha", "skill:beta"),
            decision("skill:beta", "skill:gamma"),
            decision("skill:gamma", "skill:alpha"),
        ),
        skills,
    )


def _response(actions: tuple[str, ...]) -> str:
    return json.dumps(
        {
            "decisions": [
                {
                    "pair_index": index,
                    "action": action,
                    "confidence": 0.7,
                    "reason": "The cited evidence supports this strength.",
                }
                for index, action in enumerate(actions)
            ]
        }
    )


def _adjudicator(*, transport_max_retries: int = 0) -> LargeScaleCycleAdjudicator:
    return LargeScaleCycleAdjudicator(
        config=LLMConfig(api_base="https://example.invalid", api_key="test", model="test-model"),
        max_response_attempts=2,
        transport_max_retries=transport_max_retries,
        retry_backoff_seconds=0,
    )


def test_cycle_adjudicator_retries_all_keep_with_an_identical_standard_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    decisions, skills = _cycle()
    responses = iter(
        [
            _response(("keep", "keep", "keep")),
            _response(("keep", "downgrade_to_compose", "keep")),
        ]
    )
    calls: list[list[dict[str, str]]] = []

    def complete(**kwargs: object) -> str:
        calls.append(kwargs["messages"])  # type: ignore[arg-type]
        assert kwargs["response_format"] == {"type": "json_object"}
        return next(responses)

    monkeypatch.setattr(cycles_module, "litellm_completion", complete)

    replacements = _adjudicator().adjudicate(decisions, {skill.id: skill for skill in skills})

    assert len(calls) == 2
    assert calls[0] == calls[1]
    assert "all keep" not in json.dumps(calls[1]).lower()
    assert [item.relation for item in replacements] == [
        "depend_on",
        "compose_with",
        "depend_on",
    ]


def test_cycle_adjudicator_retries_invalid_json_then_breaks_cycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    decisions, skills = _cycle()
    responses = iter(["not-json", _response(("remove", "keep", "keep"))])
    monkeypatch.setattr(
        cycles_module,
        "litellm_completion",
        lambda **_kwargs: next(responses),
    )

    replacements = _adjudicator().adjudicate(decisions, {skill.id: skill for skill in skills})

    assert replacements[0].relation == "none"
    assert replacements[0].evidence == ()


def test_cycle_adjudicator_fails_closed_when_all_keep_persists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    decisions, skills = _cycle()
    calls = 0

    def complete(**_kwargs: object) -> str:
        nonlocal calls
        calls += 1
        return _response(("keep", "keep", "keep"))

    monkeypatch.setattr(cycles_module, "litellm_completion", complete)

    with pytest.raises(DependencyCycleError, match="did not weaken"):
        _adjudicator().adjudicate(decisions, {skill.id: skill for skill in skills})

    assert calls == 2


def test_cycle_adjudicator_does_not_response_retry_transport_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    decisions, skills = _cycle()
    calls = 0

    def complete(**_kwargs: object) -> str:
        nonlocal calls
        calls += 1
        raise LLMRequestError("timeout", retryable=True)

    monkeypatch.setattr(cycles_module, "litellm_completion", complete)

    with pytest.raises(DependencyCycleError, match="transport failed"):
        _adjudicator().adjudicate(decisions, {skill.id: skill for skill in skills})

    assert calls == 1


def test_cycle_adjudicator_retries_retryable_transport_failures_without_prompt_feedback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    decisions, skills = _cycle()
    calls: list[list[dict[str, str]]] = []

    def complete(**kwargs: object) -> str:
        calls.append(kwargs["messages"])  # type: ignore[arg-type]
        if len(calls) == 1:
            raise LLMRequestError("timeout", retryable=True)
        return _response(("remove", "keep", "keep"))

    monkeypatch.setattr(cycles_module, "litellm_completion", complete)

    replacements = _adjudicator(transport_max_retries=1).adjudicate(
        decisions,
        {skill.id: skill for skill in skills},
    )

    assert len(calls) == 2
    assert calls[0] == calls[1]
    assert "timeout" not in json.dumps(calls[1]).lower()
    assert replacements[0].relation == "none"


def test_cycle_adjudicator_gates_every_standard_response_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    decisions, skills = _cycle()
    responses = iter(
        [
            _response(("keep", "keep", "keep")),
            _response(("keep", "downgrade_to_compose", "keep")),
        ]
    )
    gate = _RecordingRequestGate()
    monkeypatch.setattr(
        cycles_module,
        "litellm_completion",
        lambda **_kwargs: next(responses),
    )

    _adjudicator().adjudicate(
        decisions,
        {skill.id: skill for skill in skills},
        request_gate=gate,
    )

    assert len(gate.prompt_tokens) == 2
    assert len(set(gate.prompt_tokens)) == 1
    assert gate.prompt_tokens[0] > 0
    assert gate.transport_errors == []


def test_cycle_adjudicator_gates_and_reports_every_transport_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    decisions, skills = _cycle()
    attempts = 0
    gate = _RecordingRequestGate()

    def complete(**_kwargs: object) -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise LLMRequestError("timeout", retryable=True)
        return _response(("remove", "keep", "keep"))

    monkeypatch.setattr(cycles_module, "litellm_completion", complete)

    replacements = _adjudicator(transport_max_retries=1).adjudicate(
        decisions,
        {skill.id: skill for skill in skills},
        request_gate=gate,
    )

    assert replacements[0].relation == "none"
    assert len(gate.prompt_tokens) == 2
    assert len(gate.transport_errors) == 1
    assert isinstance(gate.transport_errors[0], LLMRequestError)


def test_gated_cycle_adjudicator_preserves_terminal_transport_error_for_scheduler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    decisions, skills = _cycle()
    gate = _RecordingRequestGate()
    error = LLMRequestError("timeout", retryable=True)
    monkeypatch.setattr(
        cycles_module,
        "litellm_completion",
        lambda **_kwargs: (_ for _ in ()).throw(error),
    )

    with pytest.raises(LLMRequestError) as raised:
        _adjudicator().adjudicate(
            decisions,
            {skill.id: skill for skill in skills},
            request_gate=gate,
        )

    assert raised.value is error
    assert len(gate.prompt_tokens) == 1
    assert gate.transport_errors == [error]


def test_compact_cycle_adjudicator_integrates_with_projection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    decisions, skills = _cycle()
    monkeypatch.setattr(
        cycles_module,
        "litellm_completion",
        lambda **_kwargs: _response(("keep", "downgrade_to_compose", "keep")),
    )

    projection = project_relation_decisions(
        decisions,
        skills,
        cycle_adjudicator=_adjudicator(),
    )

    assert projection.cycle_review_count == 1
    assert sum(item.relation == "depend_on" for item in projection.decisions) == 2


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_response_attempts", 0),
        ("max_response_attempts", True),
        ("transport_max_retries", -1),
        ("transport_max_retries", True),
        ("retry_backoff_seconds", -1),
        ("retry_backoff_seconds", float("inf")),
    ],
)
def test_cycle_adjudicator_rejects_invalid_retry_options(field: str, value: object) -> None:
    kwargs = {field: value}
    with pytest.raises(ValueError, match=field):
        LargeScaleCycleAdjudicator(
            config=LLMConfig(
                api_base="https://example.invalid",
                api_key="test",
                model="test-model",
            ),
            **kwargs,  # type: ignore[arg-type]
        )

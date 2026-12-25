from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from skillfabric.graph.contracts.models import SkillContract
from skillfabric.graph.models import EvidenceRef
from skillfabric.graph.semantic.models import CandidateHit, CandidatePair
from skillfabric.registry.models import SkillNode
from skillfabric.runtime.jobs import LLMJobOptions
from skillfabric.runtime.llm import LLMConfig, LLMRequestError

import skillfabric_experiments.graph_build.large_scale.relations as relations_module
from skillfabric_experiments.graph_build.large_scale.relations import (
    LargeScaleRelationJudge,
    LargeScaleRelationValidationError,
    group_candidate_pairs,
    validate_candidate_pairs_batched,
)


def _skill(index: int) -> SkillNode:
    skill_id = f"skill:s{index}"
    return SkillNode(
        id=skill_id,
        type="skill",
        name=f"s{index}",
        description=f"Skill {index}.",
        raw_text=f"# s{index}\nSkill {index}.\n",
        content_hash=f"hash-{index}",
    )


def _contract(skill: SkillNode) -> SkillContract:
    evidence = EvidenceRef(skill=skill.id, line=2, text=f"Skill {skill.name[1:]}.")
    return SkillContract(
        skill_id=skill.id,
        content_hash=skill.content_hash,
        capability=f"Run {skill.name}.",
        when_to_use=f"Use {skill.name}.",
        requires=(),
        produces=(),
        tools=(),
        evidence=(evidence,),
    )


def _pair(left: SkillNode, right: SkillNode) -> CandidatePair:
    skill_a, skill_b = sorted((left.id, right.id))
    return CandidatePair(
        skill_a=skill_a,
        skill_b=skill_b,
        hits=(
            CandidateHit(
                channel="similarity",
                query_skill=skill_a,
                matched_skill=skill_b,
                rank=1,
            ),
        ),
    )


def _none(index: int) -> dict[str, Any]:
    return {
        "pair_index": index,
        "relation": "none",
        "direction": "symmetric",
        "confidence": 0.9,
        "reason": "No source-grounded operational relation.",
        "evidence": {"skill_a_lines": [], "skill_b_lines": []},
    }


def _directed(index: int, *, line: int = 2) -> dict[str, Any]:
    return {
        "pair_index": index,
        "relation": "compose_with",
        "direction": "skill_a_to_skill_b",
        "confidence": 0.9,
        "reason": "The source material supports adjacent stages.",
        "evidence": {"skill_a_lines": [line], "skill_b_lines": [line]},
    }


def test_relation_judge_requests_provider_json_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    skills = [_skill(0), _skill(1)]
    pair = _pair(*skills)
    calls: list[dict[str, Any]] = []

    def complete(**kwargs: Any) -> str:
        calls.append(kwargs)
        return json.dumps({"decisions": [_none(0)]})

    monkeypatch.setattr(relations_module, "litellm_completion", complete)
    judge = LargeScaleRelationJudge(
        LLMConfig(api_base="https://example.invalid", api_key="test", model="test-model")
    )

    judge.judge(
        (pair,),
        {skill.id: skill for skill in skills},
        {skill.id: _contract(skill) for skill in skills},
    )

    assert calls[0]["response_format"] == {"type": "json_object"}


def test_group_candidate_pairs_prefers_shared_endpoint_and_is_deterministic() -> None:
    skills = [_skill(index) for index in range(6)]
    pairs = [
        _pair(skills[0], skills[1]),
        _pair(skills[0], skills[2]),
        _pair(skills[3], skills[4]),
        _pair(skills[0], skills[3]),
        _pair(skills[0], skills[5]),
    ]
    token_counts: list[tuple[tuple[str, str], ...]] = []

    def count(batch: tuple[CandidatePair, ...]) -> int:
        token_counts.append(tuple(pair.key for pair in batch))
        return 100 * len(batch)

    first = group_candidate_pairs(pairs, max_pairs=4, max_prompt_tokens=480, count_tokens=count)
    second = group_candidate_pairs(pairs, max_pairs=4, max_prompt_tokens=480, count_tokens=count)

    assert [[pair.key for pair in batch] for batch in first] == [
        [pairs[0].key, pairs[1].key, pairs[3].key, pairs[4].key],
        [pairs[2].key],
    ]
    assert first == second
    assert all(len(batch) <= 4 for batch in first)


@pytest.mark.parametrize(
    ("token_cap", "expected_sizes"),
    [(450, [4]), (350, [2, 2]), (250, [2, 2]), (150, [1, 1, 1, 1])],
)
def test_group_candidate_pairs_respects_dynamic_token_cap(
    token_cap: int,
    expected_sizes: list[int],
) -> None:
    skills = [_skill(index) for index in range(5)]
    pairs = [_pair(skills[0], skill) for skill in skills[1:]]

    batches = group_candidate_pairs(
        pairs,
        max_pairs=4,
        max_prompt_tokens=token_cap,
        count_tokens=lambda batch: len(batch) * 100,
    )

    assert [len(batch) for batch in batches] == expected_sizes


def test_group_candidate_pairs_rejects_oversize_singleton() -> None:
    skills = [_skill(index) for index in range(2)]

    with pytest.raises(LargeScaleRelationValidationError, match="single relation request"):
        group_candidate_pairs(
            [_pair(skills[0], skills[1])],
            max_pairs=4,
            max_prompt_tokens=99,
            count_tokens=lambda _batch: 100,
        )


def test_batched_validation_retries_only_missing_pair(tmp_path: Path) -> None:
    skills = [_skill(index) for index in range(5)]
    pairs = [_pair(skills[0], skill) for skill in skills[1:]]
    calls: list[tuple[tuple[str, str], ...]] = []

    class Judge:
        model_id = "test-model"

        def judge(
            self,
            request: tuple[CandidatePair, ...],
            _skills: dict[str, SkillNode],
            _contracts: dict[str, SkillContract],
        ) -> dict[str, Any]:
            calls.append(tuple(pair.key for pair in request))
            count = len(request) - 1 if len(request) == 4 else len(request)
            return {"decisions": [_none(index) for index in range(count)]}

    decisions = validate_candidate_pairs_batched(
        pairs,
        skills,
        {skill.id: _contract(skill) for skill in skills},
        judge=Judge(),
        cache_path=tmp_path / "relations.json",
        job_options=LLMJobOptions(concurrency=1, max_retries=0, progress_every=0),
        max_pairs=4,
        max_prompt_tokens=48_000,
        count_request_tokens=lambda _pairs: 1,
    )

    assert len(decisions) == 4
    assert [len(call) for call in calls] == [4, 1]
    counts = Counter(pair for call in calls for pair in call)
    assert counts[pairs[-1].key] == 2
    assert all(counts[pair.key] == 1 for pair in pairs[:-1])
    metrics = json.loads((tmp_path / "relations.metrics.json").read_text(encoding="utf-8"))
    assert metrics == {
        "schema_version": 1,
        "total_pair_count": 4,
        "cache_hit_pair_count": 0,
        "initial_batch_count": 1,
        "initial_complete_batch_count": 0,
        "initial_pair_count": 4,
        "initial_accepted_pair_count": 3,
        "fallback_batch_count": 1,
        "fallback_pair_attempt_count": 1,
        "total_batch_request_count": 2,
        "closed_pair_count": 4,
    }


def test_batched_validation_splits_unparseable_batch_without_error_feedback(
    tmp_path: Path,
) -> None:
    skills = [_skill(index) for index in range(5)]
    pairs = [_pair(skills[0], skill) for skill in skills[1:]]
    calls: list[int] = []

    class Judge:
        model_id = "test-model"

        def judge(
            self,
            request: tuple[CandidatePair, ...],
            _skills: dict[str, SkillNode],
            _contracts: dict[str, SkillContract],
        ) -> dict[str, Any]:
            calls.append(len(request))
            if len(request) == 4:
                raise ValueError("not JSON")
            return {"decisions": [_none(index) for index in range(len(request))]}

    decisions = validate_candidate_pairs_batched(
        pairs,
        skills,
        {skill.id: _contract(skill) for skill in skills},
        judge=Judge(),
        cache_path=tmp_path / "relations.json",
        job_options=LLMJobOptions(concurrency=1, max_retries=0, progress_every=0),
        max_pairs=4,
        max_prompt_tokens=48_000,
        count_request_tokens=lambda _pairs: 1,
    )

    assert len(decisions) == 4
    assert calls == [4, 2, 2]


def test_batched_validation_fails_closed_after_single_pair_error(tmp_path: Path) -> None:
    skills = [_skill(index) for index in range(3)]
    pairs = [_pair(skills[0], skill) for skill in skills[1:]]
    judge = SimpleNamespace(
        model_id="test-model",
        judge=lambda *_args: (_ for _ in ()).throw(ValueError("invalid response")),
    )

    with pytest.raises(LargeScaleRelationValidationError, match="single-pair"):
        validate_candidate_pairs_batched(
            pairs,
            skills,
            {skill.id: _contract(skill) for skill in skills},
            judge=judge,
            cache_path=tmp_path / "relations.json",
            job_options=LLMJobOptions(concurrency=1, max_retries=0, progress_every=0),
            max_pairs=2,
            max_prompt_tokens=48_000,
            count_request_tokens=lambda _pairs: 1,
        )


def test_batched_validation_fails_closed_after_repeated_missing_singleton(
    tmp_path: Path,
) -> None:
    skills = [_skill(index) for index in range(2)]
    pairs = [_pair(skills[0], skills[1])]
    calls = 0

    class Judge:
        model_id = "test-model"

        def judge(self, *_args: object) -> dict[str, Any]:
            nonlocal calls
            calls += 1
            if calls > 2:
                raise RuntimeError("singleton retry was not bounded")
            return {"decisions": []}

    with pytest.raises(LargeScaleRelationValidationError, match="single-pair"):
        validate_candidate_pairs_batched(
            pairs,
            skills,
            {skill.id: _contract(skill) for skill in skills},
            judge=Judge(),
            cache_path=tmp_path / "relations.json",
            job_options=LLMJobOptions(concurrency=1, max_retries=0, progress_every=0),
            max_pairs=4,
            max_prompt_tokens=48_000,
            count_request_tokens=lambda _pairs: 1,
        )

    assert calls == 2


def test_batched_validation_retries_duplicate_index_without_repeating_valid_pair(
    tmp_path: Path,
) -> None:
    skills = [_skill(index) for index in range(3)]
    pairs = [_pair(skills[0], skill) for skill in skills[1:]]
    calls: list[tuple[tuple[str, str], ...]] = []

    class Judge:
        model_id = "test-model"

        def judge(self, request: tuple[CandidatePair, ...], *_args: object) -> dict[str, Any]:
            calls.append(tuple(pair.key for pair in request))
            if len(request) == 2:
                return {"decisions": [_none(0), _none(0), _none(1)]}
            return {"decisions": [_none(0)]}

    decisions = validate_candidate_pairs_batched(
        pairs,
        skills,
        {skill.id: _contract(skill) for skill in skills},
        judge=Judge(),
        cache_path=tmp_path / "relations.json",
        job_options=LLMJobOptions(concurrency=1, max_retries=0, progress_every=0),
        max_pairs=2,
        max_prompt_tokens=48_000,
        count_request_tokens=lambda _pairs: 1,
    )

    assert len(decisions) == 2
    assert calls == [(pairs[0].key, pairs[1].key), (pairs[0].key,)]


def test_batched_validation_retries_only_pair_with_invalid_evidence(tmp_path: Path) -> None:
    skills = [_skill(index) for index in range(3)]
    pairs = [_pair(skills[0], skill) for skill in skills[1:]]
    calls: list[tuple[tuple[str, str], ...]] = []

    class Judge:
        model_id = "test-model"

        def judge(self, request: tuple[CandidatePair, ...], *_args: object) -> dict[str, Any]:
            calls.append(tuple(pair.key for pair in request))
            if len(request) == 2:
                return {"decisions": [_directed(0, line=99), _none(1)]}
            return {"decisions": [_directed(0)]}

    decisions = validate_candidate_pairs_batched(
        pairs,
        skills,
        {skill.id: _contract(skill) for skill in skills},
        judge=Judge(),
        cache_path=tmp_path / "relations.json",
        job_options=LLMJobOptions(concurrency=1, max_retries=0, progress_every=0),
        max_pairs=2,
        max_prompt_tokens=48_000,
        count_request_tokens=lambda _pairs: 1,
    )

    assert [decision.relation for decision in decisions] == ["compose_with", "none"]
    assert calls == [(pairs[0].key, pairs[1].key), (pairs[0].key,)]


def test_resume_reuses_valid_pair_checkpoint_after_later_pair_fails(tmp_path: Path) -> None:
    skills = [_skill(index) for index in range(3)]
    pairs = [_pair(skills[0], skill) for skill in skills[1:]]
    contracts = {skill.id: _contract(skill) for skill in skills}
    cache_path = tmp_path / "relations.json"

    class FailingJudge:
        model_id = "test-model"

        def judge(self, request: tuple[CandidatePair, ...], *_args: object) -> dict[str, Any]:
            if len(request) == 2:
                return {"decisions": [_none(0)]}
            raise ValueError("malformed singleton")

    with pytest.raises(LargeScaleRelationValidationError, match="single-pair"):
        validate_candidate_pairs_batched(
            pairs,
            skills,
            contracts,
            judge=FailingJudge(),
            cache_path=cache_path,
            job_options=LLMJobOptions(concurrency=1, max_retries=0, progress_every=0),
            max_pairs=2,
            max_prompt_tokens=48_000,
            count_request_tokens=lambda _pairs: 1,
        )

    resumed_calls: list[tuple[tuple[str, str], ...]] = []

    class ResumedJudge:
        model_id = "test-model"

        def judge(self, request: tuple[CandidatePair, ...], *_args: object) -> dict[str, Any]:
            resumed_calls.append(tuple(pair.key for pair in request))
            return {"decisions": [_none(0)]}

    decisions = validate_candidate_pairs_batched(
        pairs,
        skills,
        contracts,
        judge=ResumedJudge(),
        cache_path=cache_path,
        job_options=LLMJobOptions(concurrency=1, max_retries=0, progress_every=0),
        max_pairs=2,
        max_prompt_tokens=48_000,
        count_request_tokens=lambda _pairs: 1,
    )

    assert [decision.cache_hit for decision in decisions] == [True, False]
    assert resumed_calls == [(pairs[1].key,)]


def test_transport_error_retries_same_batch_without_splitting(tmp_path: Path) -> None:
    skills = [_skill(index) for index in range(3)]
    pairs = [_pair(skills[0], skill) for skill in skills[1:]]
    calls: list[tuple[tuple[str, str], ...]] = []

    class Judge:
        model_id = "test-model"

        def judge(self, request: tuple[CandidatePair, ...], *_args: object) -> dict[str, Any]:
            calls.append(tuple(pair.key for pair in request))
            if len(calls) == 1:
                raise LLMRequestError("upstream unavailable", status_code=503, retryable=True)
            return {"decisions": [_none(index) for index in range(len(request))]}

    decisions = validate_candidate_pairs_batched(
        pairs,
        skills,
        {skill.id: _contract(skill) for skill in skills},
        judge=Judge(),
        cache_path=tmp_path / "relations.json",
        job_options=LLMJobOptions(
            concurrency=1,
            max_retries=1,
            retry_backoff_seconds=0,
            progress_every=0,
        ),
        max_pairs=2,
        max_prompt_tokens=48_000,
        count_request_tokens=lambda _pairs: 1,
    )

    assert len(decisions) == 2
    assert calls == [(pairs[0].key, pairs[1].key)] * 2


def test_rate_limiter_is_shared_across_initial_and_fallback_rounds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    skills = [_skill(index) for index in range(3)]
    pairs = [_pair(skills[0], skill) for skill in skills[1:]]

    class Gate:
        instances = 0
        waits = 0

        def __init__(self, per_minute: float) -> None:
            assert per_minute == 180
            Gate.instances += 1

        def wait(self) -> None:
            Gate.waits += 1

    monkeypatch.setattr(relations_module, "_RequestRateLimiter", Gate)

    class Judge:
        model_id = "test-model"

        def judge(self, request: tuple[CandidatePair, ...], *_args: object) -> dict[str, Any]:
            count = 1 if len(request) == 2 else len(request)
            return {"decisions": [_none(index) for index in range(count)]}

    validate_candidate_pairs_batched(
        pairs,
        skills,
        {skill.id: _contract(skill) for skill in skills},
        judge=Judge(),
        cache_path=tmp_path / "relations.json",
        job_options=LLMJobOptions(
            concurrency=1,
            rate_limit_per_minute=180,
            max_retries=0,
            progress_every=0,
        ),
        max_pairs=2,
        max_prompt_tokens=48_000,
        count_request_tokens=lambda _pairs: 1,
    )

    assert Gate.instances == 1
    assert Gate.waits == 2


def test_validator_uses_judge_token_counter_by_default(tmp_path: Path) -> None:
    skills = [_skill(index) for index in range(3)]
    pairs = [_pair(skills[0], skill) for skill in skills[1:]]
    counted: list[tuple[tuple[str, str], ...]] = []

    class Judge:
        model_id = "test-model"

        def count_request_tokens(
            self,
            request: tuple[CandidatePair, ...],
            _skills: dict[str, SkillNode],
            _contracts: dict[str, SkillContract],
        ) -> int:
            counted.append(tuple(pair.key for pair in request))
            return 100

        def judge(self, request: tuple[CandidatePair, ...], *_args: object) -> dict[str, Any]:
            return {"decisions": [_none(index) for index in range(len(request))]}

    decisions = validate_candidate_pairs_batched(
        pairs,
        skills,
        {skill.id: _contract(skill) for skill in skills},
        judge=Judge(),
        cache_path=tmp_path / "relations.json",
        job_options=LLMJobOptions(concurrency=1, max_retries=0, progress_every=0),
        max_pairs=4,
        max_prompt_tokens=48_000,
    )

    assert len(decisions) == 2
    assert counted


def test_exhausted_transport_error_fails_batch_without_splitting(tmp_path: Path) -> None:
    skills = [_skill(index) for index in range(3)]
    pairs = [_pair(skills[0], skill) for skill in skills[1:]]
    calls: list[int] = []

    class Judge:
        model_id = "test-model"

        def judge(self, request: tuple[CandidatePair, ...], *_args: object) -> dict[str, Any]:
            calls.append(len(request))
            raise LLMRequestError("upstream unavailable", status_code=503, retryable=True)

    with pytest.raises(LargeScaleRelationValidationError, match="transport failed"):
        validate_candidate_pairs_batched(
            pairs,
            skills,
            {skill.id: _contract(skill) for skill in skills},
            judge=Judge(),
            cache_path=tmp_path / "relations.json",
            job_options=LLMJobOptions(
                concurrency=1,
                max_retries=1,
                retry_backoff_seconds=0,
                progress_every=0,
            ),
            max_pairs=2,
            max_prompt_tokens=48_000,
            count_request_tokens=lambda _pairs: 1,
        )

    assert calls == [2, 2]


def test_relation_cache_key_covers_pair_local_prompt_inputs(tmp_path: Path) -> None:
    skills = [_skill(index) for index in range(2)]
    contracts = {skill.id: _contract(skill) for skill in skills}
    base = _pair(skills[0], skills[1])
    changed = CandidatePair(
        skill_a=base.skill_a,
        skill_b=base.skill_b,
        hits=(
            CandidateHit(
                channel="handoff",
                query_skill=base.skill_a,
                matched_skill=base.skill_b,
                rank=1,
                query_field="produces:changed-output",
                matched_field="requires:changed-input",
            ),
        ),
    )
    calls = 0

    class Judge:
        model_id = "test-model"

        def judge(self, request: tuple[CandidatePair, ...], *_args: object) -> dict[str, Any]:
            nonlocal calls
            calls += 1
            return {"decisions": [_none(index) for index in range(len(request))]}

    options = LLMJobOptions(concurrency=1, max_retries=0, progress_every=0)
    cache_path = tmp_path / "relations.json"
    validate_candidate_pairs_batched(
        [base],
        skills,
        contracts,
        judge=Judge(),
        cache_path=cache_path,
        job_options=options,
        count_request_tokens=lambda _pairs: 1,
    )
    validate_candidate_pairs_batched(
        [changed],
        skills,
        contracts,
        judge=Judge(),
        cache_path=cache_path,
        job_options=options,
        count_request_tokens=lambda _pairs: 1,
        allowed_orphan_cache_keys=set(json.loads(cache_path.read_text(encoding="utf-8"))),
    )

    assert calls == 2


def test_relation_validation_rejects_orphaned_cache_before_judge_call(tmp_path: Path) -> None:
    skills = [_skill(index) for index in range(2)]
    contracts = {skill.id: _contract(skill) for skill in skills}
    cached_pair = _pair(skills[0], skills[1])
    changed_pair = CandidatePair(
        skill_a=cached_pair.skill_a,
        skill_b=cached_pair.skill_b,
        hits=(
            CandidateHit(
                channel="handoff",
                query_skill=cached_pair.skill_a,
                matched_skill=cached_pair.skill_b,
                rank=1,
                query_field="produces:changed-output",
                matched_field="requires:changed-input",
            ),
        ),
    )
    calls = 0

    class Judge:
        model_id = "test-model"

        def judge(self, request: tuple[CandidatePair, ...], *_args: object) -> dict[str, Any]:
            nonlocal calls
            calls += 1
            return {"decisions": [_none(index) for index in range(len(request))]}

    options = LLMJobOptions(concurrency=1, max_retries=0, progress_every=0)
    cache_path = tmp_path / "relations.json"
    validate_candidate_pairs_batched(
        [cached_pair],
        skills,
        contracts,
        judge=Judge(),
        cache_path=cache_path,
        job_options=options,
        count_request_tokens=lambda _pairs: 1,
    )

    with pytest.raises(LargeScaleRelationValidationError, match="not represented"):
        validate_candidate_pairs_batched(
            [changed_pair],
            skills,
            contracts,
            judge=Judge(),
            cache_path=cache_path,
            job_options=options,
            count_request_tokens=lambda _pairs: 1,
        )

    assert calls == 1


def test_relation_validation_allows_only_declared_orphan_cache_keys(tmp_path: Path) -> None:
    skills = [_skill(index) for index in range(3)]
    contracts = {skill.id: _contract(skill) for skill in skills}
    cached_pairs = [_pair(skills[0], skills[1]), _pair(skills[0], skills[2])]
    changed_pair = CandidatePair(
        skill_a=cached_pairs[0].skill_a,
        skill_b=cached_pairs[0].skill_b,
        hits=(
            CandidateHit(
                channel="handoff",
                query_skill=cached_pairs[0].skill_a,
                matched_skill=cached_pairs[0].skill_b,
                rank=1,
                query_field="produces:changed-output",
                matched_field="requires:changed-input",
            ),
        ),
    )
    calls = 0

    class Judge:
        model_id = "test-model"

        def judge(self, request: tuple[CandidatePair, ...], *_args: object) -> dict[str, Any]:
            nonlocal calls
            calls += 1
            return {"decisions": [_none(index) for index in range(len(request))]}

    options = LLMJobOptions(concurrency=1, max_retries=0, progress_every=0)
    cache_path = tmp_path / "relations.json"
    validate_candidate_pairs_batched(
        cached_pairs,
        skills,
        contracts,
        judge=Judge(),
        cache_path=cache_path,
        job_options=options,
        count_request_tokens=lambda _pairs: 1,
    )
    cache_keys = sorted(json.loads(cache_path.read_text(encoding="utf-8")))

    with pytest.raises(LargeScaleRelationValidationError, match="not represented"):
        validate_candidate_pairs_batched(
            [changed_pair],
            skills,
            contracts,
            judge=Judge(),
            cache_path=cache_path,
            job_options=options,
            count_request_tokens=lambda _pairs: 1,
            allowed_orphan_cache_keys={cache_keys[0]},
        )

    assert calls == 1

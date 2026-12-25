from __future__ import annotations

import json
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from skillfabric.graph.models import EvidenceRef
from skillfabric.graph.semantic.models import CandidateHit, CandidatePair, RelationDecision
from skillfabric.graph.semantic.projection import DependencyCycleError
from skillfabric.registry.models import SkillNode

import skillfabric_experiments.graph_build.large_scale.cycle_projection as cycle_projection_module
from skillfabric_experiments.graph_build.large_scale.cycle_checkpoint import (
    CycleCheckpointIdentity,
    CycleProjectionCheckpoint,
)
from skillfabric_experiments.graph_build.large_scale.cycle_graph import analyze_dependency_graph
from skillfabric_experiments.graph_build.large_scale.cycle_projection import (
    CycleProjectionBudgetExceeded,
    CycleProjectionOptions,
    CycleRequestController,
    project_relation_decisions_batched,
)
from skillfabric_experiments.graph_build.large_scale.prompting import (
    LARGE_SCALE_CYCLE_PROMPT_FINGERPRINT,
    LARGE_SCALE_CYCLE_PROMPT_ID,
)


def _skill(name: str) -> SkillNode:
    return SkillNode(
        id=f"skill:{name}",
        type="skill",
        name=name,
        description=f"Process {name}.",
        raw_text=f"# {name}\nProduce {name} output.\nConsume prior output.\n",
        content_hash=f"hash-{name}",
    )


def _decision(source: SkillNode, target: SkillNode, confidence: float) -> RelationDecision:
    skill_a, skill_b = sorted((source.id, target.id))
    evidence = (
        EvidenceRef(skill=source.id, line=2, text=source.raw_text.splitlines()[1]),
        EvidenceRef(skill=target.id, line=3, text=target.raw_text.splitlines()[2]),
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
        relation="depend_on",
        source_skill=source.id,
        target_skill=target.id,
        confidence=confidence,
        reason="Fixture hard handoff.",
        evidence=evidence,
    )


def _two_cycles() -> tuple[list[RelationDecision], list[SkillNode]]:
    skills = [_skill(name) for name in ("a", "b", "c", "d", "e", "f")]
    by_name = {skill.name: skill for skill in skills}
    decisions = [
        _decision(by_name["a"], by_name["b"], 0.9),
        _decision(by_name["b"], by_name["c"], 0.9),
        _decision(by_name["c"], by_name["a"], 0.9),
        _decision(by_name["d"], by_name["e"], 0.7),
        _decision(by_name["e"], by_name["f"], 0.7),
        _decision(by_name["f"], by_name["d"], 0.7),
    ]
    return decisions, skills


def _three_overlapping_cycles() -> tuple[list[RelationDecision], list[SkillNode]]:
    skills = [_skill(name) for name in ("a", "b", "c", "d", "e")]
    by_name = {skill.name: skill for skill in skills}
    decisions = [_decision(by_name["a"], by_name["b"], 0.95)]
    for name in ("c", "d", "e"):
        decisions.extend(
            (
                _decision(by_name["b"], by_name[name], 0.8),
                _decision(by_name[name], by_name["a"], 0.8),
            )
        )
    return decisions, skills


def _options(**overrides: object) -> CycleProjectionOptions:
    values: dict[str, object] = {
        "concurrency_tiers": (2, 4),
        "max_inflight_prompt_tokens": 1_000_000,
        "rate_limit_per_minute": 1_000_000.0,
        "max_cycle_reviews": 100,
        "max_provider_attempts": 100,
        "max_estimated_prompt_tokens": 100_000_000,
        "max_wall_seconds": 60.0,
        "circuit_breaker_threshold": 3,
        "progress_every": 1,
    }
    values.update(overrides)
    return CycleProjectionOptions(**values)


class _FakeAdjudicator:
    model_id = "openai/responses/gpt-5.6-luna"

    def __init__(
        self,
        *,
        barrier: threading.Barrier | None = None,
        fail_skill: str | None = None,
        keep_all: bool = False,
        reverse_delays: bool = False,
    ) -> None:
        self.config = SimpleNamespace(
            model=self.model_id,
            reasoning_effort="medium",
        )
        self.barrier = barrier
        self.fail_skill = fail_skill
        self.keep_all = keep_all
        self.reverse_delays = reverse_delays
        self.calls: list[tuple[tuple[str, str], ...]] = []
        self._lock = threading.Lock()

    def adjudicate(
        self,
        decisions: tuple[RelationDecision, ...],
        _skills: dict[str, SkillNode],
        *,
        request_gate: object,
    ) -> list[RelationDecision]:
        request_gate.before_request(100)  # type: ignore[attr-defined]
        pair_keys = tuple(item.candidate.key for item in decisions)
        with self._lock:
            self.calls.append(pair_keys)
        if self.fail_skill is not None and any(
            self.fail_skill in pair_key for pair_key in pair_keys
        ):
            raise DependencyCycleError("fixture cycle failure")
        if self.barrier is not None:
            self.barrier.wait(timeout=2)
        if self.reverse_delays:
            delay = 0.02 if pair_keys[0][0] < "skill:d" else 0.0
            time.sleep(delay)
        if self.keep_all:
            return list(decisions)
        return [
            replace(item, relation="compose_with") if index == 0 else item
            for index, item in enumerate(decisions)
        ]


class _RetryingUniqueEdgeAdjudicator(_FakeAdjudicator):
    def adjudicate(
        self,
        decisions: tuple[RelationDecision, ...],
        _skills: dict[str, SkillNode],
        *,
        request_gate: object,
    ) -> list[RelationDecision]:
        request_gate.before_request(100)  # type: ignore[attr-defined]
        with self._lock:
            self.calls.append(tuple(item.candidate.key for item in decisions))
            call_count = len(self.calls)
        if call_count == 2:
            request_gate.on_transport_error(TimeoutError("fixture retry"))  # type: ignore[attr-defined]
        shared = ("skill:a", "skill:b")
        weakened = next(item.candidate.key for item in decisions if item.candidate.key != shared)
        return [
            replace(item, relation="compose_with") if item.candidate.key == weakened else item
            for item in decisions
        ]


class _AlwaysFailAdjudicator(_FakeAdjudicator):
    def adjudicate(
        self,
        decisions: tuple[RelationDecision, ...],
        _skills: dict[str, SkillNode],
        *,
        request_gate: object,
    ) -> list[RelationDecision]:
        request_gate.before_request(100)  # type: ignore[attr-defined]
        with self._lock:
            self.calls.append(tuple(item.candidate.key for item in decisions))
        raise DependencyCycleError("fixture cycle failure")


class _HighPrecisionAdjudicator(_FakeAdjudicator):
    def adjudicate(
        self,
        decisions: tuple[RelationDecision, ...],
        _skills: dict[str, SkillNode],
        *,
        request_gate: object,
    ) -> list[RelationDecision]:
        request_gate.before_request(100)  # type: ignore[attr-defined]
        with self._lock:
            self.calls.append(tuple(item.candidate.key for item in decisions))
        return [
            replace(
                item,
                relation="compose_with",
                confidence=0.123456789,
            )
            if index == 0
            else item
            for index, item in enumerate(decisions)
        ]


class _BlockingAdjudicator(_FakeAdjudicator):
    def __init__(self) -> None:
        super().__init__()
        self.started = threading.Event()
        self.release = threading.Event()

    def adjudicate(
        self,
        decisions: tuple[RelationDecision, ...],
        skills: dict[str, SkillNode],
        *,
        request_gate: object,
    ) -> list[RelationDecision]:
        self.started.set()
        if not self.release.wait(timeout=2):
            raise TimeoutError("fixture release was not signaled")
        return super().adjudicate(
            decisions,
            skills,
            request_gate=request_gate,
        )


def _project(
    tmp_path: Path,
    adjudicator: _FakeAdjudicator,
    *,
    options: CycleProjectionOptions | None = None,
):
    decisions, skills = _two_cycles()
    return project_relation_decisions_batched(
        decisions,
        skills,
        cycle_adjudicator=adjudicator,
        checkpoint_root=tmp_path / "cycle_projection",
        report_path=tmp_path / "cycle_projection.json",
        base_relation_sha256="sha256:" + "a" * 64,
        options=options or _options(),
    )


def _checkpoint(tmp_path: Path) -> CycleProjectionCheckpoint:
    return CycleProjectionCheckpoint.open(
        tmp_path / "cycle_projection",
        CycleCheckpointIdentity(
            strategy_version="scc-edge-disjoint-v1",
            base_relation_sha256="sha256:" + "a" * 64,
            prompt_id=LARGE_SCALE_CYCLE_PROMPT_ID,
            prompt_fingerprint=LARGE_SCALE_CYCLE_PROMPT_FINGERPRINT,
            model="openai/responses/gpt-5.6-luna",
            reasoning_effort="medium",
        ),
    )


def test_independent_cycles_execute_concurrently_and_finish_as_a_dag(
    tmp_path: Path,
) -> None:
    adjudicator = _FakeAdjudicator(barrier=threading.Barrier(2))

    result = _project(tmp_path, adjudicator)

    assert len(adjudicator.calls) == 2
    assert result.cycle_review_count == 2
    assert analyze_dependency_graph(result.decisions).stats.cyclic_scc_count == 0
    assert _checkpoint(tmp_path).complete is True


def test_completion_order_does_not_change_merged_projection(tmp_path: Path) -> None:
    first = _project(tmp_path / "first", _FakeAdjudicator(reverse_delays=True))
    second = _project(tmp_path / "second", _FakeAdjudicator(reverse_delays=False))

    assert [item.to_dict() for item in first.decisions] == [
        item.to_dict() for item in second.decisions
    ]
    assert [item.to_dict() for item in first.edges] == [item.to_dict() for item in second.edges]


def test_transport_retry_demotes_the_next_persisted_concurrency_tier(
    tmp_path: Path,
) -> None:
    decisions, skills = _three_overlapping_cycles()
    adjudicator = _RetryingUniqueEdgeAdjudicator()

    result = project_relation_decisions_batched(
        decisions,
        skills,
        cycle_adjudicator=adjudicator,
        checkpoint_root=tmp_path / "cycle_projection",
        report_path=tmp_path / "cycle_projection.json",
        base_relation_sha256="sha256:" + "a" * 64,
        options=_options(concurrency_tiers=(2, 3, 4)),
    )

    checkpoint = _checkpoint(tmp_path)
    assert result.cycle_review_count == 3
    assert checkpoint.transport_failure_count == 1
    assert checkpoint.concurrency_tier_index == 1
    manifests = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((checkpoint.root / "waves").glob("*/manifest.json"))
    ]
    assert [item["transport_failure_count_at_start"] for item in manifests] == [0, 0, 1]


def test_interrupted_wave_reports_durable_slot_progress(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    failing = _FakeAdjudicator(fail_skill="skill:d")

    with pytest.raises(DependencyCycleError, match="fixture cycle failure"):
        _project(tmp_path, failing)

    interrupted = _checkpoint(tmp_path)
    assert interrupted.pending_wave is not None
    assert len(interrupted.response_slots()) == 1
    report = json.loads((tmp_path / "cycle_projection.json").read_text(encoding="utf-8"))
    assert report["schema_version"] == 2
    assert report["state"] == "interrupted"
    assert report["cycle_review_count"] == 0
    assert report["durable_cycle_count"] == 1
    assert report["active_wave"] == {
        "wave_index": 1,
        "cycle_count": 2,
        "checkpointed_cycle_count": 1,
        "remaining_cycle_count": 1,
        "progress_percent": 50.0,
        "configured_concurrency": 2,
        "effective_concurrency": 2,
        "checkpoint_granularity": "one_response_per_cycle",
    }
    assert report["budgets"]["cycle_reviews"] == {
        "limit": 100,
        "reserved": 2,
        "remaining": 98,
    }
    assert report["budgets"]["provider_attempts"] == {
        "limit": 100,
        "used": 2,
        "remaining": 98,
    }
    assert "[projection] checkpoint wave=1 completed=1/2 remaining=1" in capsys.readouterr().err


def test_active_wave_report_exists_before_the_first_provider_response(tmp_path: Path) -> None:
    adjudicator = _BlockingAdjudicator()
    errors: list[BaseException] = []

    def project() -> None:
        try:
            _project(tmp_path, adjudicator)
        except BaseException as exc:  # noqa: BLE001 - test thread must surface failures.
            errors.append(exc)

    thread = threading.Thread(target=project)
    thread.start()
    assert adjudicator.started.wait(timeout=2)

    report = json.loads((tmp_path / "cycle_projection.json").read_text(encoding="utf-8"))
    assert report["state"] == "running"
    assert report["durable_cycle_count"] == 0
    assert report["active_wave"]["checkpointed_cycle_count"] == 0
    assert report["active_wave"]["remaining_cycle_count"] == 2
    assert report["active_wave"]["effective_concurrency"] == 2

    adjudicator.release.set()
    thread.join(timeout=3)
    assert not thread.is_alive()
    assert errors == []


def test_resume_submits_only_missing_response_slots(tmp_path: Path) -> None:
    failing = _FakeAdjudicator(fail_skill="skill:d")
    with pytest.raises(DependencyCycleError, match="fixture cycle failure"):
        _project(tmp_path, failing)
    resumed = _FakeAdjudicator()

    result = _project(tmp_path, resumed)

    assert len(resumed.calls) == 1
    assert analyze_dependency_graph(result.decisions).stats.cyclic_scc_count == 0
    assert _checkpoint(tmp_path).complete is True


def test_complete_report_has_no_active_wave_and_preserves_budget_accounting(
    tmp_path: Path,
) -> None:
    result = _project(tmp_path, _FakeAdjudicator())

    report = json.loads((tmp_path / "cycle_projection.json").read_text(encoding="utf-8"))
    assert report["schema_version"] == 2
    assert report["state"] == "complete"
    assert report["cycle_review_count"] == result.cycle_review_count == 2
    assert report["durable_cycle_count"] == 2
    assert report["active_wave"] is None
    assert report["budgets"]["cycle_reviews"] == {
        "limit": 100,
        "reserved": 2,
        "remaining": 98,
    }
    assert report["budgets"]["estimated_prompt_tokens"] == {
        "limit": 100_000_000,
        "used": 200,
        "remaining": 99_999_800,
    }
    assert report["budgets"]["wall_seconds"]["limit"] == 60.0
    assert 0.0 <= report["budgets"]["wall_seconds"]["remaining"] <= 60.0


def test_resume_accepts_a_lower_concurrency_tier_configuration(tmp_path: Path) -> None:
    initial = _project(
        tmp_path,
        _FakeAdjudicator(),
        options=_options(concurrency_tiers=(2, 4)),
    )
    assert initial.cycle_review_count == 2
    resumed = _FakeAdjudicator()

    result = _project(
        tmp_path,
        resumed,
        options=_options(concurrency_tiers=(1,)),
    )

    assert result == initial
    assert resumed.calls == []
    assert _checkpoint(tmp_path).concurrency_tier_index == 0


def test_checkpoint_resume_preserves_canonical_confidence_precision(tmp_path: Path) -> None:
    initial = _project(tmp_path, _HighPrecisionAdjudicator())

    resumed = _project(tmp_path, _HighPrecisionAdjudicator())

    assert resumed == initial
    assert {item.confidence for item in initial.decisions if item.relation == "compose_with"} == {
        0.123457
    }


def test_pending_wave_respects_a_lower_runtime_concurrency_limit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    with pytest.raises(DependencyCycleError, match="fixture cycle failure"):
        _project(
            tmp_path,
            _AlwaysFailAdjudicator(),
            options=_options(concurrency_tiers=(2,)),
        )
    assert _checkpoint(tmp_path).missing_slots() == (0, 1)

    original = cycle_projection_module.run_llm_jobs
    observed: list[int] = []

    def capturing_run_llm_jobs(*args, options, **kwargs):
        observed.append(options.concurrency)
        return original(*args, options=options, **kwargs)

    monkeypatch.setattr(
        cycle_projection_module,
        "run_llm_jobs",
        capturing_run_llm_jobs,
    )

    result = _project(
        tmp_path,
        _FakeAdjudicator(),
        options=_options(concurrency_tiers=(1,)),
    )

    assert observed == [1]
    assert result.cycle_review_count == 2
    assert analyze_dependency_graph(result.decisions).stats.cyclic_scc_count == 0


def test_all_keep_response_fails_without_checkpointing_a_slot(tmp_path: Path) -> None:
    with pytest.raises(DependencyCycleError, match="did not weaken"):
        _project(tmp_path, _FakeAdjudicator(keep_all=True))

    assert _checkpoint(tmp_path).response_slots() == {}


def test_budget_exhaustion_is_checkpointed_and_reported(tmp_path: Path) -> None:
    with pytest.raises(CycleProjectionBudgetExceeded, match="provider attempt"):
        _project(
            tmp_path,
            _FakeAdjudicator(),
            options=_options(max_provider_attempts=1),
        )

    checkpoint = _checkpoint(tmp_path)
    assert checkpoint.provider_attempt_count == 1
    report = (tmp_path / "cycle_projection.json").read_text(encoding="utf-8")
    assert '"state": "budget_exhausted"' in report


def test_request_controller_enforces_attempt_and_token_budgets_before_submission() -> None:
    options = _options(
        max_provider_attempts=1,
        max_estimated_prompt_tokens=100,
    )
    controller = CycleRequestController(options)

    controller.before_request(60)

    with pytest.raises(CycleProjectionBudgetExceeded, match="provider attempt"):
        controller.before_request(10)
    assert controller.provider_attempt_count == 1
    assert controller.estimated_prompt_tokens == 60


def test_request_budgets_and_wall_time_continue_across_resume(tmp_path: Path) -> None:
    checkpoint = _checkpoint(tmp_path)
    now = [10.0]
    options = _options(max_provider_attempts=1, max_wall_seconds=5.0)
    first = CycleRequestController(
        options,
        checkpoint=checkpoint,
        clock=lambda: now[0],
        sleeper=lambda _seconds: None,
    )

    first.before_request(60)
    first.on_transport_error(TimeoutError("fixture"))
    now[0] += 4.0
    first.persist_elapsed()

    reloaded = _checkpoint(tmp_path)
    assert reloaded.provider_attempt_count == 1
    assert reloaded.estimated_prompt_tokens == 60
    assert reloaded.transport_failure_count == 1
    assert reloaded.elapsed_seconds == 4.0

    resumed = CycleRequestController(
        options,
        checkpoint=reloaded,
        clock=lambda: now[0],
        sleeper=lambda _seconds: None,
    )
    with pytest.raises(CycleProjectionBudgetExceeded, match="provider attempt"):
        resumed.before_request(10)

    wall_options = _options(max_provider_attempts=10, max_wall_seconds=5.0)
    wall_resumed = CycleRequestController(
        wall_options,
        checkpoint=reloaded,
        clock=lambda: now[0],
        sleeper=lambda _seconds: None,
    )
    now[0] += 1.1
    with pytest.raises(CycleProjectionBudgetExceeded, match="wall-time"):
        wall_resumed.before_request(10)


def test_projection_options_validate_and_advance_concurrency_tiers() -> None:
    options = _options(concurrency_tiers=(2, 3, 4))

    assert [options.concurrency_for_wave(index) for index in range(1, 6)] == [
        2,
        3,
        4,
        4,
        4,
    ]
    assert options.next_tier_index(0, had_transport_errors=False) == 1
    assert options.next_tier_index(1, had_transport_errors=False) == 2
    assert options.next_tier_index(2, had_transport_errors=False) == 2
    assert options.next_tier_index(2, had_transport_errors=True) == 1
    assert options.next_tier_index(0, had_transport_errors=True) == 0

    with pytest.raises(ValueError, match="strictly increasing"):
        _options(concurrency_tiers=(2, 2))


def test_zero_rate_limit_disables_request_spacing() -> None:
    sleeps: list[float] = []
    controller = CycleRequestController(
        _options(rate_limit_per_minute=0.0),
        clock=lambda: 10.0,
        sleeper=sleeps.append,
    )

    controller.before_request(10)
    controller.before_request(10)

    assert sleeps == []


def test_request_spacing_cannot_schedule_a_provider_call_past_wall_budget() -> None:
    now = [10.0]
    sleeps: list[float] = []
    controller = CycleRequestController(
        _options(
            rate_limit_per_minute=60.0,
            max_wall_seconds=0.5,
        ),
        clock=lambda: now[0],
        sleeper=sleeps.append,
    )

    controller.before_request(10)

    with pytest.raises(CycleProjectionBudgetExceeded, match="wall-time"):
        controller.before_request(10)
    assert controller.provider_attempt_count == 1
    assert controller.estimated_prompt_tokens == 10
    assert sleeps == []

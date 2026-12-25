from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from skillfabric.graph.models import EvidenceRef
from skillfabric.graph.semantic.models import CandidateHit, CandidatePair
from skillfabric.registry.models import SkillNode

from skillfabric_experiments.graph_build.large_scale.quality import (
    QualityReplayError,
    _blind_review_messages,
    evaluate_quality_replay,
    run_blind_relation_review,
)
from skillfabric_experiments.graph_build.models import FORMAL_BUILD_PROTOCOL


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")


def test_blind_review_user_task_uses_provider_safe_schema_language() -> None:
    user = _blind_review_messages({"pair": ["skill:alpha", "skill:beta"]})[1]["content"]

    assert "specified JSON format" in user
    assert "trusted schema" not in user


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _write_usage(path: Path, *, operation: str, build_id: str, total_tokens: int) -> None:
    _write_jsonl(
        path,
        [
            {
                "timestamp": "2026-07-18T00:00:00Z",
                "call_id": f"call-{build_id}",
                "operation": operation,
                "model": "openai/responses/gpt-5.6-luna",
                "prompt_tokens": total_tokens - 1,
                "completion_tokens": 1,
                "total_tokens": total_tokens,
                "cached_prompt_tokens": 0,
                "cache_write_prompt_tokens": 0,
                "billable_prompt_tokens": total_tokens - 1,
                "cost_usd": 0.0,
                "estimated": False,
                "pricing_known": True,
                "pricing_source": "test",
                "duration_ms": 1,
                "status": "completed",
                "error": None,
                "metadata": {"build_id": build_id},
            }
        ],
    )


def _workspace(
    root: Path,
    *,
    optimized: bool,
    relation: str,
    total_tokens: int,
    decision_seconds: float,
) -> Path:
    first = SkillNode(
        id="skill:alpha",
        type="skill",
        name="alpha",
        description="Produce a table.",
        raw_text="# Alpha\nProduce a normalized table.\n",
        content_hash="hash-alpha",
    )
    second = SkillNode(
        id="skill:beta",
        type="skill",
        name="beta",
        description="Consume a table.",
        raw_text="# Beta\nConsume a normalized table.\n",
        content_hash="hash-beta",
    )
    pair = CandidatePair(
        skill_a=first.id,
        skill_b=second.id,
        hits=(
            CandidateHit(
                channel="handoff",
                query_skill=first.id,
                matched_skill=second.id,
                rank=1,
                query_field="produces:table",
                matched_field="requires:table",
                evidence=(
                    EvidenceRef(skill=first.id, line=2, text="Produce a normalized table."),
                    EvidenceRef(skill=second.id, line=2, text="Consume a normalized table."),
                ),
            ),
        ),
    )
    decision = {
        "candidate": pair.to_dict(),
        "relation": relation,
        "source_skill": first.id,
        "target_skill": second.id,
        "confidence": 0.9,
        "reason": "The first stage produces the table used by the second stage.",
        "evidence": [
            {"skill": first.id, "line": 2, "text": "Produce a normalized table."},
            {"skill": second.id, "line": 2, "text": "Consume a normalized table."},
        ],
    }
    _write_jsonl(
        root / "graph" / "registry.jsonl",
        [first.to_dict(include_raw_text=True), second.to_dict(include_raw_text=True)],
    )
    _write_jsonl(root / "graph" / "relation_decisions.jsonl", [decision])
    operation = "graph.large_scale_semantic_relation" if optimized else "graph.semantic_relation"
    _write_json(
        root / "reports" / "build_summary.json",
        {
            "build_id": root.name,
            "builder": FORMAL_BUILD_PROTOCOL.builder_dict(),
            "embedding": FORMAL_BUILD_PROTOCOL.embedding_dict(),
            "candidate_pair_count": 1,
            "contract_cache_hits": 0,
            "relation_cache_hits": 0,
            "stage_wall_time_seconds": {"decisions": decision_seconds},
            "llm_usage": {"by_operation": {operation: {"total_tokens": total_tokens}}},
        },
    )
    _write_usage(
        root / "reports" / "llm_usage.jsonl",
        operation=operation,
        build_id=root.name,
        total_tokens=total_tokens,
    )
    if optimized:
        _write_json(
            root / "build_request.json",
            {"protocol": FORMAL_BUILD_PROTOCOL.to_dict()},
        )
        _write_json(
            root / "cache" / "relation_decisions.metrics.json",
            {
                "schema_version": 1,
                "total_pair_count": 1,
                "cache_hit_pair_count": 0,
                "initial_batch_count": 1,
                "initial_complete_batch_count": 1,
                "initial_pair_count": 1,
                "initial_accepted_pair_count": 1,
                "fallback_batch_count": 0,
                "fallback_pair_attempt_count": 0,
                "total_batch_request_count": 1,
                "closed_pair_count": 1,
            },
        )
        (root / "graph" / "embeddings.json").write_bytes(b"m" * 40)
        (root / "graph" / "embeddings.npy").write_bytes(b"v" * 60)
    else:
        (root / "graph" / "embeddings.json").write_bytes(b"v" * 1000)
    return root


def _quality_report(tmp_path: Path) -> tuple[dict[str, Any], Path, Path]:
    baseline = _workspace(
        tmp_path / "baseline",
        optimized=False,
        relation="depend_on",
        total_tokens=400,
        decision_seconds=100.0,
    )
    candidate = _workspace(
        tmp_path / "candidate",
        optimized=True,
        relation="compose_with",
        total_tokens=200,
        decision_seconds=40.0,
    )
    return (
        evaluate_quality_replay(baseline, candidate, expected_pair_count=1),
        baseline,
        candidate,
    )


def test_quality_replay_enforces_exact_closure_and_performance_thresholds(
    tmp_path: Path,
) -> None:
    report, _baseline, _candidate = _quality_report(tmp_path)

    assert report["candidate_parity"] == {
        "exact": True,
        "baseline_pair_count": 1,
        "candidate_pair_count": 1,
    }
    assert report["relation_quality"]["schema_valid_rate"] == 1.0
    assert report["relation_quality"]["evidence_valid_rate"] == 1.0
    assert report["relation_quality"]["disagreement_count"] == 1
    assert report["performance"]["relation_token_reduction"] == 0.5
    assert report["performance"]["relation_wall_time_reduction"] == 0.6
    assert report["performance"]["embedding_size_reduction_factor"] == 10.0
    assert report["performance"]["initial_batch_complete_rate"] == 1.0
    assert report["offline_gate"]["passed"] is True


def test_quality_replay_rejects_candidate_protocol_drift(tmp_path: Path) -> None:
    _report, baseline, candidate = _quality_report(tmp_path)
    request_path = candidate / "build_request.json"
    request = json.loads(request_path.read_text(encoding="utf-8"))
    request["protocol"]["relation_batching"]["max_pairs"] = 2
    _write_json(request_path, request)

    with pytest.raises(QualityReplayError, match="formal build protocol"):
        evaluate_quality_replay(baseline, candidate, expected_pair_count=1)


def test_quality_replay_uses_append_only_usage_instead_of_stale_resume_summary(
    tmp_path: Path,
) -> None:
    report, baseline, candidate = _quality_report(tmp_path)
    for workspace in (baseline, candidate):
        summary_path = workspace / "reports" / "build_summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        operation = next(iter(summary["llm_usage"]["by_operation"]))
        summary["llm_usage"]["by_operation"][operation]["total_tokens"] = 1
        _write_json(summary_path, summary)

    replayed = evaluate_quality_replay(baseline, candidate, expected_pair_count=1)

    assert replayed["performance"]["baseline_relation_tokens"] == 400
    assert replayed["performance"]["candidate_relation_tokens"] == 200
    assert replayed["performance"]["relation_token_reduction"] == 0.5
    assert report["performance"] == replayed["performance"]


def test_blind_review_maps_swapped_presentations_to_candidate_win(tmp_path: Path) -> None:
    report, baseline, candidate = _quality_report(tmp_path)
    calls: list[dict[str, Any]] = []

    class Judge:
        model_id = "gpt-5.6-terra"
        reasoning_effort = "medium"

        def judge(self, payload: dict[str, Any]) -> dict[str, str]:
            calls.append(payload)
            return {
                "winner": "B" if len(calls) == 1 else "A",
                "hard_handoff": "equivalent",
                "reason": "The candidate classification is better supported.",
            }

    reviewed = run_blind_relation_review(report, baseline, candidate, judge=Judge())

    assert len(calls) == 2
    assert calls[0]["decision_A"] == report["disagreements"][0]["baseline"]
    assert calls[1]["decision_A"] == report["disagreements"][0]["candidate"]
    assert reviewed["summary"] == {
        "candidate_wins": 1,
        "baseline_wins": 0,
        "ties": 0,
        "third_adjudications": 0,
        "confirmed_hard_relation_regressions": 0,
        "passed": True,
    }


def test_blind_review_rejects_a_truncated_quality_report(tmp_path: Path) -> None:
    report, baseline, candidate = _quality_report(tmp_path)
    report["disagreements"] = []
    report["relation_quality"]["disagreement_count"] = 0

    class Judge:
        model_id = "gpt-5.6-terra"
        reasoning_effort = "medium"

        def judge(self, _payload: dict[str, Any]) -> dict[str, str]:
            raise AssertionError("a stale report must fail before judging")

    with pytest.raises(QualityReplayError, match="drifted"):
        run_blind_relation_review(report, baseline, candidate, judge=Judge())


def test_blind_review_uses_third_adjudication_for_position_sensitive_result(
    tmp_path: Path,
) -> None:
    report, baseline, candidate = _quality_report(tmp_path)
    responses = iter(
        [
            {"winner": "A", "hard_handoff": "equivalent", "reason": "First position."},
            {"winner": "A", "hard_handoff": "equivalent", "reason": "First position."},
            {"winner": "tie", "hard_handoff": "equivalent", "reason": "Equivalent."},
        ]
    )

    class Judge:
        model_id = "gpt-5.6-terra"
        reasoning_effort = "medium"

        def judge(self, _payload: dict[str, Any]) -> dict[str, str]:
            return next(responses)

    reviewed = run_blind_relation_review(report, baseline, candidate, judge=Judge())

    assert reviewed["summary"]["third_adjudications"] == 1
    assert reviewed["summary"]["ties"] == 1


def test_blind_review_rejects_confirmed_hard_relation_regression(tmp_path: Path) -> None:
    report, baseline, candidate = _quality_report(tmp_path)
    responses = iter(
        [
            {"winner": "A", "hard_handoff": "A", "reason": "Hard handoff is explicit."},
            {"winner": "B", "hard_handoff": "B", "reason": "Hard handoff is explicit."},
        ]
    )

    class Judge:
        model_id = "gpt-5.6-terra"
        reasoning_effort = "medium"

        def judge(self, _payload: dict[str, Any]) -> dict[str, str]:
            return next(responses)

    reviewed = run_blind_relation_review(report, baseline, candidate, judge=Judge())

    assert reviewed["summary"]["baseline_wins"] == 1
    assert reviewed["summary"]["confirmed_hard_relation_regressions"] == 1
    assert reviewed["summary"]["passed"] is False


def test_blind_review_rejects_confirmed_depend_on_direction_regression(
    tmp_path: Path,
) -> None:
    baseline = _workspace(
        tmp_path / "baseline",
        optimized=False,
        relation="depend_on",
        total_tokens=400,
        decision_seconds=100.0,
    )
    candidate = _workspace(
        tmp_path / "candidate",
        optimized=True,
        relation="depend_on",
        total_tokens=200,
        decision_seconds=40.0,
    )
    decision_path = candidate / "graph" / "relation_decisions.jsonl"
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    decision["source_skill"], decision["target_skill"] = (
        decision["target_skill"],
        decision["source_skill"],
    )
    _write_jsonl(decision_path, [decision])
    report = evaluate_quality_replay(baseline, candidate, expected_pair_count=1)
    responses = iter(
        [
            {"winner": "A", "hard_handoff": "equivalent", "reason": "A has the right direction."},
            {"winner": "B", "hard_handoff": "equivalent", "reason": "B has the right direction."},
        ]
    )

    class Judge:
        model_id = "gpt-5.6-terra"
        reasoning_effort = "medium"

        def judge(self, _payload: dict[str, Any]) -> dict[str, str]:
            return next(responses)

    reviewed = run_blind_relation_review(report, baseline, candidate, judge=Judge())

    assert reviewed["summary"]["confirmed_hard_relation_regressions"] == 1
    assert reviewed["summary"]["passed"] is False

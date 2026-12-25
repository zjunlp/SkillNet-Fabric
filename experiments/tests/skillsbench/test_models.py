from __future__ import annotations

from dataclasses import FrozenInstanceError, fields

import pytest

from skillfabric_experiments.skillsbench.models import (
    AttemptRecord,
    PreparedTrial,
    StageUsage,
    TaskPreparation,
    TaskPreparationKey,
    TrialContext,
    TrialKey,
    TrialRecord,
)

FIRST_ID = "skill:first-1111111111111111"
SECOND_ID = "skill:second-2222222222222222"


def test_trial_key_and_context_are_strict_and_route_visible_only(tmp_path) -> None:
    key = TrialKey(task_id="3d-scan-calc", trial=2, method_id="skillfabric")
    context = TrialContext(
        run_id="formal-gpt54",
        key=key,
        task_digest="sha256:" + "a" * 64,
        task_query="Calculate the requested result.",
        model="gpt-5.4-mini",
        reasoning_effort="medium",
        artifact_root=tmp_path,
        graph_build_id="gsb-build-1",
    )

    payload = context.to_dict()

    visible = {
        "run_id",
        "key",
        "task_digest",
        "task_query",
        "model",
        "reasoning_effort",
        "graph_build_id",
    }
    assert {field.name for field in fields(context)} == visible | {"artifact_root"}
    assert set(payload) == visible | {"schema_version"}
    assert set(payload["key"]) == {"task_id", "trial", "method_id"}
    assert TrialContext.from_dict(payload, artifact_root=tmp_path) == context
    with pytest.raises(FrozenInstanceError):
        context.run_id = "changed"  # type: ignore[misc]


def test_prepared_trial_verifies_prompt_digest_and_never_accepts_package_paths() -> None:
    prompt = "Use the selected skill.\n\n<original_task>Do work.</original_task>\n"
    prepared = PreparedTrial.create(
        key=TrialKey("task-a", 1, "skillfabric"),
        task_digest="sha256:" + "b" * 64,
        model="gpt-5.4-mini",
        reasoning_effort="medium",
        graph_build_id="build-a",
        selected_canonical_ids=(FIRST_ID, SECOND_ID),
        method_prompt=prompt,
        route_usage=StageUsage(input_tokens=10, output_tokens=2, attempts=1),
        planner_usage=StageUsage(input_tokens=20, output_tokens=4, attempts=1),
        artifact_paths=("route/route.json", "execution_package/execution_prompt.md"),
    )

    payload = prepared.to_dict()

    assert payload["prompt_sha256"].startswith("sha256:")
    assert PreparedTrial.from_dict(payload) == prepared
    assert "package_path" not in payload
    assert "runtime_skills" not in payload
    task_preparation = TaskPreparation.from_prepared_trial(prepared)
    task_payload = task_preparation.to_dict()
    assert task_preparation.key == TaskPreparationKey("task-a", "skillfabric")
    assert "trial" not in task_payload["key"]
    assert TaskPreparation.from_dict(task_payload) == task_preparation
    with pytest.raises(ValueError, match="prompt digest"):
        PreparedTrial.from_dict({**payload, "method_prompt": prompt + "changed"})
    with pytest.raises(ValueError, match="prompt digest"):
        TaskPreparation.from_dict({**task_payload, "method_prompt": prompt + "changed"})
    with pytest.raises(ValueError, match="at most 10"):
        PreparedTrial.create(
            key=prepared.key,
            task_digest=prepared.task_digest,
            model=prepared.model,
            reasoning_effort=prepared.reasoning_effort,
            graph_build_id=prepared.graph_build_id,
            selected_canonical_ids=tuple(f"skill:item-{index:016x}" for index in range(11)),
            method_prompt=prompt,
            route_usage=StageUsage(),
            planner_usage=StageUsage(),
            artifact_paths=(),
        )


def test_prepared_and_trial_records_reject_noncanonical_selected_ids() -> None:
    invalid_id = "skill:unsafe\\name-1111111111111111"
    key = TrialKey("task-a", 1, "skillfabric")
    prompt = "<original_task>Do work.</original_task>\n"

    with pytest.raises(ValueError, match="canonical Skill ID"):
        PreparedTrial.create(
            key=key,
            task_digest="sha256:" + "a" * 64,
            model="gpt-5.4-mini",
            reasoning_effort="medium",
            graph_build_id="build-a",
            selected_canonical_ids=(invalid_id,),
            method_prompt=prompt,
            route_usage=StageUsage(),
            planner_usage=StageUsage(),
            artifact_paths=(),
        )

    with pytest.raises(ValueError, match="canonical Skill ID"):
        TrialRecord(
            key=key,
            model="gpt-5.4-mini",
            reasoning_effort="medium",
            task_digest="sha256:" + "a" * 64,
            prompt_sha256="sha256:" + "b" * 64,
            graph_build_id="build-a",
            status="pending",
            selected_canonical_ids=(invalid_id,),
        )


def test_stage_usage_requires_token_telemetry_but_allows_unknown_cost() -> None:
    usage = StageUsage(
        input_tokens=12,
        output_tokens=3,
        cache_read_input_tokens=2,
        attempts=2,
        cost_usd=None,
    )

    assert StageUsage.from_dict(usage.to_dict()) == usage
    assert usage.cost_usd is None
    with pytest.raises(ValueError, match="input_tokens"):
        StageUsage(input_tokens=-1)
    with pytest.raises(ValueError, match="finite"):
        StageUsage(cost_usd=float("nan"))


def test_stage_usage_combines_all_counts_and_preserves_unknown_cost() -> None:
    first = StageUsage(input_tokens=3, cache_read_input_tokens=2, attempts=1, cost_usd=0.25)
    second = StageUsage(
        input_tokens=2, output_tokens=4, cache_write_input_tokens=1, attempts=2, cost_usd=0
    )
    combined = StageUsage.combine([first, second])
    assert combined == StageUsage(
        input_tokens=5,
        output_tokens=4,
        cache_read_input_tokens=2,
        cache_write_input_tokens=1,
        attempts=3,
        cost_usd=0.25,
    )
    assert StageUsage.combine([first, StageUsage()]).cost_usd is None
    assert StageUsage.combine([]) == StageUsage()


def test_trial_record_enforces_terminal_and_nonterminal_states() -> None:
    key = TrialKey("task-a", 1, "skillfabric")
    attempt = AttemptRecord(
        attempt=1,
        status="completed",
        artifact_paths=("benchflow/attempt-01/result.json",),
        usage=StageUsage(input_tokens=1, output_tokens=1, attempts=1),
    )
    completed = TrialRecord(
        key=key,
        model="gpt-5.4-mini",
        reasoning_effort="medium",
        task_digest="sha256:" + "c" * 64,
        prompt_sha256="sha256:" + "d" * 64,
        graph_build_id="build-a",
        status="completed",
        reward=0.75,
        attempts=(attempt,),
    )

    assert TrialRecord.from_dict(completed.to_dict()) == completed
    awaiting = TrialRecord(
        key=key,
        model=completed.model,
        reasoning_effort=completed.reasoning_effort,
        task_digest=completed.task_digest,
        prompt_sha256=completed.prompt_sha256,
        graph_build_id=completed.graph_build_id,
        status="awaiting_materialization",
    )
    assert not awaiting.is_terminal
    with pytest.raises(ValueError, match="reward"):
        TrialRecord(
            key=key,
            model=completed.model,
            reasoning_effort=completed.reasoning_effort,
            task_digest=completed.task_digest,
            prompt_sha256=completed.prompt_sha256,
            graph_build_id=completed.graph_build_id,
            status="completed",
            reward=None,
        )
    with pytest.raises(ValueError, match="must not have reward"):
        TrialRecord(
            key=key,
            model=completed.model,
            reasoning_effort=completed.reasoning_effort,
            task_digest=completed.task_digest,
            prompt_sha256=completed.prompt_sha256,
            graph_build_id=completed.graph_build_id,
            status="execution_failed",
            reward=0.0,
            error="failed",
        )


def test_completed_trial_requires_metered_native_final_attempt() -> None:
    kwargs = {
        "key": TrialKey("task-a", 1, "skillfabric"),
        "model": "gpt-5.4-mini",
        "reasoning_effort": "medium",
        "task_digest": "sha256:" + "c" * 64,
        "prompt_sha256": "sha256:" + "d" * 64,
        "graph_build_id": "build-a",
        "status": "completed",
        "reward": 0.5,
    }

    with pytest.raises(ValueError, match="completed attempt"):
        TrialRecord(**kwargs)

    with pytest.raises(ValueError, match="final attempt"):
        TrialRecord(
            **kwargs,
            attempts=(
                AttemptRecord(
                    attempt=1,
                    status="failed",
                    artifact_paths=("benchflow/attempt-01/result.json",),
                    usage=StageUsage(input_tokens=1, attempts=1),
                    error="failed",
                ),
            ),
        )

    with pytest.raises(ValueError, match="token telemetry"):
        TrialRecord(
            **kwargs,
            attempts=(
                AttemptRecord(
                    attempt=1,
                    status="completed",
                    artifact_paths=("benchflow/attempt-01/result.json",),
                    usage=StageUsage(input_tokens=1, attempts=0),
                ),
            ),
        )

    with pytest.raises(ValueError, match="native result"):
        TrialRecord(
            **kwargs,
            attempts=(
                AttemptRecord(
                    attempt=1,
                    status="completed",
                    artifact_paths=("benchflow/attempt-01/config.json",),
                    usage=StageUsage(input_tokens=1, attempts=1),
                ),
            ),
        )

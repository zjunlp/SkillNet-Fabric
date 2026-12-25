import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from skillfabric_experiments.agentskillos.report import validate_pairs, verify_route
from skillfabric_experiments.paper import EXPERIMENTS
from skillfabric_experiments.paths import ARTIFACTS_ROOT
from skillfabric_experiments.report import Report, compare
from skillfabric_experiments.skillrouter.artifacts import sanitize_json
from skillfabric_experiments.skillrouter.models import AttemptRecord, BenchmarkTask, MethodMetadata
from skillfabric_experiments.skillrouter.report import verify_attempt
from skillfabric_experiments.skillrouter.skillfabric_prompt import build_skillrouter_prompt_spec
from skillfabric_experiments.skillsbench.experiment import preparation_evidence
from skillfabric_experiments.skillsbench.models import (
    PreparedTrial,
    StageUsage,
    TaskPreparation,
    TrialKey,
)
from skillfabric_experiments.skillsbench.report import ControlSelections, calculate, trial_score


def test_pairwise_direction_is_not_an_independent_game():
    forward = {
        "i": 0,
        "j": 1,
        "task_id": "x",
        "direction": "fwd",
        "raw_preference": "A",
        "winner_idx": 0,
    }
    reverse = dict(forward, direction="rev", raw_preference="B")
    validate_pairs([forward, reverse], ["x"], 2)
    with pytest.raises(ValueError, match="Duplicate"):
        validate_pairs([forward, forward], ["x"], 2)
    with pytest.raises(ValueError, match="Missing"):
        validate_pairs([reverse], ["x"], 2)
    with pytest.raises(ValueError, match="winner"):
        validate_pairs([forward, dict(reverse, winner_idx=1)], ["x"], 2)


def test_missing_reward_is_only_valid_for_failed_trials():
    record = {"reward": None, "score": 0, "status": "execution_failed"}
    assert trial_score(record, Path("result.json")) == 0
    with pytest.raises(ValueError, match="reward"):
        trial_score(dict(record, status="completed"), Path("result.json"))


def test_verification_detects_corruption_without_writes(tmp_path):
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"score": 0.5}))
    with pytest.raises(ValueError, match="computed"):
        Report(tmp_path, tmp_path, verify=True).summary(summary, {"score": 0.6})
    with pytest.raises(ValueError, match="release"):
        Report(tmp_path, tmp_path, publish=True).summary(summary, {"score": 0.6})
    compare({"score": 0.5}, json.loads(summary.read_text()), "summary")


def test_compact_trials_retain_failures_and_enforce_task_selection(tmp_path):
    tasks = tuple(
        SimpleNamespace(task_id=level, difficulty=level) for level in ("easy", "medium", "hard")
    )
    for task in tasks:
        for trial, reward in enumerate([1, 0, None], 1):
            dest = tmp_path / f"trial-{trial:02d}" / task.task_id / "result.json"
            dest.parent.mkdir(parents=True)
            record = {
                "task_id": task.task_id,
                "difficulty": task.difficulty,
                "trial": trial,
                "model": "model",
                "method_id": "skillfabric",
                "selected_canonical_ids": ["s"],
                "status": "completed" if reward is not None else "execution_failed",
                "reward": reward,
                "score": reward or 0,
            }
            dest.write_text(json.dumps(record))
    args = (tmp_path, tasks, "skillfabric", {"model": "model"}, None)
    assert calculate(*args)["tasks"][0]["mean"] == pytest.approx(1 / 3)
    dest.write_text(json.dumps(dict(record, selected_canonical_ids=[])))
    with pytest.raises(ValueError, match="Selection changed"):
        calculate(*args)
    dest.unlink()
    with pytest.raises((FileNotFoundError, ValueError)):
        calculate(*args)


def test_route_evidence_checks_order_and_pool_even_before_execution_failure(tmp_path):
    record = {"selected_skills": ["x", "y"], "status": "failed"}
    verify_route(tmp_path, {"selected_skills": [], "status": "failed"}, set(), 2)
    artifacts = tmp_path / "route_artifacts"
    artifacts.mkdir()
    (artifacts / "validation.json").write_text('{"valid":true,"errors":[]}')
    route = {"selected_skills": [{"skill_id": skill} for skill in ("x", "y")]}
    (tmp_path / "route.json").write_text(json.dumps(route))
    package = artifacts / "skill_package.json"
    package.write_text(json.dumps(route))
    verify_route(tmp_path, record, {"x", "y"}, 2)
    with pytest.raises(ValueError, match="Invalid selection"):
        verify_route(tmp_path, record, {"x"}, 2)
    route["selected_skills"].reverse()
    package.write_text(json.dumps(route))
    with pytest.raises(ValueError, match="skill_package"):
        verify_route(tmp_path, record, {"x", "y"}, 2)


def test_explorer_attempt_checks_prompt_and_backend(tmp_path):
    task = BenchmarkTask("example", "Read /app/input and summarize")
    attempt = AttemptRecord(attempt=1, status="completed", duration_seconds=1)
    result = SimpleNamespace(
        method_metadata=MethodMetadata("skillfabric", "model", "medium"), budget=5
    )
    prompt = build_skillrouter_prompt_spec(
        query=task.instruction_text,
        task_wiki_root="/work/wiki",
        max_selected_skills=5,
        required_selected_skills=5,
    )
    (tmp_path / "attempt.json").write_text(
        json.dumps(
            {
                "attempt": 1,
                "status": "completed",
                "usage": {},
                "validation": {"valid": True, "errors": []},
            }
        )
    )
    backend = {
        "model": "model",
        "reasoning_effort": "medium",
        "prompt_id": prompt["prompt_id"],
        "execution_contract": prompt["execution_contract"],
    }
    (tmp_path / "backend.json").write_text(json.dumps(backend))
    spec = tmp_path / "prompt_spec.json"
    spec.write_text(json.dumps(sanitize_json(prompt)))
    verify_attempt(tmp_path, task, result, attempt)
    with pytest.raises(ValueError, match="prompt_spec"):
        verify_attempt(tmp_path, BenchmarkTask("example", "different"), result, attempt)
    backend["model"] = "other"
    (tmp_path / "backend.json").write_text(json.dumps(backend))
    with pytest.raises(ValueError, match="backend"):
        verify_attempt(tmp_path, task, result, attempt)


def test_trials_bind_prompts_to_task_and_shared_plan(tmp_path, monkeypatch):
    from skillfabric_experiments.skillsbench import report

    monkeypatch.setattr(report, "verify_manifest", lambda *_: (False, None))
    task = SimpleNamespace(task_id="task", difficulty="easy", route_query="Do the task")
    controls = ControlSelections(frozenset(), {}, None, {})
    args = (tmp_path, (task,), "skillfabric", {"model": "model"}, controls)
    for trial in (1, 2, 3):
        slot = tmp_path / f"trial-{trial:02d}" / "task"
        slot.mkdir(parents=True)
        (slot / "result.json").write_text(
            json.dumps(
                {
                    "task_id": "task",
                    "difficulty": "easy",
                    "trial": trial,
                    "method_id": "skillfabric",
                    "model": "model",
                    "selected_canonical_ids": [],
                    "status": "completed",
                    "score": 1,
                    "reward": 1,
                }
            )
        )
        (slot / "reward.txt").write_text("1")
        prompt = slot / "final_prompt.md"
        prompt.write_text(report._render_execution_prompt(task.route_query, "Plan"))
    prompt.write_text(report._render_execution_prompt("Different task", "Plan"))
    with pytest.raises(ValueError, match="differs from task"):
        calculate(*args)
    prompt.write_text(report._render_execution_prompt(task.route_query, "Changed"))
    with pytest.raises(ValueError, match="changed across trials"):
        calculate(*args)


def test_new_trial_binds_exported_plan_to_preparation_and_execution(tmp_path):
    from skillfabric.planner.package import _render_execution_prompt

    task = SimpleNamespace(task_id="example", route_query="Do the task")
    prompt = _render_execution_prompt(task.route_query, "Read the file")
    trial = PreparedTrial.create(
        key=TrialKey(task.task_id, 1, "skillfabric"),
        task_digest="sha256:" + "b" * 64,
        model="model",
        reasoning_effort="medium",
        graph_build_id="build",
        selected_canonical_ids=(),
        method_prompt=prompt,
        route_usage=StageUsage(attempts=1),
        planner_usage=StageUsage(attempts=1),
        artifact_paths=(),
    )
    path = tmp_path / "preparations" / task.task_id
    package = path / "execution_package"
    for directory in (path / "route", package):
        directory.mkdir(parents=True)
        (directory / "route.json").write_text('{"selected_skills":[]}')
    prepared = TaskPreparation.from_prepared_trial(trial)
    (path / "prepared.json").write_text(json.dumps(prepared.to_dict()))
    (package / "planner_request.json").write_text(json.dumps({"task": task.route_query}))
    output = package / "planner_output.json"
    output.write_text('{"execution_prompt":"Read the file"}')
    (package / "execution_prompt.md").write_text(prompt)
    item = {
        "task_id": task.task_id,
        "status": "prepared",
        "method_prompt_sha256": prepared.prompt_sha256,
        "selected_canonical_ids": [],
    }
    (tmp_path / "selection_manifest.json").write_text(json.dumps({"task_preparations": [item]}))
    evidence = preparation_evidence(tmp_path)[task.task_id]
    controls = ControlSelections(frozenset(), {}, None, {})
    record = {
        "status": "completed",
        "selected_canonical_ids": [],
        "method_id": "skillfabric",
        "reward": 0,
    }
    (tmp_path / "reward.txt").write_text("0")
    final = tmp_path / "final_prompt.md"
    final.write_text(prompt)
    result = tmp_path / "result.json"
    assert controls.verify_trial(result, task, {}, record, evidence) == prompt
    final.write_text(_render_execution_prompt(task.route_query, "Edited"))
    with pytest.raises(ValueError, match="Final prompt"):
        controls.verify_trial(result, task, {}, record, evidence)
    output.write_text('{"execution_prompt":"Edited"}')
    with pytest.raises(ValueError, match="Planner evidence"):
        preparation_evidence(tmp_path)


@pytest.mark.skipif(
    not (ARTIFACTS_ROOT / "runs").is_dir(), reason="requires downloaded paper artifacts"
)
def test_all_paper_results_match_release():
    report = Report(ARTIFACTS_ROOT, ARTIFACTS_ROOT / "runs", verify=True)
    results = report.compute(list(EXPERIMENTS))
    assert {name: set(metrics) for name, metrics in results.items()} == {
        "skillrouter": {"table_1"},
        "skillsbench": {"table_2_percent"},
        "agentskillos": {"table_3"},
        "ablation": {"table_4", "figure_3_tokens_per_task"},
        "localization": {"figure_4"},
    }
    assert len(report.checked) == len(set(report.checked))


def test_trial_history_distinguishes_recovery_from_reopening_a_completed_zero(tmp_path):
    from skillfabric_experiments.skillsbench.history import execution_history, verify_history

    identity = {"run_id": "test", "method_id": "skillfabric", "model": "model"}
    manifest = {"identity": dict(identity, trials=[1]), "tasks": [{"task_id": "task"}]}
    slot = "trial-01/task"
    common = dict(identity, stage="execute", event="slot_state", slot=slot, task_id="task", trial=1)
    start = dict(common, timestamp="first", status="executing")
    done = dict(common, timestamp="second", status="completed", reward=0.0, score=0.0, attempts=1)
    restart = dict(identity, stage="execute", event="stage_started", timestamp="third")
    path = tmp_path / slot / "result.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"status": "completed", "reward": 0.0, "attempts": [{}]}))

    def history(*events):
        (tmp_path / "events.jsonl").write_text("\n".join(map(json.dumps, events)))
        return execution_history(tmp_path, manifest)[slot]

    record = dict(done, execution_events=history(start, done))
    verify_history(record, path)
    with pytest.raises(ValueError, match="computed"):
        verify_history(dict(record, score=1), path)
    with pytest.raises(ValueError, match="Reopened"):
        history(start, done, restart, start)
    with pytest.raises(ValueError, match="reopened"):
        verify_history(dict(record, execution_events=record["execution_events"] * 2), path)
    with pytest.raises(ValueError, match="Incomplete"):
        verify_history(dict(record, execution_events=history(start)), path)
    verify_history(dict(record, execution_events=history(start, restart)), path)
    verify_history(dict(record, execution_events=history(start, restart, start, done)), path)
    with pytest.raises(ValueError, match="computed"):
        history(dict(start, method_id="without_skills"))

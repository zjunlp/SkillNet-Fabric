from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from skillfabric_experiments.skillsbench.models import PreparedTrial, StageUsage
from skillfabric_experiments.skillsbench.runner import (
    ResumeMismatchError,
    RunSpec,
    load_run_spec,
    package_check_run,
    prepare_run,
)
from skillfabric_experiments.skillsbench.skillfabric_method import PreparationStageError


def _tasks() -> tuple[SimpleNamespace, ...]:
    return (
        SimpleNamespace(
            task_id="task-a",
            digest="sha256:" + "a" * 64,
            difficulty="easy",
            route_query="Do task A.",
        ),
        SimpleNamespace(
            task_id="task-b",
            digest="sha256:" + "b" * 64,
            difficulty="hard",
            route_query="Do task B.",
        ),
    )


def _spec(tmp_path: Path, **changes: object) -> RunSpec:
    spec = RunSpec(
        run_id="current-run",
        run_root=tmp_path / "run",
        model="gpt-5.4-mini",
        reasoning_effort="medium",
        method_id="without_skills",
        benchmark_roster_sha256="sha256:" + "c" * 64,
        route_parallel=2,
        execute_parallel=2,
    )
    return replace(spec, **changes)


class _Method:
    method_id = "without_skills"

    def __init__(self, calls: list[tuple[str, int]]) -> None:
        self.calls = calls

    def prepare_trial(self, context):
        self.calls.append((context.key.task_id, context.key.trial))
        return PreparedTrial.create(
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
        )


class _FailingMethod:
    method_id = "without_skills"

    def prepare_trial(self, _context):
        raise PreparationStageError(
            "route",
            "routing failed",
            route_usage=StageUsage(input_tokens=3, output_tokens=1, attempts=1),
        )


def test_prepare_publishes_current_manifest_and_resumes_without_duplicate_work(
    tmp_path: Path,
) -> None:
    calls: list[tuple[str, int]] = []
    spec = _spec(
        tmp_path,
        model="local-model",
        reasoning_effort="low",
        trial_slots=(2, 4),
        max_selected_skills=7,
        seed_limit=12,
        expanded_limit=40,
        max_depth=3,
    )

    first = prepare_run(spec, _tasks(), method_factory=lambda: _Method(calls))
    second = prepare_run(spec, _tasks(), method_factory=lambda: _Method(calls))
    manifest = json.loads((spec.run_root / "run_manifest.json").read_text(encoding="utf-8"))

    assert first["slots"] == second["slots"] == {"prepared": 4}
    assert sorted(calls) == [
        ("task-a", 2),
        ("task-a", 4),
        ("task-b", 2),
        ("task-b", 4),
    ]
    assert load_run_spec(spec.run_root) == spec
    assert manifest["identity"]["model"] == "local-model"
    assert manifest["identity"]["trials"] == [2, 4]
    assert manifest["identity"]["routing"] == {
        "seed_limit": 12,
        "expanded_limit": 40,
        "max_depth": 3,
    }


def test_prepare_records_known_stage_failures_as_terminal_results(tmp_path: Path) -> None:
    spec = _spec(tmp_path)

    report = prepare_run(spec, _tasks(), method_factory=_FailingMethod)

    assert report["slots"] == {"route_failed": 6}
    result = json.loads(
        (spec.run_root / "trial-01" / "task-a" / "result.json").read_text(encoding="utf-8")
    )
    assert result["status"] == "route_failed"
    assert result["error"].endswith("routing failed")


def test_freeze_missing_counts_every_affected_slot_and_resumes(tmp_path):
    from skillfabric_experiments.batch import Batch
    from skillfabric_experiments.paper import PROFILES
    from skillfabric_experiments.skillsbench.experiment import export
    from skillfabric_experiments.skillsbench.report import ControlSelections, calculate

    missing = "skill:unavailable-1111111111111111"

    class Missing(_Method):
        method_id = "golden_skills"

        def prepare_trial(self, context):
            return replace(super().prepare_trial(context), selected_canonical_ids=(missing,))

    profile = PROFILES.load("skillsbench/base", "skillsbench/golden_skills")
    spec = _spec(
        tmp_path,
        method_id="golden_skills",
        route_parallel=profile["run"]["route_parallel"],
        execute_parallel=profile["run"]["execute_parallel"],
        seed_limit=profile["routing"]["seed_limit"],
        expanded_limit=profile["routing"]["expanded_limit"],
    )
    tasks = (
        *_tasks(),
        SimpleNamespace(
            task_id="task-c",
            digest="sha256:" + "f" * 64,
            difficulty="medium",
            route_query="Do task C.",
        ),
    )
    prepare_run(spec, tasks, method_factory=lambda: Missing([]))

    def check():
        return package_check_run(
            spec,
            tasks,
            package_store=tmp_path / "empty",
            graph_skill_digests={},
            freeze_missing=True,
        )

    assert check()["status"] == "partial"
    assert check() == check()
    target = tmp_path / "public"
    export(
        Batch(tmp_path / "release", tmp_path / "batch", tmp_path / ".env"), spec.run_root, target
    )
    fixed = {spec.method_id: {task.task_id: (missing,) for task in tasks}}
    controls = ControlSelections(frozenset({missing}), fixed, None, {})
    executor = {"model": spec.model, "reasoning_effort": spec.reasoning_effort}
    result = calculate(target, tasks, spec.method_id, executor, controls)
    assert result["status_counts"] == {"package_resolution_failed": 9}
    assert result["aggregates"]["Overall"]["mean"] == 0

    path = target / "trial-01/task-a/result.json"
    record = json.loads(path.read_text())
    del record["execution_events"]
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Invalid execution history"):
        calculate(target, tasks, spec.method_id, executor, controls)


def test_graph_manifest_path_is_relative_to_the_experiment_root(tmp_path: Path) -> None:
    experiment_root = Path(__file__).resolve().parents[2]
    spec = RunSpec(
        run_id="current-run",
        run_root=tmp_path / "run",
        model="gpt-5.4-mini",
        reasoning_effort="medium",
        method_id="skillfabric",
        benchmark_roster_sha256="sha256:" + "c" * 64,
        candidate_corpus_sha256="sha256:" + "d" * 64,
        graph_build_id="graph-build",
        graph_workspace=experiment_root / "GraphBuild" / "graphs" / "G_SB",
        embedding_model_id="openai/bge-m3",
        embedding_dimension=1024,
    )

    assert spec.identity()["graph_workspace"] == "GraphBuild/graphs/G_SB"


def test_package_check_is_a_noop_for_without_skills(tmp_path: Path) -> None:
    spec = _spec(tmp_path)
    prepare_run(spec, _tasks(), method_factory=lambda: _Method([]))

    report = package_check_run(
        spec,
        _tasks(),
        package_store=tmp_path / "unused-packages",
        graph_skill_digests={},
    )

    assert report["status"] == "resolved"
    assert report["canonical_ids"] == []
    assert report["resolved"] == []
    assert report["unresolved_canonical_ids"] == []


@pytest.mark.parametrize(
    "changes",
    (
        {"trial_slots": ()},
        {"trial_slots": (1, 1)},
        {"seed_limit": 10, "expanded_limit": 9},
        {"model": ""},
    ),
)
def test_run_spec_rejects_invalid_general_configuration(
    tmp_path: Path,
    changes: dict[str, object],
) -> None:
    with pytest.raises(ValueError):
        _spec(tmp_path, **changes)


def test_load_run_spec_rejects_manifest_shape_drift(tmp_path: Path) -> None:
    spec = _spec(tmp_path)
    prepare_run(spec, _tasks(), method_factory=lambda: _Method([]))
    path = spec.run_root / "run_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["identity"]["unexpected"] = True
    path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ResumeMismatchError, match="run manifest"):
        load_run_spec(spec.run_root)

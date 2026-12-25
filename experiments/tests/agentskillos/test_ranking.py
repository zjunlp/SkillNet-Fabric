from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from skillfabric_experiments.agentskillos.evaluation.agentskillos_official.compare import (
    build_compare_prompt,
)
from skillfabric_experiments.agentskillos.ranking import (
    _automatic_ranking_result,
    _build_forced_ranking_checkpoints,
    _preflight_ranking_runs,
    _publishable_ranking_result,
    _query_with_model,
    _ranking_status_comparison,
    _RankingStatusCheckpointStore,
    summarize_pool_rankings,
)
from skillfabric_experiments.core.runs import create_run_manifest

LABELS = ("Baseline", "Full Pool", "SkillFabric")
EXECUTOR = {"model": "model-a", "reasoning_effort": "high"}


def _tasks(tmp_path: Path, count: int = 3) -> Path:
    root = tmp_path / "tasks"
    root.mkdir()
    for index in range(count):
        (root / f"task-{index}.json").write_text(
            json.dumps(
                {
                    "evaluators": [
                        {
                            "op_func": "file_exists",
                            "op_args": {"path": "output.txt"},
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
    return root


def _run(
    root: Path,
    task_ids: list[str],
    *,
    fabric: bool = False,
    failed: set[str] | None = None,
    native_statuses: dict[str, str] | None = None,
) -> Path:
    root.mkdir()
    for task_id in task_ids:
        task_root = root / task_id
        workspace = task_root / "workspace"
        workspace.mkdir(parents=True)
        if failed and task_id in failed:
            (task_root / "result.json").write_text(
                json.dumps({"task_id": task_id, "status": "failed"}),
                encoding="utf-8",
            )
        else:
            (workspace / "output.txt").write_text("artifact\n", encoding="utf-8")
            if native_statuses and task_id in native_statuses:
                (task_root / "result.json").write_text(
                    json.dumps({"task_id": task_id, "status": native_statuses[task_id]}),
                    encoding="utf-8",
                )
    if fabric:
        create_run_manifest(
            root,
            run_id="test",
            benchmark="AgentSkillOS",
            method="skillfabric",
            condition="custom-tier",
            config={"execution": EXECUTOR},
            dataset={"name": "AgentSkillOS", "task_ids": task_ids},
            graph={"build_id": "graph-a", "skill_count": 10},
            expected_tasks=len(task_ids),
        )
    return root


def _runs(tmp_path: Path) -> tuple[Path, list[Path], list[str]]:
    tasks_dir = _tasks(tmp_path)
    task_ids = sorted(path.stem for path in tasks_dir.glob("*.json"))
    runs = [
        _run(tmp_path / "baseline", task_ids),
        _run(tmp_path / "full", task_ids),
        _run(tmp_path / "fabric", task_ids, fabric=True),
    ]
    return tasks_dir, runs, task_ids


def test_judge_can_read_both_sides_without_method_directories(tmp_path: Path) -> None:
    left = tmp_path / "SkillFabric"
    right = tmp_path / "Full Pool"
    for label, side in (("A", left), ("B", right)):
        side.mkdir()
        (side / "output.txt").write_text(f"sample text {label}")
        (side / "screenshot.png").write_bytes(label.encode())
    judge_dir = tmp_path / "judge"
    prompt = build_compare_prompt(
        "Create the requested artifact.",
        artifacts_a=[left / "output.txt"],
        artifacts_b=[right / "output.txt"],
        images_a=[left / "screenshot.png"],
        images_b=[right / "screenshot.png"],
        judge_dir=judge_dir,
    )
    for side, source in (("A", left), ("B", right)):
        assert f"sample text {side}" in prompt
        for path in (f"{side}/0/screenshot.png", f"{side}/1/output.txt"):
            assert path in prompt
            assert (judge_dir / path).read_bytes() == (source / Path(path).name).read_bytes()
    for name in ("SkillFabric", "Full Pool", str(tmp_path)):
        assert name not in prompt


def test_custom_judge_preserves_official_bidirectional_ranking_protocol(tmp_path, monkeypatch):
    from skillfabric_experiments.agentskillos import ranking

    tasks_dir, runs, ids = _runs(tmp_path)
    for task_id in ids:
        path = tasks_dir / f"{task_id}.json"
        data = json.loads(path.read_text())
        data.update(task_id=task_id, prompt="Compare the fixture artifacts.")
        path.write_text(json.dumps(data))
    environment_calls = []

    def build_environment(*_args, **kwargs):
        environment_calls.append(kwargs)
        return {}

    monkeypatch.setattr(ranking, "build_claude_code_sdk_env", build_environment)
    calls = []

    async def judge(**kwargs):
        calls.append(kwargs)
        return '{"preference": "A", "reason": "fixture A satisfies the task"}'

    options = {
        "run_specs": [f"{path}:{label}" for path, label in zip(runs, LABELS, strict=True)],
        "env_file": tmp_path / "unused",
        "tier": "custom-tier",
        "tasks_dir": tasks_dir,
        "judge_model": "fixed-judge",
        "reasoning_effort": "medium",
        "judge_query": judge,
        "runtime_env": tmp_path / "isolated-runtime",
        "output_path": tmp_path / "ranking.json",
        "checkpoint_dir": tmp_path / "checkpoints",
    }
    payload = ranking.run_bradley_terry(**options)
    assert payload["artifact_path_policy"] == "isolated-ab-v1"
    assert all("A/0/output.txt" in c["prompt"] and "B/0/output.txt" in c["prompt"] for c in calls)
    assert all(str(tmp_path) not in c["prompt"] and not Path(c["cwd"]).exists() for c in calls)
    assert len(calls) == 18
    assert all(call["model"] == "fixed-judge" for call in calls)
    assert all(call["system"] and call["max_turns"] == 150 for call in calls)
    assert len(payload["pairwise_details"]) == 18
    assert {row["direction"] for row in payload["pairwise_details"]} == {"fwd", "rev"}
    assert all(row["raw_preference"] == "A" for row in payload["pairwise_details"])
    assert environment_calls == [
        {
            "model": "fixed-judge",
            "reasoning_effort": "medium",
            "runtime_env_path": tmp_path / "isolated-runtime",
        }
    ]

    ranking.run_bradley_terry(**options)
    assert len(calls) == 18
    with pytest.raises(ValueError, match="checkpoint configuration"):
        ranking.run_bradley_terry(**{**options, "judge_model": "different"})
    (runs[0] / ids[0] / "workspace" / "output.txt").write_text("different output")
    with pytest.raises(ValueError, match="checkpoint configuration"):
        ranking.run_bradley_terry(**options)
    (options["checkpoint_dir"] / "checkpoint_manifest.json").unlink()
    with pytest.raises(ValueError, match="without a checkpoint manifest"):
        ranking.run_bradley_terry(**options)


def test_preflight_accepts_configurable_labels_and_current_manifest(tmp_path: Path) -> None:
    tasks_dir, runs, task_ids = _runs(tmp_path)

    report = _preflight_ranking_runs(
        runs,
        LABELS,
        tasks_dir,
        expected_tier="custom-tier",
        expected_executor=EXECUTOR,
    )

    assert report.task_ids == tuple(task_ids)
    assert report.experiment == {
        "tier": "custom-tier",
        "executor": EXECUTOR,
        "graph": {"build_id": "graph-a", "skill_count": 10},
    }
    assert report.task_coverage["expected_task_count"] == 3


def test_preflight_exposes_only_current_experiment_metadata(tmp_path: Path) -> None:
    tasks_dir = _tasks(tmp_path)
    task_ids = sorted(path.stem for path in tasks_dir.glob("*.json"))
    runs = [
        _run(tmp_path / "baseline", task_ids),
        _run(tmp_path / "full", task_ids),
        _run(tmp_path / "fabric", task_ids, fabric=True),
    ]

    report = _preflight_ranking_runs(runs, LABELS, tasks_dir)

    assert "source" not in report.experiment


def test_preflight_rejects_duplicate_labels(tmp_path: Path) -> None:
    tasks_dir, runs, _task_ids = _runs(tmp_path)

    with pytest.raises(ValueError, match="unique"):
        _preflight_ranking_runs(runs, ("same", "same", "fabric"), tasks_dir)


def test_preflight_rejects_missing_or_duplicate_task_outcomes(tmp_path: Path) -> None:
    tasks_dir, runs, task_ids = _runs(tmp_path)
    missing = runs[0] / task_ids[0]
    displaced = missing.rename(runs[0] / "not-a-task")
    with pytest.raises(ValueError, match="missing task"):
        _preflight_ranking_runs(runs, LABELS, tasks_dir)

    displaced.rename(missing)
    duplicate = runs[0] / f"copy-{task_ids[0]}"
    (duplicate / "workspace").mkdir(parents=True)
    with pytest.raises(ValueError, match="duplicate task"):
        _preflight_ranking_runs(runs, LABELS, tasks_dir)


def test_preflight_reports_workspaces_without_evaluable_artifacts(tmp_path: Path) -> None:
    tasks_dir = _tasks(tmp_path)
    task_ids = sorted(path.stem for path in tasks_dir.glob("*.json"))
    failed = {task_ids[0], task_ids[-1]}
    runs = [
        _run(tmp_path / "baseline", task_ids, failed={task_ids[0]}),
        _run(tmp_path / "full", task_ids),
        _run(tmp_path / "fabric", task_ids, fabric=True, failed=failed),
    ]

    report = _preflight_ranking_runs(runs, LABELS, tasks_dir)

    assert report.task_coverage["methods"]["Baseline"]["failed_tasks"] == [task_ids[0]]
    assert report.task_coverage["methods"]["SkillFabric"]["failed_tasks"] == sorted(failed)


def test_partial_native_status_with_artifacts_remains_evaluable(tmp_path: Path) -> None:
    tasks_dir = _tasks(tmp_path)
    task_ids = sorted(path.stem for path in tasks_dir.glob("*.json"))
    partial_task = task_ids[0]
    runs = [
        _run(tmp_path / "baseline", task_ids, native_statuses={partial_task: "partial"}),
        _run(tmp_path / "full", task_ids),
        _run(tmp_path / "fabric", task_ids, fabric=True),
    ]

    report = _preflight_ranking_runs(runs, LABELS, tasks_dir)
    baseline = report.task_coverage["methods"]["Baseline"]

    assert baseline["evaluable"] == len(task_ids)
    assert baseline["failed"] == 0
    assert baseline["native_execution_statuses"][partial_task] == "partial"
    assert report.records["Baseline"][partial_task].ranking_status == "evaluable"


def test_native_failure_with_artifacts_is_still_ranked_by_artifact_quality(tmp_path: Path) -> None:
    tasks_dir = _tasks(tmp_path)
    task_ids = sorted(path.stem for path in tasks_dir.glob("*.json"))
    native_failed_task = task_ids[0]
    runs = [
        _run(
            tmp_path / "baseline",
            task_ids,
            native_statuses={native_failed_task: "failed"},
        ),
        _run(tmp_path / "full", task_ids),
        _run(tmp_path / "fabric", task_ids, fabric=True),
    ]

    report = _preflight_ranking_runs(runs, LABELS, tasks_dir)
    record = report.records["Baseline"][native_failed_task]

    assert record.native_execution_status == "failed"
    assert record.ranking_status == "evaluable"
    assert native_failed_task not in report.task_coverage["methods"]["Baseline"]["failed_tasks"]


def test_partial_native_status_without_artifacts_has_failed_ranking_status(tmp_path: Path) -> None:
    tasks_dir = _tasks(tmp_path)
    task_ids = sorted(path.stem for path in tasks_dir.glob("*.json"))
    partial_task = task_ids[0]
    baseline = _run(tmp_path / "baseline", task_ids)
    (baseline / partial_task / "workspace" / "output.txt").unlink()
    (baseline / partial_task / "result.json").write_text(
        json.dumps({"task_id": partial_task, "status": "partial"}),
        encoding="utf-8",
    )
    runs = [
        baseline,
        _run(tmp_path / "full", task_ids),
        _run(tmp_path / "fabric", task_ids, fabric=True),
    ]

    report = _preflight_ranking_runs(runs, LABELS, tasks_dir)
    record = report.records["Baseline"][partial_task]

    assert record.native_execution_status == "partial"
    assert record.ranking_status == "failed"
    assert partial_task in report.task_coverage["methods"]["Baseline"]["failed_tasks"]


def test_omitted_empty_workspace_has_failed_ranking_status(tmp_path: Path) -> None:
    tasks_dir = _tasks(tmp_path)
    task_ids = sorted(path.stem for path in tasks_dir.glob("*.json"))
    failed_task = task_ids[0]
    baseline = _run(tmp_path / "baseline", task_ids)
    workspace = baseline / failed_task / "workspace"
    (workspace / "output.txt").unlink()
    workspace.rmdir()
    runs = [
        baseline,
        _run(tmp_path / "full", task_ids),
        _run(tmp_path / "fabric", task_ids, fabric=True),
    ]

    report = _preflight_ranking_runs(runs, LABELS, tasks_dir)
    record = report.records["Baseline"][failed_task]

    assert record.native_execution_status == "unrecorded"
    assert record.ranking_status == "failed"
    assert failed_task in report.task_coverage["methods"]["Baseline"]["failed_tasks"]


def test_missing_native_status_with_artifacts_remains_evaluable(tmp_path: Path) -> None:
    tasks_dir, runs, task_ids = _runs(tmp_path)

    report = _preflight_ranking_runs(runs, LABELS, tasks_dir)
    record = report.records["Baseline"][task_ids[0]]

    assert record.native_execution_status == "unrecorded"
    assert record.ranking_status == "evaluable"


def test_preflight_rejects_non_string_native_status(tmp_path: Path) -> None:
    tasks_dir, runs, task_ids = _runs(tmp_path)
    (runs[0] / task_ids[0] / "result.json").write_text(
        json.dumps({"task_id": task_ids[0], "status": {"unexpected": True}}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="unsupported native execution status"):
        _preflight_ranking_runs(runs, LABELS, tasks_dir)


@pytest.mark.parametrize(
    ("status_a", "status_b", "preference"),
    [
        ("failed", "evaluable", "B"),
        ("evaluable", "failed", "A"),
        ("failed", "failed", "tie"),
    ],
)
def test_non_evaluable_workspaces_are_ranked_without_a_judge(
    status_a: str,
    status_b: str,
    preference: str,
) -> None:
    assert _automatic_ranking_result(status_a, status_b)["preference"] == preference


def test_evaluable_pair_delegates_to_official_comparison(tmp_path: Path) -> None:
    workspace_a = tmp_path / "a"
    workspace_b = tmp_path / "b"
    calls = []

    async def compare(*args):
        calls.append(args)
        return {"preference": "A"}

    result = asyncio.run(
        _ranking_status_comparison(
            compare,
            {workspace_a.resolve(): "evaluable", workspace_b.resolve(): "evaluable"},
            "task",
            "prompt",
            workspace_a,
            workspace_b,
            set(),
        )
    )

    assert result == {"preference": "A"}
    assert len(calls) == 1


def test_ranking_status_checkpoint_overrides_cached_judgment(tmp_path: Path) -> None:
    tasks_dir = _tasks(tmp_path, count=1)
    task_ids = ["task-0"]
    runs = [
        _run(tmp_path / "baseline", task_ids, failed={"task-0"}),
        _run(tmp_path / "full", task_ids),
        _run(tmp_path / "fabric", task_ids, fabric=True),
    ]
    preflight = _preflight_ranking_runs(runs, LABELS, tasks_dir)

    class Checkpoint:
        @staticmethod
        def make_rank_key(label_i, label_j, task_id, direction):
            return f"{label_i}|{label_j}|{task_id}|{direction}"

    forced = _build_forced_ranking_checkpoints(preflight, Checkpoint)
    key = "Baseline|Full Pool|task-0|fwd"
    base = SimpleNamespace(
        load=lambda _key: {"result_detail": {"raw_preference": "A"}},
        save=lambda _key, _data: None,
    )
    store = _RankingStatusCheckpointStore(base, forced)

    assert store.load(key)["result_detail"]["raw_preference"] == "B"


def test_query_adapter_always_uses_configured_model() -> None:
    captured = {}

    async def query(*_args, **kwargs):
        captured.update(kwargs)
        return "ok"

    assert asyncio.run(_query_with_model(query, "judge-x", model="old")) == "ok"
    assert captured["model"] == "judge-x"


def _pool_payload(
    tier: str,
    task_ids: list[str],
    values: tuple[float, ...],
    *,
    labels: tuple[str, ...] = LABELS,
) -> dict:
    return {
        "methods": [{"label": label} for label in labels],
        "judge": {"model": "judge-x", "reasoning_effort": "medium"},
        "bt_params": {"alpha": 0.2},
        "task_coverage": {
            "expected_task_count": len(task_ids),
            "task_ids": task_ids,
            "methods": {
                label: {
                    "evaluable": len(task_ids),
                    "failed": 0,
                    "failed_tasks": [],
                    "native_execution_statuses": dict.fromkeys(task_ids, "completed"),
                }
                for label in labels
            },
        },
        "experiment": {
            "tier": tier,
            "executor": dict(EXECUTOR),
        },
        "per_task_bt": {
            "overall_scores": dict(zip(labels, values, strict=True)),
            "per_task_scores": {
                task_id: dict(zip(labels, values, strict=True)) for task_id in task_ids
            },
        },
    }


def test_pool_summary_supports_configurable_tiers_labels_and_protocol(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task_ids = ["task-0", "task-1"]
    task_root = tmp_path / "tasks"
    task_root.mkdir()
    for task_id in task_ids:
        (task_root / f"{task_id}.json").write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(
        "skillfabric_experiments.agentskillos.ranking.DATA_ROOT",
        tmp_path,
    )
    (tmp_path / "bench").mkdir()
    task_root.rename(tmp_path / "bench" / "tasks")

    result = summarize_pool_rankings(
        {
            "small": _pool_payload("small", task_ids, (10.0, 20.0, 30.0)),
            "large": _pool_payload("large", task_ids, (30.0, 40.0, 50.0)),
        },
        bootstrap_resamples=100,
        bootstrap_seed=7,
        confidence_level=0.95,
    )

    assert result["methods"] == [
        {"method": "Baseline", "overall": 20.0, "small": 10.0, "large": 30.0},
        {"method": "Full Pool", "overall": 30.0, "small": 20.0, "large": 40.0},
        {"method": "SkillFabric", "overall": 40.0, "small": 30.0, "large": 50.0},
    ]
    assert result["protocol"]["judge"]["model"] == "judge-x"
    assert result["protocol"]["bt_alpha"] == 0.2
    assert "source" not in result["protocol"]
    assert "task_set_sha256" not in result["protocol"]
    assert "skill_pools" not in result["protocol"]
    assert result["uncertainty"] == {
        "confidence_level": 0.95,
        "resamples": 100,
        "seed": 7,
        "unit": "task",
        "pools": {
            "small": {
                "method": "SkillFabric",
                "score": 30.0,
                "ci95": [30.0, 30.0],
                "comparator": "Full Pool",
                "difference": 10.0,
                "difference_ci95": [10.0, 10.0],
            },
            "large": {
                "method": "SkillFabric",
                "score": 50.0,
                "ci95": [50.0, 50.0],
                "comparator": "Full Pool",
                "difference": 10.0,
                "difference_ci95": [10.0, 10.0],
            },
        },
    }


def test_pool_summary_omits_executor_runtime_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task_ids = ["task-0"]
    (tmp_path / "bench" / "tasks").mkdir(parents=True)
    (tmp_path / "bench" / "tasks" / "task-0.json").write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr("skillfabric_experiments.agentskillos.ranking.DATA_ROOT", tmp_path)
    payload = _pool_payload("small", task_ids, (10.0, 20.0, 30.0))
    payload["experiment"]["executor"]["sdk_version"] = "runtime-placeholder"

    result = summarize_pool_rankings({"small": payload})

    assert result["protocol"]["executor"] == EXECUTOR


def test_pool_summary_rejects_cross_pool_configuration_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task_ids = ["task-0"]
    (tmp_path / "bench" / "tasks").mkdir(parents=True)
    (tmp_path / "bench" / "tasks" / "task-0.json").write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr("skillfabric_experiments.agentskillos.ranking.DATA_ROOT", tmp_path)
    rankings = {
        "small": _pool_payload("small", task_ids, (10.0, 20.0, 30.0)),
        "large": _pool_payload("large", task_ids, (30.0, 40.0, 50.0)),
    }

    changed = copy.deepcopy(rankings)
    changed["large"]["judge"]["model"] = "other"
    with pytest.raises(ValueError, match="judge"):
        summarize_pool_rankings(changed)

    changed = copy.deepcopy(rankings)
    changed["large"]["experiment"]["executor"]["model"] = "other"
    with pytest.raises(ValueError, match="executor"):
        summarize_pool_rankings(changed)


def test_pool_summary_rejects_duplicate_failed_task_ids(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task_ids = ["task-0", "task-1"]
    (tmp_path / "bench" / "tasks").mkdir(parents=True)
    for task_id in task_ids:
        (tmp_path / "bench" / "tasks" / f"{task_id}.json").write_text(
            "{}\n",
            encoding="utf-8",
        )
    monkeypatch.setattr("skillfabric_experiments.agentskillos.ranking.DATA_ROOT", tmp_path)
    payload = _pool_payload("small", task_ids, (10.0, 20.0, 30.0))
    coverage = payload["task_coverage"]["methods"]["Baseline"]
    coverage.update(evaluable=0, failed=2, failed_tasks=["task-0", "task-0"])

    with pytest.raises(ValueError, match="invalid 30-task coverage"):
        summarize_pool_rankings({"small": payload})


def test_publishable_result_removes_local_paths() -> None:
    result = _publishable_ranking_result(
        {
            "methods": [{"label": "A", "path": "/private/a"}],
            "ranking": [{"label": "A", "path": "/private/a", "score": 1.0}],
        },
        judge_model="judge-x",
        reasoning_effort="high",
    )

    assert result["methods"] == [{"label": "A"}]
    assert result["ranking"] == [{"label": "A", "score": 1.0}]
    assert result["judge"] == {"model": "judge-x", "reasoning_effort": "high"}

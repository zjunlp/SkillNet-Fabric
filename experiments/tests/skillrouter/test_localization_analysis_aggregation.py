from __future__ import annotations

from pathlib import Path

from skillfabric_experiments.core.artifacts import atomic_write_json, atomic_write_jsonl
from skillfabric_experiments.core.runs import create_run_manifest
from skillfabric_experiments.skillrouter.localization_analysis.aggregation import (
    AnalysisRunScores,
    AnalysisTaskScore,
    build_analysis_report,
    load_analysis_score_run,
    validate_analysis_runs,
)

_MODEL = "current-model"
_CONDITION = "K00010"
_TASKS = ("task-a", "task-b")


def _create_scored_run(tmp_path: Path) -> Path:
    run_root = tmp_path / _MODEL / "skillfabric" / "B10" / _CONDITION / "run-01"
    create_run_manifest(
        run_root,
        run_id="run-01",
        benchmark="SkillRouter",
        method="skillfabric",
        condition=_CONDITION,
        config={
            "budget": 10,
            "repetition": 1,
            "model": _MODEL,
            "reasoning_effort": "medium",
            "routing": {
                "seed_limit": 10,
                "expanded_limit": 10,
                "max_depth": 2,
            },
        },
        dataset={"task_ids": list(_TASKS)},
        graph={"build_id": "graph-current"},
        expected_tasks=2,
    )
    metrics = (
        {
            "schema_version": 1,
            "task_id": "task-a",
            "group": "single",
            "status": "completed_nonempty",
            "budget": 10,
            "prediction_ids": ["pool/a"],
            "selected_count": 1,
            "recall": 1.0,
            "full_coverage": 1.0,
        },
        {
            "schema_version": 1,
            "task_id": "task-b",
            "group": "multi",
            "status": "completed_nonempty",
            "budget": 10,
            "prediction_ids": ["pool/b"],
            "selected_count": 1,
            "recall": 0.5,
            "full_coverage": 0.0,
        },
    )
    diagnostics = tuple(
        {
            "schema_version": 1,
            "task_id": row["task_id"],
            "status": row["status"],
            "selected_count": row["selected_count"],
            "latency_seconds": 0.5,
            "cost": 0.25,
            "failure_type": None,
            "usage": {"total_tokens": 10},
        }
        for row in metrics
    )
    atomic_write_jsonl(run_root / "per_task_metrics.jsonl", metrics)
    atomic_write_jsonl(run_root / "diagnostics.jsonl", diagnostics)
    atomic_write_json(
        run_root / "summary.json",
        {
            "schema_version": 1,
            "method": "skillfabric",
            "budget": 10,
            "repetition": 1,
            "status_counts": {
                "completed_nonempty": 2,
                "completed_empty": 0,
                "route_failed": 0,
            },
            "groups": {
                "all": {
                    "count": 2,
                    "recall_mean": 0.75,
                    "full_coverage_mean": 0.5,
                    "avg_selected": 1.0,
                }
            },
            "diagnostics": {
                "cost_usd": {"available_tasks": 2, "total": 0.5},
            },
        },
    )
    return run_root


def test_loader_reads_current_manifest_and_score_artifacts(tmp_path: Path) -> None:
    run = load_analysis_score_run(
        _create_scored_run(tmp_path),
        model=_MODEL,
        condition=_CONDITION,
        repetition=1,
        task_ids=_TASKS,
        graph_build_id="graph-current",
    )

    assert [row.recall for row in run.task_scores] == [1.0, 0.5]
    assert run.cost_total_usd == 0.5
    assert run.run_identity == {
        "run_id": "run-01",
        "model": _MODEL,
        "condition": _CONDITION,
        "repetition": 1,
        "graph_build_id": "graph-current",
    }
    validate_analysis_runs((run,))


def test_report_exposes_localization_routing_and_efficiency_insights() -> None:
    run = AnalysisRunScores(
        model=_MODEL,
        condition=_CONDITION,
        repetition=1,
        task_scores=(
            AnalysisTaskScore(
                task_id="task-a",
                status="completed_nonempty",
                recall=1.0,
                full_coverage=1.0,
                selected_count=1,
                usage={"total_tokens": 10},
                latency_seconds=0.5,
            ),
            AnalysisTaskScore(
                task_id="task-b",
                status="completed_nonempty",
                recall=0.5,
                full_coverage=0.0,
                selected_count=1,
                usage={"total_tokens": 20},
                latency_seconds=0.7,
            ),
        ),
        cost_available_tasks=0,
        cost_total_usd=None,
        run_identity={
            "run_id": "run-01",
            "graph_build_id": "graph-current",
        },
    )

    report = build_analysis_report(
        task_ids=_TASKS,
        gold_by_task={
            "task-a": frozenset({"pool/a"}),
            "task-b": frozenset({"pool/b", "pool/c"}),
        },
        candidate_sources_by_condition={
            _CONDITION: {
                "task-a": frozenset({"pool/a"}),
                "task-b": frozenset({"pool/b"}),
            }
        },
        runs=(run,),
        models=(_MODEL,),
        conditions=(_CONDITION,),
        candidate_counts={_CONDITION: 10},
        repetitions=(1,),
        protocol_id="test-analysis",
        selection_budget=10,
        bootstrap_samples=100,
        bootstrap_seed=7,
    )

    assert set(report["panels"]) == {"localization", "routing", "efficiency"}
    assert report["panels"]["localization"][0]["candidate_gold_recall"]["mean"] == 0.75
    assert report["panels"]["routing"][0]["final_full_coverage_at_budget"]["mean"] == 0.5
    assert report["run_ids"][_MODEL][_CONDITION] == ["run-01"]

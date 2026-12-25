from __future__ import annotations

import json
from pathlib import Path

import pytest

from skillfabric_experiments.core.artifacts import atomic_write_json
from skillfabric_experiments.core.runs import create_run_manifest, update_run_status
from skillfabric_experiments.skillrouter.aggregation import aggregate_runs


def _write_run(
    budget_root: Path,
    repetition: int,
    *,
    recall: float,
    coverage: float,
    selected: float,
    run_id: str | None = None,
) -> None:
    resolved_run_id = run_id or f"run-{repetition:02d}"
    run_root = budget_root / resolved_run_id
    create_run_manifest(
        run_root,
        run_id=resolved_run_id,
        benchmark="SkillRouter",
        method="skillfabric",
        condition="B5",
        config={"budget": 5, "repetition": repetition},
        dataset={"task_ids": ["task-a", "task-b"]},
        graph={"build_id": "current-graph"},
        expected_tasks=2,
    )
    group = {
        "count": 2,
        "recall_mean": recall,
        "full_coverage_mean": coverage,
        "avg_selected": selected,
    }
    atomic_write_json(
        run_root / "summary.json",
        {
            "schema_version": 1,
            "method": "skillfabric",
            "budget": 5,
            "repetition": repetition,
            "status_counts": {
                "completed_nonempty": 2,
                "completed_empty": 0,
                "route_failed": 0,
            },
            "groups": {"all": group, "single": group, "multi": group},
            "diagnostics": {"failures": {"count": 0}},
        },
    )
    update_run_status(run_root, state="complete", completed_tasks=2)


def test_aggregate_accepts_the_single_formal_run_used_by_the_paper(tmp_path: Path) -> None:
    budget_root = tmp_path / "B5"
    _write_run(budget_root, 1, recall=0.7, coverage=0.5, selected=4.0)

    report = aggregate_runs(budget_root)

    assert report["repetitions"] == [1]
    assert report["main_table"] == {
        "method": "skillfabric",
        "budget": 5,
        "units": {
            "recall_at_b": "percent",
            "full_coverage_at_b": "percent",
            "avg_selected": "skills",
        },
        "recall_at_b_mean": 70.0,
        "recall_at_b_std": 0.0,
        "full_coverage_at_b_mean": 50.0,
        "full_coverage_at_b_std": 0.0,
        "avg_selected_mean": 4.0,
        "avg_selected_std": 0.0,
    }
    assert (budget_root / "aggregate.json").is_file()


def test_aggregate_computes_sample_variation_when_repeats_exist(tmp_path: Path) -> None:
    budget_root = tmp_path / "B5"
    _write_run(budget_root, 1, recall=0.6, coverage=0.4, selected=3.0)
    _write_run(budget_root, 2, recall=0.8, coverage=0.6, selected=5.0)

    report = aggregate_runs(budget_root)

    assert report["repetitions"] == [1, 2]
    assert report["main_table"]["recall_at_b_mean"] == pytest.approx(70.0)
    assert report["main_table"]["recall_at_b_std"] == pytest.approx(14.1421356237)
    assert report["main_table"]["avg_selected_mean"] == 4.0


def test_aggregate_accepts_an_explicit_custom_run_id(tmp_path: Path) -> None:
    budget_root = tmp_path / "B5"
    _write_run(
        budget_root,
        1,
        recall=0.7,
        coverage=0.5,
        selected=4.0,
        run_id="paper-rerun",
    )

    report = aggregate_runs(
        budget_root,
        run_roots=(budget_root / "paper-rerun",),
    )

    assert report["repetitions"] == [1]
    assert report["status_counts_by_run"] == {
        "paper-rerun": {
            "completed_nonempty": 2,
            "completed_empty": 0,
            "route_failed": 0,
        }
    }


def test_aggregate_rejects_a_symlinked_explicit_run_root(tmp_path: Path) -> None:
    budget_root = tmp_path / "B5"
    _write_run(budget_root, 1, recall=0.7, coverage=0.5, selected=4.0)
    alias = budget_root / "alias"
    alias.symlink_to(budget_root / "run-01", target_is_directory=True)

    with pytest.raises(ValueError, match="non-symlink"):
        aggregate_runs(budget_root, run_roots=(alias,))


def test_aggregate_rejects_an_incomplete_run(tmp_path: Path) -> None:
    budget_root = tmp_path / "B5"
    _write_run(budget_root, 1, recall=0.7, coverage=0.5, selected=4.0)
    manifest = budget_root / "run-01" / "run_manifest.json"
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["status"] = {"state": "running", "expected_tasks": 2, "completed_tasks": 1}
    atomic_write_json(manifest, payload)

    with pytest.raises(ValueError, match="run is not complete"):
        aggregate_runs(budget_root)


def test_aggregate_rejects_mixed_methods_or_budgets(tmp_path: Path) -> None:
    budget_root = tmp_path / "B5"
    _write_run(budget_root, 1, recall=0.6, coverage=0.4, selected=3.0)
    _write_run(budget_root, 2, recall=0.8, coverage=0.6, selected=5.0)
    manifest = budget_root / "run-02" / "run_manifest.json"
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["config"]["budget"] = 10
    atomic_write_json(manifest, payload)

    with pytest.raises(ValueError, match="different methods or budgets"):
        aggregate_runs(budget_root)

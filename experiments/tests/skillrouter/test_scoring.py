from __future__ import annotations

import json
from pathlib import Path

import pytest

from skillfabric_experiments.core.runs import create_run_manifest, read_run_manifest
from skillfabric_experiments.skillrouter.artifacts import atomic_write_json
from skillfabric_experiments.skillrouter.data import (
    ScoringLabel,
    ScoringLabels,
    canonical_json_sha256,
)
from skillfabric_experiments.skillrouter.identity import IdentityMap, IdentityReport
from skillfabric_experiments.skillrouter.models import (
    AttemptRecord,
    BenchmarkTask,
    CapabilityReport,
    MethodMetadata,
    MethodRouteResult,
    RouteRequest,
    TerminalResult,
)
from skillfabric_experiments.skillrouter.scoring import score_run

_SOURCES = ("pool/a", "pool/b", "pool/c")
_GRAPHS = tuple(f"skill:test-{index:016x}" for index in range(3))


def _identity_map() -> IdentityMap:
    payload = {
        "base_index_records": 3,
        "gold_index_records": 0,
        "index_records": 3,
        "unique_content_hashes": 3,
        "graph_ids": 3,
        "source_identities": 3,
        "hard_pool_ids": 3,
        "complete_hard_pool_closure": True,
        "base_index_sha256": "1" * 64,
        "gold_index_sha256": "2" * 64,
        "manifests_sha256": "3" * 64,
        "mapping_sha256": "4" * 64,
    }
    report = IdentityReport(
        **payload,
        snapshot_sha256=canonical_json_sha256(payload),
    )
    graph_to_source = dict(zip(_GRAPHS, _SOURCES, strict=True))
    return IdentityMap(
        graph_to_source=graph_to_source,
        source_to_graph={source: graph for graph, source in graph_to_source.items()},
        content_hash_by_graph_id=dict.fromkeys(_GRAPHS, "a" * 64),
        report=report,
    )


def _labels() -> ScoringLabels:
    return ScoringLabels(
        (
            ScoringLabel(
                task_id="task-a",
                gt_skill_ids=(_SOURCES[0],),
                relevance={_SOURCES[0]: 2},
                core_gt_ids=(_SOURCES[0],),
                auxiliary_gt_ids=(),
                task_type="single",
            ),
            ScoringLabel(
                task_id="task-b",
                gt_skill_ids=(_SOURCES[1], _SOURCES[2]),
                relevance={_SOURCES[1]: 2, _SOURCES[2]: 2},
                core_gt_ids=(_SOURCES[1], _SOURCES[2]),
                auxiliary_gt_ids=(),
                task_type="multi",
            ),
        )
    )


def _terminal(task_id: str, selected: tuple[int, ...]) -> TerminalResult:
    graph_ids = tuple(_GRAPHS[index] for index in selected)
    source_ids = tuple(_SOURCES[index] for index in selected)
    request = RouteRequest(
        run_id="run-04",
        trace_id=f"trace-{task_id}",
        task=BenchmarkTask(task_id=task_id, instruction_text=f"Route {task_id}."),
        budget=5,
    )
    result = MethodRouteResult(
        method="skillfabric",
        budget=5,
        status="completed_nonempty" if selected else "completed_empty",
        raw_items=graph_ids,
        native_items=graph_ids,
        graph_skill_ids=graph_ids,
        invalid_items=(),
        selected_count=len(selected),
        attempts=(
            AttemptRecord(
                attempt=1,
                status="completed",
                duration_seconds=0.5,
                usage={"total_tokens": 10},
            ),
        ),
        latency=0.5,
        usage={"total_tokens": 10},
        cost=0.25,
    )
    return TerminalResult.from_method_result(
        request=request,
        method_metadata=MethodMetadata(
            method="skillfabric",
            model="configurable-model",
            reasoning_effort="medium",
        ),
        capability=CapabilityReport(capable=True),
        result=result,
        prediction_ids=source_ids,
    )


def _create_run(tmp_path: Path) -> Path:
    run_root = tmp_path / "run-04"
    create_run_manifest(
        run_root,
        run_id="run-04",
        benchmark="SkillRouter",
        method="skillfabric",
        condition="B5",
        config={"budget": 5, "repetition": 4},
        dataset={"name": "SkillRouter", "task_ids": ["task-a", "task-b"]},
        graph={"build_id": "current-graph"},
        expected_tasks=2,
    )
    terminals = {
        "task-a": _terminal("task-a", (0,)),
        "task-b": _terminal("task-b", (1,)),
    }
    for task_id, terminal in terminals.items():
        atomic_write_json(run_root / "tasks" / task_id / "result.json", terminal.to_dict())
    atomic_write_json(
        run_root / "predictions.json",
        {task_id: list(result.prediction_ids) for task_id, result in terminals.items()},
    )
    return run_root


def test_score_run_computes_recall_coverage_and_diagnostics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "skillfabric_experiments.skillrouter.scoring.load_scoring_labels",
        lambda _root: _labels(),
    )
    run_root = _create_run(tmp_path)

    outcome = score_run(
        run_root,
        data_root=tmp_path / "data",
        identity_loader=_identity_map,
    )

    assert [item.recall for item in outcome.per_task] == [1.0, 0.5]
    assert [item.full_coverage for item in outcome.per_task] == [1.0, 0.0]
    assert outcome.summary["groups"]["all"] == {
        "count": 2,
        "recall_mean": 0.75,
        "full_coverage_mean": 0.5,
        "avg_selected": 1.0,
    }
    assert outcome.summary["diagnostics"]["usage"]["totals"] == {"total_tokens": 20.0}
    assert outcome.summary["diagnostics"]["cost_usd"] == {
        "available_tasks": 2,
        "total": 0.5,
    }
    assert read_run_manifest(run_root)["status"]["state"] == "complete"
    assert (run_root / "per_task_metrics.jsonl").is_file()
    assert (run_root / "diagnostics.jsonl").is_file()


def test_score_run_rejects_predictions_that_drift_from_terminal_results(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "skillfabric_experiments.skillrouter.scoring.load_scoring_labels",
        lambda _root: _labels(),
    )
    run_root = _create_run(tmp_path)
    predictions = json.loads((run_root / "predictions.json").read_text(encoding="utf-8"))
    predictions["task-a"] = [_SOURCES[1]]
    atomic_write_json(run_root / "predictions.json", predictions)

    with pytest.raises(ValueError, match="does not match terminal"):
        score_run(
            run_root,
            data_root=tmp_path / "data",
            identity_loader=_identity_map,
        )


def test_score_run_rejects_a_symlinked_run_root(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    run_root.mkdir()
    alias = tmp_path / "run-alias"
    alias.symlink_to(run_root, target_is_directory=True)

    with pytest.raises(ValueError, match="regular directory"):
        score_run(alias)

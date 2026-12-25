from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import pytest

from skillfabric_experiments.agentskillos.evaluation.agentskillos_official import (
    CheckpointStore,
    fit_bradley_terry,
    run_all_comparisons,
    scores_to_scale,
)


def _task_workspace(run: Path, task_id: str) -> Path:
    workspace = run / task_id / "workspace"
    workspace.mkdir(parents=True)
    return workspace


def test_checkpoint_keys_match_the_official_evaluator() -> None:
    assert (
        CheckpointStore.make_rank_key("method-b", "method-a", "task-1", "fwd")
        == "method-a_vs_method-b___task-1___rev"
    )
    assert (
        CheckpointStore.make_compare_key(
            "run-a",
            "run-b",
            "task-1",
            "ab",
            "ranking.json",
        )
        == "run-a_vs_run-b___task-1___ab___ranking.json"
    )


def test_bradley_terry_matches_the_formal_ablation_result() -> None:
    wins = np.asarray(
        [
            [0.0, 35.0, 35.5, 40.5, 36.0],
            [25.0, 0.0, 24.0, 31.5, 33.0],
            [24.5, 36.0, 0.0, 28.5, 30.0],
            [19.5, 28.5, 31.5, 0.0, 35.0],
            [24.0, 27.0, 30.0, 25.0, 0.0],
        ],
        dtype=float,
    )

    raw = fit_bradley_terry(wins, alpha=0.1)
    scaled = scores_to_scale(raw)

    assert raw.tolist() == pytest.approx(
        [0.3654, -0.0879, -0.0141, -0.0745, -0.1889],
        abs=5e-5,
    )
    assert scaled.tolist() == pytest.approx(
        [100.0, 18.23, 31.54, 20.65, 0.0],
        abs=5e-3,
    )


def test_comparison_runner_is_injected_without_module_patching(tmp_path: Path) -> None:
    task_id = "task-1"
    tasks_dir = tmp_path / "tasks"
    tasks_dir.mkdir()
    (tasks_dir / f"{task_id}.json").write_text(
        '{"prompt":"compare","evaluators":[]}\n',
        encoding="utf-8",
    )
    run_a = tmp_path / "run-a"
    run_b = tmp_path / "run-b"
    workspace_a = _task_workspace(run_a, task_id)
    workspace_b = _task_workspace(run_b, task_id)
    calls: list[tuple[Path, Path]] = []

    async def compare(
        _task_id: str,
        _task_prompt: str,
        first: Path,
        second: Path,
        _evaluator_paths: set[str],
    ) -> dict[str, str]:
        calls.append((first, second))
        return {"preference": "A", "reason": "fixture"}

    wins, details = asyncio.run(
        run_all_comparisons(
            [run_a, run_b],
            ["A", "B"],
            tasks_dir,
            comparison_runner=compare,
        )
    )

    assert calls == [
        (workspace_a, workspace_b),
        (workspace_b, workspace_a),
    ]
    assert wins.tolist() == [[0.0, 1.0], [1.0, 0.0]]
    assert [detail["direction"] for detail in details] == ["fwd", "rev"]

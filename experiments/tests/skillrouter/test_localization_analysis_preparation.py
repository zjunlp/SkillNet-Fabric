from __future__ import annotations

from pathlib import Path
from threading import Barrier, Event, Lock
from types import SimpleNamespace
from typing import Any

import pytest

from skillfabric_experiments.skillrouter.localization_analysis import preparation
from skillfabric_experiments.skillrouter.localization_analysis.protocol import (
    LocalizationAnalysisProtocol,
)
from skillfabric_experiments.skillrouter.localization_analysis.wiki import WikiProjectionArtifact
from skillfabric_experiments.skillrouter.models import BenchmarkTask


class _Ranking:
    def __init__(self, task_id: str) -> None:
        self.task_id = task_id
        self._candidates = (SimpleNamespace(skill_id=f"skill:{task_id}"),)

    def prefix(self, _budget: int, **_kwargs: Any) -> tuple[Any, ...]:
        return self._candidates


def _projection(
    root: Path,
    *,
    condition: str,
    task_id: str | None,
) -> WikiProjectionArtifact:
    return WikiProjectionArtifact(
        condition=condition,
        task_id=task_id,
        candidate_count=1,
        root=root,
        manifest_sha256="1" * 64,
        tree_sha256="2" * 64,
    )


def test_preparation_runs_tasks_concurrently_and_publishes_canonical_order(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    tasks = (
        BenchmarkTask(task_id="task-a", instruction_text="Route A."),
        BenchmarkTask(task_id="task-b", instruction_text="Route B."),
    )
    barrier = Barrier(len(tasks))
    lock = Lock()
    ranking_threads: set[int] = set()
    published: dict[str, Any] = {}
    source = SimpleNamespace(
        build_id="graph-build",
        skills={f"skill:{task.task_id}": object() for task in tasks},
    )
    graph_report = SimpleNamespace(build_id="graph-build")
    manifest = SimpleNamespace(store_sha256="f" * 64)
    protocol = LocalizationAnalysisProtocol(
        protocol_id="test-analysis",
        selection_budget=1,
        retrieval_anchor_limit=1,
        max_depth=1,
        reasoning_effort="low",
        localization_budgets=(1, 2),
        full_pool_size=2,
        routing_models=("test-model",),
        repetitions=(1,),
        scored_task_count=2,
    )

    def prepare_ranking(task: BenchmarkTask, **_kwargs: Any) -> _Ranking:
        import threading

        with lock:
            ranking_threads.add(threading.get_ident())
        barrier.wait(timeout=2)
        return _Ranking(task.task_id)

    def materialize_task(
        _workspace: Any,
        _source: Any,
        task: BenchmarkTask,
        _ranking: Any,
        budget: int,
        *,
        target: Path,
        protocol: LocalizationAnalysisProtocol,
    ) -> WikiProjectionArtifact:
        return _projection(
            target / "task_wiki",
            condition=protocol.condition_label(budget),
            task_id=task.task_id,
        )

    def publish_store(_root: Path, **kwargs: Any) -> Any:
        published.update(kwargs)
        return manifest

    monkeypatch.setattr(
        preparation,
        "load_scored_tasks",
        lambda _root, **_kwargs: tasks,
    )
    monkeypatch.setattr(preparation, "load_identity_map", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(
        preparation,
        "validate_graph_workspace",
        lambda *_args, **_kwargs: graph_report,
    )
    monkeypatch.setattr(preparation, "graph_snapshot_sha256", lambda _report: "a" * 64)
    monkeypatch.setattr(preparation, "Workspace", lambda _root: object())
    monkeypatch.setattr(preparation, "load_wiki_source", lambda _workspace: source)
    monkeypatch.setattr(preparation, "prepare_task_ranking", prepare_ranking)
    monkeypatch.setattr(preparation, "write_task_ranking", lambda *_args: None)
    monkeypatch.setattr(preparation, "materialize_task_wiki", materialize_task)
    monkeypatch.setattr(
        preparation,
        "materialize_full_pool_wiki",
        lambda _workspace, _source, *, target, protocol: _projection(  # noqa: ARG005
            target / "task_wiki",
            condition="FULL",
            task_id=None,
        ),
    )
    monkeypatch.setattr(preparation, "publish_localization_store", publish_store)

    result = preparation.prepare_localization_store(
        store_root=tmp_path / "store",
        graph_workspace=tmp_path / "graph",
        data_root=tmp_path / "data",
        identity_root=tmp_path / "identity",
        env_file=tmp_path / ".env",
        parallel=2,
        protocol=protocol,
    )

    assert result is manifest
    assert len(ranking_threads) == 2
    assert tuple(published["rankings"]) == ("task-a", "task-b")
    assert all(
        tuple(published["finite_wikis"][protocol.condition_label(budget)]) == ("task-a", "task-b")
        for budget in protocol.finite_budgets
    )
    assert published["preverified_artifacts"] is True


def test_parallel_preparation_cancels_pending_tasks_after_failure() -> None:
    tasks = tuple(range(20))
    first_wave = Barrier(2)
    release = Event()
    lock = Lock()
    started: list[int] = []

    def prepare_task(task: int) -> int:
        with lock:
            started.append(task)
        if task < 2:
            first_wave.wait(timeout=10)
        if task == 0:
            raise RuntimeError("ranking failed")
        release.wait(timeout=0.1)
        return task

    with pytest.raises(RuntimeError, match="ranking failed"):
        preparation._run_task_preparations(
            tasks,
            prepare_task,
            parallel=2,
        )

    assert len(started) < len(tasks)

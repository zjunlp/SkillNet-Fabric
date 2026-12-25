from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from skillfabric.router.expansion import ExpansionResult
from skillfabric.router.models import RouterSkillCandidate

from skillfabric_experiments.skillrouter.data import canonical_json_sha256
from skillfabric_experiments.skillrouter.localization_analysis.ranking import (
    TaskLocalizationRanking,
    load_task_ranking,
    prepare_task_ranking,
    write_task_ranking,
)
from skillfabric_experiments.skillrouter.models import BenchmarkTask


def _candidates(count: int = 10000) -> tuple[RouterSkillCandidate, ...]:
    return tuple(
        RouterSkillCandidate(
            skill_id=f"skill:item-{index:016x}",
            name=f"item-{index}",
            score=1.0 / (index + 1),
            is_seed=index < 100,
            retrieval_ranks={"bm25": index + 1, "embedding": index + 1} if index < 100 else {},
            graph_depth=0 if index < 100 else 1 + (index % 2),
        )
        for index in range(count)
    )


def _ranking() -> TaskLocalizationRanking:
    return TaskLocalizationRanking.create(
        task=BenchmarkTask(task_id="task-a", instruction_text="Route this task."),
        graph_build_id="graph-build",
        graph_fingerprint="a" * 64,
        candidates=_candidates(),
    )


def test_prepare_task_ranking_uses_frozen_retrieval_and_expansion_contract() -> None:
    candidates = _candidates()
    source = SimpleNamespace(
        build_id="graph-build",
        skills={candidate.skill_id: object() for candidate in candidates},
        core_edges=(
            SimpleNamespace(type="depend_on"),
            SimpleNamespace(type="similar_to"),
            SimpleNamespace(type="compose_with"),
        ),
    )
    calls: list[tuple[str, int, int]] = []
    expansion_edge_types: list[str] = []

    def retrieve(workspace, query, skills, *, limit, env_file, embedding_provider=None):
        del workspace, skills, env_file, embedding_provider
        calls.append((query, limit, 0))
        return list(candidates[:100])

    def expand(seeds, edges, skills, *, max_depth, limit):
        del seeds, skills
        expansion_edge_types.extend(edge.type for edge in edges)
        calls.append(("expand", max_depth, limit))
        return ExpansionResult(candidates=candidates, alternatives=())

    ranking = prepare_task_ranking(
        BenchmarkTask(task_id="task-a", instruction_text="Route this task."),
        workspace=Path("/graph"),
        source=source,
        graph_fingerprint="a" * 64,
        env_file=Path("/.env"),
        retriever=retrieve,
        expander=expand,
    )

    assert calls == [("Route this task.", 100, 0), ("expand", 2, 10000)]
    assert expansion_edge_types == ["depend_on", "similar_to", "compose_with"]
    assert len(ranking.candidates) == 10000
    assert ranking.prefix(10) == candidates[:10]
    assert all(candidate.is_seed for candidate in ranking.prefix(10))


def test_ranking_preserves_realized_size_when_depth_two_cannot_fill_the_largest_cap() -> None:
    candidates = _candidates(3200)

    ranking = TaskLocalizationRanking.create(
        task=BenchmarkTask(task_id="task-a", instruction_text="Route this task."),
        graph_build_id="graph-build",
        graph_fingerprint="a" * 64,
        candidates=candidates,
    )

    assert len(ranking.candidates) == 3200
    assert ranking.prefix(10000) == candidates


def test_ranking_round_trip_is_canonical_and_content_addressed(tmp_path: Path) -> None:
    ranking = _ranking()
    path = tmp_path / "task-a.json"

    write_task_ranking(path, ranking)
    loaded = load_task_ranking(
        path,
        task=BenchmarkTask(task_id="task-a", instruction_text="Route this task."),
        graph_build_id="graph-build",
        graph_fingerprint="a" * 64,
    )

    assert loaded == ranking
    assert json.loads(path.read_text(encoding="utf-8")) == ranking.to_dict()


def test_ranking_rejects_unknown_or_duplicate_candidates() -> None:
    candidates = list(_candidates())
    candidates[-1] = candidates[0]

    with pytest.raises(ValueError, match="unique"):
        TaskLocalizationRanking.create(
            task=BenchmarkTask(task_id="task-a", instruction_text="Route this task."),
            graph_build_id="graph-build",
            graph_fingerprint="a" * 64,
            candidates=tuple(candidates),
        )


def test_prepare_task_ranking_rejects_candidate_outside_graph() -> None:
    candidates = _candidates()
    source = SimpleNamespace(
        build_id="graph-build",
        skills={candidate.skill_id: object() for candidate in candidates[:-1]},
        core_edges=(),
    )

    with pytest.raises(ValueError, match="outside the graph"):
        prepare_task_ranking(
            BenchmarkTask(task_id="task-a", instruction_text="Route this task."),
            workspace=Path("/graph"),
            source=source,
            graph_fingerprint="a" * 64,
            env_file=Path("/.env"),
            retriever=lambda *_args, **_kwargs: list(candidates[:100]),
            expander=lambda *_args, **_kwargs: ExpansionResult(
                candidates=candidates,
                alternatives=(),
            ),
        )


def test_load_rejects_query_or_content_drift(tmp_path: Path) -> None:
    ranking = _ranking()
    path = tmp_path / "task-a.json"
    write_task_ranking(path, ranking)

    with pytest.raises(ValueError, match="query"):
        load_task_ranking(
            path,
            task=BenchmarkTask(task_id="task-a", instruction_text="Different task."),
            graph_build_id="graph-build",
            graph_fingerprint="a" * 64,
        )


def test_load_rejects_seed_prefix_drift_even_when_content_is_rehashed(tmp_path: Path) -> None:
    path = tmp_path / "task-a.json"
    write_task_ranking(path, _ranking())
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["candidates"][0]["is_seed"] = False
    content = {key: value for key, value in payload.items() if key != "ranking_sha256"}
    payload["ranking_sha256"] = canonical_json_sha256(content)
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="retrieval anchors"):
        load_task_ranking(
            path,
            task=BenchmarkTask(task_id="task-a", instruction_text="Route this task."),
            graph_build_id="graph-build",
            graph_fingerprint="a" * 64,
        )

    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["candidates"][0]["name"] = "tampered"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="digest"):
        load_task_ranking(
            path,
            task=BenchmarkTask(task_id="task-a", instruction_text="Route this task."),
            graph_build_id="graph-build",
            graph_fingerprint="a" * 64,
        )

from __future__ import annotations

import json
from pathlib import Path

import pytest
from skillfabric.graph.models import Edge
from skillfabric.registry.models import SkillNode
from skillfabric.router.models import RouterSkillCandidate
from skillfabric.wiki.loader import WikiSource

from skillfabric_experiments.skillrouter.localization_analysis.ranking import (
    TaskLocalizationRanking,
)
from skillfabric_experiments.skillrouter.localization_analysis.wiki import (
    inspect_wiki_projection,
    materialize_task_wiki,
    project_ranking_bundle,
)
from skillfabric_experiments.skillrouter.models import BenchmarkTask


def _task() -> BenchmarkTask:
    return BenchmarkTask(task_id="task-a", instruction_text="Route this task.")


def _ranking() -> TaskLocalizationRanking:
    candidates = tuple(
        RouterSkillCandidate(
            skill_id=f"skill:item-{index:05d}",
            name=f"item-{index}",
            score=1.0 / (index + 1),
            is_seed=index < 100,
            retrieval_ranks={"bm25": index + 1} if index < 100 else {},
            graph_depth=0 if index < 100 else 1,
        )
        for index in range(10000)
    )
    return TaskLocalizationRanking.create(
        task=_task(),
        graph_build_id="graph-build",
        graph_fingerprint="a" * 64,
        candidates=candidates,
    )


def _source() -> WikiSource:
    skills = {
        f"skill:item-{index:05d}": SkillNode(
            id=f"skill:item-{index:05d}",
            type="skill",
            name=f"item-{index}",
            description=f"Capability {index}",
            content_hash=f"hash-{index}",
        )
        for index in range(10000)
    }
    return WikiSource(
        build_id="graph-build",
        skills=skills,
        contracts={},
        core_edges=[
            Edge(
                source="skill:item-00000",
                target="skill:item-00001",
                type="depend_on",
                confidence=0.9,
                reason="in-prefix dependency",
            ),
            Edge(
                source="skill:item-00002",
                target="skill:item-00003",
                type="similar_to",
                confidence=0.8,
                reason="in-prefix alternative",
            ),
            Edge(
                source="skill:item-00004",
                target="skill:item-00010",
                type="compose_with",
                confidence=0.7,
                reason="crosses the K10 boundary",
            ),
        ],
    )


def test_projected_bundles_are_strict_nested_prefixes() -> None:
    ranking = _ranking()
    source = _source()
    bundles = {
        budget: project_ranking_bundle(_task(), ranking, source, budget)
        for budget in (10, 100, 1000, 5000, 10000)
    }

    for budget, bundle in bundles.items():
        assert bundle.selected_skills == ranking.prefix(budget)
        assert len(bundle.selected_skills) == budget
    for lower, upper in zip((10, 100, 1000, 5000), (100, 1000, 5000, 10000), strict=True):
        assert bundles[upper].selected_skills[:lower] == bundles[lower].selected_skills


def test_projection_keeps_edges_and_similarity_metadata_inside_candidate_set() -> None:
    bundle = project_ranking_bundle(_task(), _ranking(), _source(), 10)
    candidate_ids = {candidate.skill_id for candidate in bundle.selected_skills}

    assert {(edge.source, edge.target) for edge in bundle.graph_edges} == {
        ("skill:item-00000", "skill:item-00001"),
        ("skill:item-00002", "skill:item-00003"),
    }
    assert bundle.alternatives[0].skill_id == "skill:item-00003"
    assert bundle.alternatives[0].alternative_to == "skill:item-00002"
    assert all(
        endpoint in candidate_ids
        for alternative in bundle.alternatives
        for endpoint in (alternative.skill_id, alternative.alternative_to)
    )


def test_materialization_and_inspection_bind_exact_manifest_candidates(tmp_path: Path) -> None:
    ranking = _ranking()
    task = _task()

    def materializer(workspace, bundle, *, trace_dir, wiki_source):
        del workspace, wiki_source
        root = trace_dir / "task_wiki"
        (root / "edges").mkdir(parents=True)
        manifest = {
            "query": bundle.query,
            "skills": [{"skill_id": item.skill_id} for item in bundle.selected_skills],
            "semantic_edges_path": "edges/semantic_edges.jsonl",
            "alternatives": [item.to_dict() for item in bundle.alternatives],
        }
        (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        (root / "edges" / "semantic_edges.jsonl").write_text(
            "".join(json.dumps(edge.to_dict()) + "\n" for edge in bundle.graph_edges),
            encoding="utf-8",
        )
        (root / "EXPLORER.md").write_text("Conflicting product instructions.", encoding="utf-8")
        return type("Result", (), {"root": root})()

    artifact = materialize_task_wiki(
        tmp_path / "graph",
        _source(),
        task,
        ranking,
        10,
        target=tmp_path / "K00010" / task.task_id,
        materializer=materializer,
    )
    reloaded = inspect_wiki_projection(
        artifact.root,
        condition="K00010",
        task_id=task.task_id,
        expected_query=task.instruction_text,
        expected_candidate_ids=tuple(item.skill_id for item in ranking.prefix(10)),
    )

    assert artifact == reloaded
    assert artifact.candidate_count == 10
    assert not (artifact.root / "EXPLORER.md").exists()

    manifest_path = artifact.root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["query"] = "A different task."
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="query"):
        inspect_wiki_projection(
            artifact.root,
            condition="K00010",
            task_id=task.task_id,
            expected_query=task.instruction_text,
            expected_candidate_ids=tuple(item.skill_id for item in ranking.prefix(10)),
        )

from __future__ import annotations

import json
from pathlib import Path

import pytest
from skillfabric.graph.semantic.models import EmbeddingRecord
from skillfabric.registry.scanner import scan_and_parse

from skillfabric_experiments.agentskillos.config import TIER_GRAPH_IDS, RunConfig
from skillfabric_experiments.core.artifacts import atomic_write_json, atomic_write_jsonl
from skillfabric_experiments.graph_build.large_scale.embedding_store import (
    write_binary_embedding_store,
)


def _env_file(tmp_path: Path) -> Path:
    path = tmp_path / "runtime.env"
    path.write_text("MODEL=local\n", encoding="utf-8")
    return path


def _fixture_inputs(tmp_path: Path) -> tuple[Path, Path]:
    skill_root = tmp_path / "skill-seeds"
    tasks_dir = tmp_path / "tasks"
    for index in range(53):
        skill_dir = skill_root / f"fixture-skill-{index:02d}"
        skill_dir.mkdir(parents=True, exist_ok=True)
        (skill_dir / "SKILL.md").write_text(
            "---\n"
            f"name: fixture-skill-{index:02d}\n"
            f"description: Fixture capability {index}.\n"
            "---\n\n"
            f"# Fixture skill {index}\n",
            encoding="utf-8",
        )
    tasks_dir.mkdir(parents=True, exist_ok=True)
    for index in range(30):
        (tasks_dir / f"task-{index:02d}.json").write_text("{}\n", encoding="utf-8")
    return skill_root, tasks_dir


def _workspace(tmp_path: Path, *, node_count: int | None = None) -> Path:
    skill_root, _ = _fixture_inputs(tmp_path)
    skills = scan_and_parse(skill_root)
    selected = skills if node_count is None else skills[:node_count]
    workspace = tmp_path / "graph-workspace"
    for relative in (
        "graph",
        "reports",
        "wiki/skills/cards",
        "wiki/skills/sources",
    ):
        (workspace / relative).mkdir(parents=True, exist_ok=True)
    atomic_write_json(
        workspace / "status.json",
        {"state": "ready", "stage": "complete", "build_id": "test"},
    )
    atomic_write_json(
        workspace / "build_request.json",
        {"graph": "G_SR", "build_id": "test"},
    )
    atomic_write_json(
        workspace / "graph" / "graph.json",
        {
            "build_id": "test",
            "nodes": [skill.to_dict() for skill in selected],
            "edges": [],
        },
    )
    atomic_write_jsonl(
        workspace / "graph" / "registry.jsonl",
        (skill.to_dict() for skill in selected),
    )
    atomic_write_jsonl(workspace / "graph" / "contracts.jsonl", ())
    (workspace / "graph" / "bm25.sqlite").write_bytes(b"fixture")
    write_binary_embedding_store(
        workspace / "graph" / "embeddings.json",
        model_id="openai/bge-m3",
        dimension=1024,
        records=[
            EmbeddingRecord(
                key=f"skill:{skill.id}",
                skill_id=skill.id,
                kind="skill",
                field_name="",
                text_hash=skill.content_hash,
                vector=(1.0, *([0.0] * 1023)),
            )
            for skill in selected
        ],
    )
    atomic_write_json(
        workspace / "reports" / "build_summary.json",
        {
            "build_id": "test",
            "skill_count": len(selected),
            "edge_count": 0,
            "embedding": {"model_id": "openai/bge-m3", "dimension": 1024},
        },
    )
    (workspace / "wiki" / "index.md").write_text("# Wiki\n", encoding="utf-8")
    return workspace


def _config(tmp_path: Path, **overrides: object) -> RunConfig:
    skill_root, tasks_dir = _fixture_inputs(tmp_path)
    values = {
        "tier": "seeds",
        "graph_workspace": tmp_path / "graph-workspace",
        "env_file": _env_file(tmp_path),
        "model": "local-model",
        "reasoning_effort": "low",
        "runs_root": tmp_path / "runs",
        "skill_root_path": skill_root,
        "tasks_dir_path": tasks_dir,
        **overrides,
    }
    return RunConfig(**values)


def test_run_config_keeps_paper_defaults_without_freezing_model_pairs(tmp_path: Path) -> None:
    config = _config(tmp_path)

    assert config.parallel == 1
    assert config.timeout_seconds == 0.0
    assert config.max_selected_skills == 8
    assert config.executor_retries == 1
    assert config.model == "local-model"
    assert config.reasoning_effort == "low"


def test_agentskillos_tiers_use_canonical_published_graph_ids() -> None:
    assert TIER_GRAPH_IDS == {
        "seeds": "G_A53",
        "500": "G_A500",
        "1k": "G_A1K",
    }


def test_validate_accepts_current_structural_graph(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    config = _config(tmp_path, graph_workspace=workspace)

    validation = config.validate()

    assert validation["skills"] == 53
    assert validation["tasks"] == 30
    assert validation["build_id"] == "test"
    assert validation["graph"] == {
        "build_id": "test",
        "graph": "G_A53",
        "skill_count": 53,
        "edge_count": 0,
        "embedding": {"model": "openai/bge-m3", "dimension": 1024},
    }


def test_validate_rejects_graph_from_another_tier(tmp_path: Path) -> None:
    config = _config(tmp_path, graph_workspace=_workspace(tmp_path, node_count=1))

    with pytest.raises(ValueError, match="graph has 1 nodes"):
        config.validate()


def test_validate_rejects_same_size_graph_from_different_skill_pool(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    graph_path = workspace / "graph" / "graph.json"
    graph = json.loads(graph_path.read_text(encoding="utf-8"))
    graph["nodes"][0] = {
        "id": "skill:not-from-current-pool",
        "type": "skill",
        "name": "not-from-current-pool",
        "description": "Wrong pool member.",
        "content_hash": "0" * 64,
    }
    atomic_write_json(graph_path, graph)
    config = _config(tmp_path, graph_workspace=workspace)

    with pytest.raises(ValueError, match="skill manifest does not match"):
        config.validate()


def test_validate_rejects_inconsistent_embedding_identity(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    summary_path = workspace / "reports" / "build_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["embedding"]["model_id"] = "other/model"
    atomic_write_json(summary_path, summary)
    config = _config(tmp_path, graph_workspace=workspace)

    with pytest.raises(ValueError, match="embedding metadata"):
        config.validate()


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"model": ""}, "model must be"),
        ({"reasoning_effort": ""}, "reasoning_effort must be"),
        ({"parallel": 0}, "parallel must be"),
        ({"timeout_seconds": -1}, "timeout_seconds must be"),
        ({"explorer_max_turns": 0}, "explorer_max_turns must be"),
        ({"planner_max_attempts": 0}, "planner_max_attempts must be"),
    ],
)
def test_run_config_rejects_invalid_values(
    tmp_path: Path,
    overrides: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        _config(tmp_path, **overrides)

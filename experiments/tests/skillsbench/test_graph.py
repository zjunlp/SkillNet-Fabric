from __future__ import annotations

import json
from pathlib import Path

import pytest
from skillfabric.graph.semantic.models import EmbeddingRecord

from skillfabric_experiments.graph_build.large_scale.embedding_store import (
    write_binary_embedding_store,
)
from skillfabric_experiments.skillsbench.corpus import load_corpus_manifest
from skillfabric_experiments.skillsbench.graph import GraphValidationError, validate_graph_workspace

BASE_ID = "skill:base-a-1111111111111111"
OVERLAY_ID = "skill:overlay-b-2222222222222222"


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _nodes() -> dict[str, str]:
    return {BASE_ID: "a" * 64, OVERLAY_ID: "b" * 64}


def _node(node_id: str, content_hash: str) -> dict[str, object]:
    return {
        "id": node_id,
        "type": "skill",
        "name": node_id.removeprefix("skill:").rsplit("-", 1)[0],
        "description": "Public description.",
        "content_hash": content_hash,
    }


def _workspace(tmp_path: Path) -> tuple[Path, object]:
    workspace = tmp_path / "workspace"
    corpus = load_corpus_manifest(
        {
            "schema_version": 1,
            "corpus_id": "skillsbench@1.1",
            "skill_count": 2,
            "included_layers": ["registry-base", "skillsbench-v1.1-gold"],
            "excluded_layers": ["skillrouter-gold"],
            "nodes": _nodes(),
        }
    )
    _write_json(
        workspace / "status.json",
        {"state": "ready", "stage": "complete", "build_id": "build-1"},
    )
    _write_json(
        workspace / "build_request.json",
        {"build_id": "build-1", "graph": "G_SB"},
    )
    _write_json(
        workspace / "graph" / "graph.json",
        {
            "build_id": "build-1",
            "nodes": [_node(node_id, digest) for node_id, digest in _nodes().items()],
            "edges": [],
        },
    )
    (workspace / "graph" / "registry.jsonl").write_text("{}\n", encoding="utf-8")
    (workspace / "graph" / "contracts.jsonl").write_text("{}\n", encoding="utf-8")
    (workspace / "graph" / "bm25.sqlite").write_bytes(b"fixture\n")
    write_binary_embedding_store(
        workspace / "graph" / "embeddings.json",
        model_id="fixture",
        dimension=2,
        records=[
            EmbeddingRecord(
                key=f"skill:{node_id}",
                skill_id=node_id,
                kind="skill",
                field_name="",
                text_hash=digest,
                vector=(1.0, 0.0),
            )
            for node_id, digest in _nodes().items()
        ],
    )
    _write_json(
        workspace / "reports" / "build_summary.json",
        {
            "build_id": "build-1",
            "skill_count": 2,
            "edge_count": 0,
            "embedding": {"model_id": "fixture", "dimension": 2},
        },
    )
    for directory in (
        "wiki/skills/cards",
        "wiki/skills/sources",
    ):
        (workspace / directory).mkdir(parents=True, exist_ok=True)
    (workspace / "wiki" / "index.md").write_text("# Wiki\n", encoding="utf-8")
    return workspace, corpus


def test_validates_ready_workspace_against_corpus(tmp_path: Path) -> None:
    workspace, corpus = _workspace(tmp_path)

    validated = validate_graph_workspace(workspace, "build-1", corpus)

    assert validated.build_id == "build-1"
    assert validated.skill_count == 2
    assert validated.embedding_model_id == "fixture"
    assert validated.workspace == workspace.resolve()


def test_rejects_graph_node_drift(tmp_path: Path) -> None:
    workspace, corpus = _workspace(tmp_path)
    path = workspace / "graph" / "graph.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["nodes"][0]["content_hash"] = "c" * 64
    _write_json(path, payload)

    with pytest.raises(GraphValidationError, match="corpus manifest"):
        validate_graph_workspace(workspace, "build-1", corpus)


def test_rejects_embedding_configuration_drift(tmp_path: Path) -> None:
    workspace, corpus = _workspace(tmp_path)
    summary_path = workspace / "reports" / "build_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["embedding"]["dimension"] = 3
    _write_json(summary_path, summary)

    with pytest.raises(GraphValidationError, match="embedding"):
        validate_graph_workspace(workspace, "build-1", corpus)

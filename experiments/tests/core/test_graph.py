from __future__ import annotations

import json
from pathlib import Path

import pytest

from skillfabric_experiments.core.artifacts import tree_sha256_hex
from skillfabric_experiments.core.graph import GraphWorkspaceError, inspect_graph_workspace
from skillfabric_experiments.core.workspace import graph_inputs, prepare_graph


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _ready_workspace(root: Path, *, build_id: str = "current-gsr") -> Path:
    _write_json(
        root / "status.json",
        {"state": "ready", "stage": "complete", "build_id": build_id},
    )
    _write_json(
        root / "build_request.json",
        {"schema_version": 1, "build_id": build_id, "graph": "G_SR"},
    )
    _write_json(
        root / "reports" / "build_summary.json",
        {
            "build_id": build_id,
            "skill_count": 79_141,
            "edge_count": 469_382,
            "embedding": {"model_id": "openai/bge-m3", "dimension": 1024},
        },
    )
    for relative in (
        "graph/graph.json",
        "graph/registry.jsonl",
        "graph/contracts.jsonl",
        "graph/bm25.sqlite",
        "graph/embeddings.json",
        "graph/embeddings.npy",
        "wiki/index.md",
    ):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"runtime-artifact")
    for relative in (
        "wiki/skills/cards",
        "wiki/skills/sources",
    ):
        (root / relative).mkdir(parents=True, exist_ok=True)
    return root


def test_inspect_graph_workspace_returns_current_structural_metadata(
    tmp_path: Path,
) -> None:
    workspace = _ready_workspace(tmp_path / "graph")

    inspected = inspect_graph_workspace(
        workspace,
        expected_graph="G_SR",
        expected_build_id="current-gsr",
    )

    assert inspected.root == workspace.resolve()
    assert inspected.build_id == "current-gsr"
    assert inspected.graph == "G_SR"
    assert inspected.skill_count == 79_141
    assert inspected.edge_count == 469_382
    assert inspected.embedding_model == "openai/bge-m3"
    assert inspected.embedding_dimension == 1024
    assert inspected.to_manifest() == {
        "build_id": "current-gsr",
        "graph": "G_SR",
        "skill_count": 79_141,
        "edge_count": 469_382,
        "embedding": {"model": "openai/bge-m3", "dimension": 1024},
    }


def test_inspect_graph_workspace_does_not_hash_large_runtime_artifacts(
    tmp_path: Path,
) -> None:
    workspace = _ready_workspace(tmp_path / "graph")
    (workspace / "graph" / "graph.json").write_bytes(b"not parsed during structural inspection")

    inspected = inspect_graph_workspace(workspace)

    assert inspected.build_id == "current-gsr"


def test_private_graph_follows_the_batch_input(tmp_path: Path) -> None:
    source = inspect_graph_workspace(_ready_workspace(tmp_path / "dataset/graphs/example"))
    graph = tmp_path / "work/graphs/example"
    content = source.root / "wiki/index.md"
    content.write_text("updated")
    expected = tree_sha256_hex(graph_inputs(source.root))
    prepare_graph(source, graph, expected)
    assert (graph / "wiki/index.md").read_text() == "updated"
    _write_json(graph / "runs/task/result.json", {"score": 1})
    prepare_graph(source, graph, expected)
    assert (graph / "runs/task/result.json").is_file()
    (graph / "wiki/index.md").write_text("changed")
    with pytest.raises(ValueError, match="Graph copy differs"):
        prepare_graph(source, graph, expected)
    assert content.read_text() == "updated"


@pytest.mark.parametrize(
    "relative",
    (
        "status.json",
        "build_request.json",
        "reports/build_summary.json",
        "graph/graph.json",
        "graph/registry.jsonl",
        "graph/contracts.jsonl",
        "graph/bm25.sqlite",
        "graph/embeddings.json",
        "graph/embeddings.npy",
        "wiki/index.md",
        "wiki/skills/cards",
        "wiki/skills/sources",
    ),
)
def test_inspect_graph_workspace_requires_runtime_artifacts(
    tmp_path: Path,
    relative: str,
) -> None:
    workspace = _ready_workspace(tmp_path / "graph")
    target = workspace / relative
    if target.is_dir():
        target.rmdir()
    else:
        target.unlink()

    with pytest.raises(GraphWorkspaceError, match="required"):
        inspect_graph_workspace(workspace)


def test_inspect_graph_workspace_rejects_nonready_status(tmp_path: Path) -> None:
    workspace = _ready_workspace(tmp_path / "graph")
    _write_json(
        workspace / "status.json",
        {"state": "building", "stage": "relations", "build_id": "current-gsr"},
    )

    with pytest.raises(GraphWorkspaceError, match="not ready"):
        inspect_graph_workspace(workspace)


def test_inspect_graph_workspace_rejects_inconsistent_build_ids(tmp_path: Path) -> None:
    workspace = _ready_workspace(tmp_path / "graph")
    _write_json(
        workspace / "reports" / "build_summary.json",
        {
            "build_id": "different",
            "skill_count": 79_141,
            "edge_count": 469_382,
            "embedding": {"model_id": "openai/bge-m3", "dimension": 1024},
        },
    )

    with pytest.raises(GraphWorkspaceError, match="build_id"):
        inspect_graph_workspace(workspace)


def test_inspect_graph_workspace_rejects_wrong_expected_graph(tmp_path: Path) -> None:
    workspace = _ready_workspace(tmp_path / "graph")

    with pytest.raises(GraphWorkspaceError, match="expected graph"):
        inspect_graph_workspace(workspace, expected_graph="G_SB")


def test_inspect_graph_workspace_rejects_symlinked_artifact(tmp_path: Path) -> None:
    workspace = _ready_workspace(tmp_path / "graph")
    artifact = workspace / "graph" / "registry.jsonl"
    external = tmp_path / "external.jsonl"
    external.write_text("{}\n", encoding="utf-8")
    artifact.unlink()
    artifact.symlink_to(external)

    with pytest.raises(GraphWorkspaceError, match="symlink"):
        inspect_graph_workspace(workspace)


def test_inspect_graph_workspace_rejects_duplicate_metadata_keys(
    tmp_path: Path,
) -> None:
    workspace = _ready_workspace(tmp_path / "graph")
    (workspace / "status.json").write_text(
        '{"state":"ready","stage":"complete","build_id":"current-gsr","build_id":"different"}\n',
        encoding="utf-8",
    )

    with pytest.raises(GraphWorkspaceError, match="duplicate key"):
        inspect_graph_workspace(workspace)

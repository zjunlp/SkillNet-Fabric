"""SkillsBench graph validation built on the shared workspace interface."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from skillfabric.graph.models import GraphDocument

from skillfabric_experiments.core.graph import GraphWorkspaceError, inspect_graph_workspace
from skillfabric_experiments.graph_build.large_scale.embedding_store import (
    BinaryEmbeddingStoreError,
    load_binary_embedding_store,
)
from skillfabric_experiments.skillsbench.corpus import CorpusManifest
from skillfabric_experiments.skillsbench.identity import validate_canonical_id

_CONTENT_HASH = re.compile(r"[0-9a-f]{64}")


class GraphValidationError(ValueError):
    """A graph input failed a SkillsBench-specific consistency check."""


@dataclass(frozen=True, slots=True)
class GraphValidation:
    build_id: str
    skill_count: int
    edge_count: int
    corpus_manifest_sha256: str
    embedding_model_id: str
    embedding_dimension: int
    workspace: Path

    def to_dict(self) -> dict[str, Any]:
        return {
            "build_id": self.build_id,
            "skill_count": self.skill_count,
            "edge_count": self.edge_count,
            "corpus_manifest_sha256": self.corpus_manifest_sha256,
            "embedding": {
                "model_id": self.embedding_model_id,
                "dimension": self.embedding_dimension,
            },
            "workspace": str(self.workspace),
        }


def validate_graph_workspace(
    workspace: str | Path,
    expected_build_id: str,
    corpus: CorpusManifest,
) -> GraphValidation:
    """Validate that a ready G_SB workspace contains the configured corpus."""

    try:
        inspected = inspect_graph_workspace(
            workspace,
            expected_graph="G_SB",
            expected_build_id=expected_build_id,
        )
    except GraphWorkspaceError as error:
        raise GraphValidationError(str(error)) from error
    if inspected.skill_count != corpus.skill_count:
        raise GraphValidationError("graph skill count does not match the corpus manifest")

    graph = _load_graph(inspected.root / "graph" / "graph.json")
    if graph.build_id != inspected.build_id:
        raise GraphValidationError("graph document build_id does not match the workspace")
    nodes = {node.id: node.content_hash for node in graph.nodes}
    if len(nodes) != len(graph.nodes):
        raise GraphValidationError("graph contains duplicate node IDs")
    if nodes != dict(corpus.nodes):
        raise GraphValidationError("graph nodes do not match the corpus manifest")
    node_ids = set(nodes)
    for edge in graph.edges:
        if edge.source not in node_ids or edge.target not in node_ids:
            raise GraphValidationError("graph edge endpoint is outside the candidate corpus")
        if any(evidence.skill not in node_ids for evidence in edge.evidence):
            raise GraphValidationError("graph evidence references an unknown skill")

    store_model, store_dimension = _embedding_identity(
        inspected.root / "graph" / "embeddings.json",
        skill_ids=node_ids,
    )
    if (store_model, store_dimension) != (
        inspected.embedding_model,
        inspected.embedding_dimension,
    ):
        raise GraphValidationError("embedding store configuration does not match the build summary")
    return GraphValidation(
        build_id=inspected.build_id,
        skill_count=len(nodes),
        edge_count=len(graph.edges),
        corpus_manifest_sha256=corpus.manifest_sha256,
        embedding_model_id=store_model,
        embedding_dimension=store_dimension,
        workspace=inspected.root,
    )


def _load_graph(path: Path) -> GraphDocument:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        graph = GraphDocument.from_dict(payload)
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        raise GraphValidationError(f"graph document is invalid: {path}") from error
    for node in graph.nodes:
        try:
            validate_canonical_id(node.id, label="graph node ID")
        except ValueError as error:
            raise GraphValidationError(str(error)) from error
        if _CONTENT_HASH.fullmatch(node.content_hash) is None:
            raise GraphValidationError("graph node content_hash is invalid")
    return graph


def _embedding_identity(path: Path, *, skill_ids: set[str]) -> tuple[str, int]:
    try:
        store = load_binary_embedding_store(path)
    except BinaryEmbeddingStoreError as error:
        raise GraphValidationError("embedding store is invalid") from error
    covered: set[str] = set()
    for row in store.rows:
        if row.skill_id not in skill_ids:
            raise GraphValidationError("embedding store references an unknown skill")
        if row.kind == "skill":
            if row.skill_id in covered:
                raise GraphValidationError("embedding store contains duplicate skill rows")
            covered.add(row.skill_id)
    if covered != skill_ids:
        raise GraphValidationError("embedding store does not cover every graph skill")
    return store.model_id, store.dimension


__all__ = ["GraphValidation", "GraphValidationError", "validate_graph_workspace"]

"""Structural and scientific validation for graph-build workspaces."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from skillfabric.graph.contracts.models import SkillContract
from skillfabric.graph.models import GraphDocument
from skillfabric.registry.models import SkillNode

from skillfabric_experiments.core.artifacts import iter_jsonl, read_json_object
from skillfabric_experiments.core.graph import GraphWorkspaceError, inspect_graph_workspace
from skillfabric_experiments.graph_build.large_scale.embedding_store import (
    BinaryEmbeddingStoreError,
    load_binary_embedding_store,
)
from skillfabric_experiments.graph_build.models import BuildProtocol, PreparedCorpus


def validate_graph_contents(
    workspace: str | Path,
    *,
    prepared: PreparedCorpus,
    build_id: str,
    protocol: BuildProtocol,
) -> dict[str, Any]:
    """Validate the current graph against its configured corpus and build settings."""

    try:
        inspected = inspect_graph_workspace(
            workspace,
            expected_graph=prepared.definition.graph.value,
            expected_build_id=build_id,
        )
    except GraphWorkspaceError as error:
        raise ValueError(str(error)) from error
    root = inspected.root

    graph_payload = read_json_object(root / "graph" / "graph.json", label="graph document")
    try:
        graph = GraphDocument.from_dict(graph_payload)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("graph document is not canonical") from error
    if graph.build_id != build_id:
        raise ValueError("graph build ID mismatch")

    expected = dict(prepared.nodes)
    actual = {node.id: node.content_hash for node in graph.nodes}
    if len(actual) != len(graph.nodes) or actual != expected:
        raise ValueError("graph nodes differ from the configured corpus")
    for edge in graph.edges:
        if edge.source not in expected or edge.target not in expected:
            raise ValueError("graph edge endpoint is outside the configured corpus")
        if any(item.skill not in expected for item in edge.evidence):
            raise ValueError("graph edge evidence is outside the configured corpus")

    registry: dict[str, SkillNode] = {}
    for payload in iter_jsonl(root / "graph" / "registry.jsonl", label="graph registry"):
        node = SkillNode.from_dict(payload)
        if node.id in registry:
            raise ValueError(f"duplicate registry Skill ID: {node.id}")
        registry[node.id] = node
    if {skill_id: node.content_hash for skill_id, node in registry.items()} != expected:
        raise ValueError("registry nodes differ from the configured corpus")

    contracts: dict[str, SkillContract] = {}
    for payload in iter_jsonl(root / "graph" / "contracts.jsonl", label="graph contracts"):
        contract = SkillContract.from_dict(payload)
        if contract.skill_id in contracts:
            raise ValueError(f"duplicate contract Skill ID: {contract.skill_id}")
        contracts[contract.skill_id] = contract
    if set(contracts) != set(expected):
        raise ValueError("contracts differ from the configured corpus")
    for skill_id, contract in contracts.items():
        if contract.content_hash != expected[skill_id]:
            raise ValueError("contract content hash differs from the configured corpus")

    relation_count = 0
    for payload in iter_jsonl(
        root / "graph" / "relation_decisions.jsonl",
        label="relation decisions",
    ):
        relation_count += 1
        candidate = payload.get("candidate")
        if not isinstance(candidate, dict):
            raise ValueError("relation decision candidate is invalid")
        endpoints = {candidate.get("skill_a"), candidate.get("skill_b")}
        if not endpoints or not endpoints.issubset(expected):
            raise ValueError("relation candidate endpoint is outside the configured corpus")

    _regular_file(root, "reports/candidate_scale.json")
    _regular_file(root, "reports/resource_usage.jsonl")
    try:
        embeddings = load_binary_embedding_store(
            root / "graph" / "embeddings.json",
            expected_model_id=protocol.embedding_model,
            expected_dimension=protocol.embedding_dimension,
        )
    except BinaryEmbeddingStoreError as error:
        raise ValueError(f"embedding store configuration is invalid: {error}") from error
    if any(row.skill_id not in expected for row in embeddings.rows):
        raise ValueError("embedding metadata is outside the configured corpus")
    routed_skills = [row.skill_id for row in embeddings.rows if row.kind == "skill"]
    if len(routed_skills) != len(set(routed_skills)) or set(routed_skills) != set(expected):
        raise ValueError("embedding skill vectors differ from the configured corpus")

    summary = read_json_object(root / "reports" / "build_summary.json", label="build summary")
    if summary.get("build_id") != build_id or summary.get("skill_count") != len(expected):
        raise ValueError("build summary identity mismatch")
    expected_corpus = {
        "corpus_id": prepared.definition.corpus_id,
        "skill_count": prepared.definition.skill_count,
        "included_layers": list(prepared.definition.included_layers),
        "excluded_layers": list(prepared.definition.excluded_layers),
        "nodes_sha256": prepared.nodes_sha256,
        "manifest_sha256": prepared.manifest_sha256,
    }
    if summary.get("corpus") != expected_corpus:
        raise ValueError("build summary corpus configuration mismatch")
    if summary.get("builder") != protocol.builder_dict():
        raise ValueError("build summary builder configuration mismatch")
    if {
        key: summary.get("embedding", {}).get(key) for key in protocol.embedding_dict()
    } != protocol.embedding_dict():
        raise ValueError("build summary embedding configuration mismatch")
    return {
        "build_id": build_id,
        "node_count": len(expected),
        "edge_count": len(graph.edges),
        "contract_count": len(contracts),
        "relation_decision_count": relation_count,
        "corpus_manifest_sha256": prepared.manifest_sha256,
    }


def _regular_file(root: Path, relative: str) -> Path:
    path = root
    for part in Path(relative).parts:
        if part in {"", ".", ".."}:
            raise ValueError(f"invalid graph artifact path: {relative}")
        path /= part
        if path.is_symlink():
            raise ValueError(f"graph artifact path may not contain symlink: {path}")
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError as error:
        raise ValueError(f"graph artifact path escapes workspace: {relative}") from error
    if not path.is_file():
        raise FileNotFoundError(f"required graph artifact is missing: {relative}")
    return path


__all__ = ["validate_graph_contents"]

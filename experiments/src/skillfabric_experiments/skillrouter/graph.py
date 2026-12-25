"""Read-only validation for a canonical SkillFabric graph workspace."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from skillfabric.graph.contracts.models import SkillContract
from skillfabric.graph.models import GraphDocument
from skillfabric.registry.models import SkillNode
from skillfabric.storage import Workspace
from skillfabric.wiki.pages import slug

from skillfabric_experiments.graph_build.large_scale.embedding_store import (
    BinaryEmbeddingStoreError,
    load_binary_embedding_store,
)
from skillfabric_experiments.skillrouter.data import canonical_json_sha256, strict_json_loads
from skillfabric_experiments.skillrouter.identity import IdentityMap

_REQUIRED_FILES = (
    "status.json",
    "graph/graph.json",
    "graph/registry.jsonl",
    "graph/contracts.jsonl",
    "graph/relation_decisions.jsonl",
    "graph/bm25.sqlite",
    "graph/embeddings.json",
    "graph/embeddings.npy",
    "reports/build_summary.json",
    "wiki/index.md",
)
_REQUIRED_DIRECTORIES = (
    "graph",
    "reports",
    "wiki",
    "wiki/skills",
    "wiki/skills/cards",
    "wiki/skills/sources",
)
_RELATION_FIELDS = {
    "candidate",
    "relation",
    "source_skill",
    "target_skill",
    "confidence",
    "reason",
    "evidence",
}
_CANDIDATE_FIELDS = {"skill_a", "skill_b", "hits"}
_HIT_FIELDS = {
    "channel",
    "query_skill",
    "matched_skill",
    "rank",
    "query_field",
    "matched_field",
    "evidence",
}
_EVIDENCE_FIELDS = {"skill", "line", "text"}
_RELATIONS = {"depend_on", "compose_with", "similar_to", "none"}
_CHANNELS = {"handoff", "explicit_reference", "similarity", "lexical"}
_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True, slots=True)
class GraphExpectations:
    """Optional experiment-specific constraints for one graph workspace."""

    expected_skill_count: int | None = None
    embedding_model: str | None = None
    embedding_dimension: int | None = None

    def __post_init__(self) -> None:
        if self.expected_skill_count is not None and (
            type(self.expected_skill_count) is not int or self.expected_skill_count < 0
        ):
            raise ValueError("expected_skill_count must be null or a non-negative integer")
        if self.embedding_model is not None and (
            not isinstance(self.embedding_model, str) or not self.embedding_model.strip()
        ):
            raise ValueError("embedding_model must be null or a non-empty string")
        if self.embedding_dimension is not None and (
            type(self.embedding_dimension) is not int or self.embedding_dimension < 1
        ):
            raise ValueError("embedding_dimension must be null or a positive integer")


DEFAULT_GRAPH_EXPECTATIONS = GraphExpectations()


@dataclass(frozen=True, slots=True)
class GraphValidationReport:
    """Deterministic, JSON-serializable validation report for a graph workspace."""

    build_id: str
    node_count: int
    edge_count: int
    contract_count: int
    relation_decision_count: int
    embedding_record_count: int
    wiki_page_count: int
    wiki_skill_card_count: int
    wiki_source_page_count: int
    builder_model: str
    builder_provider_model: str
    builder_reasoning_effort: str
    embedding_model: str
    embedding_dimension: int
    identity_snapshot_sha256: str
    workspace_sha256: str
    artifact_sha256: tuple[tuple[str, str], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "build_id": self.build_id,
            "node_count": self.node_count,
            "edge_count": self.edge_count,
            "contract_count": self.contract_count,
            "relation_decision_count": self.relation_decision_count,
            "embedding_record_count": self.embedding_record_count,
            "wiki_page_count": self.wiki_page_count,
            "wiki_skill_card_count": self.wiki_skill_card_count,
            "wiki_source_page_count": self.wiki_source_page_count,
            "builder": {
                "model": self.builder_model,
                "provider_model": self.builder_provider_model,
                "reasoning_effort": self.builder_reasoning_effort,
            },
            "embedding": {
                "model_id": self.embedding_model,
                "dimension": self.embedding_dimension,
            },
            "integrity": {
                "workspace_sha256": self.workspace_sha256,
                "identity_snapshot_sha256": self.identity_snapshot_sha256,
                "artifacts": [
                    {"path": path, "sha256": digest} for path, digest in self.artifact_sha256
                ],
            },
        }


def validate_graph_workspace(
    workspace: str | Path,
    identity_map: IdentityMap,
    *,
    expectations: GraphExpectations = DEFAULT_GRAPH_EXPECTATIONS,
) -> GraphValidationReport:
    """Validate routing artifacts against the identity map and graph expectations."""

    root = _workspace_root(workspace)
    if not isinstance(identity_map, IdentityMap):
        raise ValueError("identity_map must be a validated IdentityMap")
    if not isinstance(expectations, GraphExpectations):
        raise ValueError("expectations must be GraphExpectations")
    expected_nodes = dict(identity_map.content_hash_by_graph_id)
    expected_ids = set(expected_nodes)
    if (
        expectations.expected_skill_count is not None
        and len(expected_ids) != expectations.expected_skill_count
    ):
        raise ValueError(
            "identity map skill count does not match expected_skill_count: "
            f"{len(expected_ids)} != {expectations.expected_skill_count}"
        )

    for relative in _REQUIRED_DIRECTORIES:
        _require_directory(root, relative)
    for relative in _REQUIRED_FILES:
        _require_file(root, relative)

    artifacts: dict[str, str] = {}
    status = _load_json_object(root, "status.json", artifacts)
    if set(status) != {"state", "stage", "build_id"}:
        raise ValueError("status.json must use the canonical fields")
    if status["state"] != "ready" or status["stage"] != "complete":
        raise ValueError("graph workspace must be ready at the complete stage")
    build_id = _trimmed_text(status["build_id"], "status build_id")

    graph_payload = _load_json_object(root, "graph/graph.json", artifacts)
    try:
        graph = GraphDocument.from_dict(graph_payload)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("graph/graph.json is not a canonical GraphDocument") from exc
    if graph.build_id != build_id:
        raise ValueError("graph build_id does not match status.json")
    if (
        expectations.expected_skill_count is not None
        and len(graph.nodes) != expectations.expected_skill_count
    ):
        raise ValueError("graph node count does not match expected_skill_count")
    graph_nodes = {node.id: node.content_hash for node in graph.nodes}
    if graph_nodes != expected_nodes or len(graph_nodes) != len(graph.nodes):
        raise ValueError("graph node ID/content_hash manifest does not match identity map")
    for edge in graph.edges:
        if edge.source not in expected_ids or edge.target not in expected_ids:
            raise ValueError("graph edge endpoint is outside the identity map")
        if any(item.skill not in expected_ids for item in edge.evidence):
            raise ValueError("graph edge evidence skill is outside the identity map")

    registry_rows = _load_jsonl(root, "graph/registry.jsonl", artifacts)
    registry: dict[str, SkillNode] = {}
    for index, row in enumerate(registry_rows):
        try:
            node = SkillNode.from_dict(row)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"registry record {index} is not a canonical SkillNode") from exc
        if node.id in registry:
            raise ValueError(f"duplicate registry skill ID: {node.id}")
        registry[node.id] = node
    registry_nodes = {skill_id: node.content_hash for skill_id, node in registry.items()}
    if registry_nodes != expected_nodes:
        raise ValueError("registry ID/content_hash manifest does not match identity map")

    contract_rows = _load_jsonl(root, "graph/contracts.jsonl", artifacts)
    contracts: dict[str, SkillContract] = {}
    for index, row in enumerate(contract_rows):
        try:
            contract = SkillContract.from_dict(row)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"contract record {index} is not canonical") from exc
        if contract.skill_id in contracts:
            raise ValueError(f"duplicate contract skill ID: {contract.skill_id}")
        contracts[contract.skill_id] = contract
        if contract.skill_id not in expected_ids:
            raise ValueError("contract skill ID is outside the identity map")
        if contract.content_hash != expected_nodes[contract.skill_id]:
            raise ValueError("contract content_hash does not match identity map")
        _validate_contract_evidence(contract, expected_ids)
    if set(contracts) != expected_ids:
        raise ValueError("contracts must cover every identity skill exactly once")

    relation_rows = _load_jsonl(root, "graph/relation_decisions.jsonl", artifacts)
    accepted_relations = _validate_relation_decisions(relation_rows, expected_ids)
    graph_relations = {(edge.source, edge.target, edge.type) for edge in graph.edges}
    if len(graph_relations) != len(graph.edges):
        raise ValueError("graph contains duplicate semantic edges")
    if accepted_relations != graph_relations:
        raise ValueError("relation decisions do not project exactly to graph edges")

    bm25_path = root / "graph" / "bm25.sqlite"
    _validate_bm25(bm25_path, expected_ids)
    artifacts["graph/bm25.sqlite"] = _file_sha256(bm25_path)

    embedding_path = root / "graph" / "embeddings.json"
    (
        embedding_count,
        embedding_model,
        embedding_dimension,
        embedding_digest,
        embedding_matrix_digest,
    ) = _validate_embeddings_file(
        embedding_path,
        root / "graph" / "embeddings.npy",
        expected_ids,
        expected_model=expectations.embedding_model,
        expected_dimension=expectations.embedding_dimension,
    )
    artifacts["graph/embeddings.json"] = embedding_digest
    artifacts["graph/embeddings.npy"] = embedding_matrix_digest

    summary = _load_json_object(root, "reports/build_summary.json", artifacts)
    builder = _validate_summary(
        summary,
        build_id=build_id,
        skill_count=len(expected_ids),
        edge_count=len(graph.edges),
        relation_count=len(relation_rows),
        embedding_count=embedding_count,
        embedding_model=embedding_model,
        embedding_dimension=embedding_dimension,
    )

    wiki_counts, wiki_digest = _validate_wiki(root, graph)
    artifacts["wiki"] = wiki_digest
    artifact_items = tuple(sorted(artifacts.items()))
    workspace_sha256 = canonical_json_sha256(
        {
            "build_id": build_id,
            "identity_snapshot_sha256": identity_map.report.snapshot_sha256,
            "artifacts": [{"path": path, "sha256": digest} for path, digest in artifact_items],
        }
    )
    return GraphValidationReport(
        build_id=build_id,
        node_count=len(graph.nodes),
        edge_count=len(graph.edges),
        contract_count=len(contracts),
        relation_decision_count=len(relation_rows),
        embedding_record_count=embedding_count,
        wiki_page_count=sum(wiki_counts),
        wiki_skill_card_count=wiki_counts[0],
        wiki_source_page_count=wiki_counts[1],
        builder_model=builder["model"],
        builder_provider_model=builder["provider_model"],
        builder_reasoning_effort=builder["reasoning_effort"],
        embedding_model=embedding_model,
        embedding_dimension=embedding_dimension,
        identity_snapshot_sha256=identity_map.report.snapshot_sha256,
        workspace_sha256=workspace_sha256,
        artifact_sha256=artifact_items,
    )


def _workspace_root(workspace: str | Path) -> Path:
    try:
        root = Path(workspace).expanduser()
    except TypeError as exc:
        raise ValueError("workspace must be a path") from exc
    if root.is_symlink():
        raise ValueError(f"graph workspace may not be a symlink: {root}")
    if not root.exists():
        raise FileNotFoundError(f"graph workspace does not exist: {root}")
    if not root.is_dir():
        raise ValueError(f"graph workspace must be a directory: {root}")
    return root


def _reject_symlink_components(root: Path, relative: str) -> Path:
    cursor = root
    for part in Path(relative).parts:
        cursor /= part
        if cursor.is_symlink():
            raise ValueError(f"graph artifact may not be a symlink: {cursor}")
    return cursor


def _require_directory(root: Path, relative: str) -> Path:
    path = _reject_symlink_components(root, relative)
    if not path.exists():
        raise FileNotFoundError(f"required graph directory is missing: {path}")
    if not path.is_dir():
        raise ValueError(f"required graph directory is not a directory: {path}")
    return path


def _require_file(root: Path, relative: str) -> Path:
    path = _reject_symlink_components(root, relative)
    if not path.exists():
        raise FileNotFoundError(f"required graph artifact is missing: {path}")
    if not path.is_file():
        raise ValueError(f"required graph artifact is not a regular file: {path}")
    return path


def _read_bytes(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as exc:
        raise ValueError(f"cannot read graph artifact: {path}") from exc


def _load_json_object(
    root: Path,
    relative: str,
    artifacts: dict[str, str],
) -> dict[str, Any]:
    path = root / relative
    content = _read_bytes(path)
    artifacts[relative] = hashlib.sha256(content).hexdigest()
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"graph artifact is not UTF-8: {path}") from exc
    payload = strict_json_loads(text, label=str(path))
    _require_json_safe(payload, str(path))
    if not isinstance(payload, dict):
        raise ValueError(f"graph artifact must contain a JSON object: {path}")
    return payload


def _load_jsonl(
    root: Path,
    relative: str,
    artifacts: dict[str, str],
) -> list[dict[str, Any]]:
    path = root / relative
    content = _read_bytes(path)
    artifacts[relative] = hashlib.sha256(content).hexdigest()
    rows: list[dict[str, Any]] = []
    for line_number, raw_line in enumerate(content.splitlines(), start=1):
        if not raw_line.strip():
            raise ValueError(f"blank JSONL record in {path}:{line_number}")
        try:
            line = raw_line.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"graph JSONL is not UTF-8: {path}:{line_number}") from exc
        payload = strict_json_loads(line, label=f"{path}:{line_number}")
        _require_json_safe(payload, f"{path}:{line_number}")
        if not isinstance(payload, dict):
            raise ValueError(f"graph JSONL record must be an object: {path}:{line_number}")
        rows.append(payload)
    return rows


def _require_json_safe(payload: Any, label: str) -> None:
    try:
        json.dumps(payload, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"non-finite or non-JSON value in {label}") from exc


def _validate_contract_evidence(contract: SkillContract, skill_ids: set[str]) -> None:
    evidence = [*contract.evidence]
    for field in (*contract.requires, *contract.produces, *contract.tools):
        evidence.extend(field.evidence)
    if any(item.skill not in skill_ids for item in evidence):
        raise ValueError("contract evidence skill is outside the identity map")


def _validate_relation_decisions(
    rows: list[dict[str, Any]],
    skill_ids: set[str],
) -> set[tuple[str, str, str]]:
    seen_pairs: set[tuple[str, str]] = set()
    accepted: set[tuple[str, str, str]] = set()
    for index, row in enumerate(rows):
        label = f"relation decision {index}"
        _exact_fields(row, _RELATION_FIELDS, label)
        candidate = row["candidate"]
        if not isinstance(candidate, dict):
            raise ValueError(f"{label} candidate must be an object")
        _exact_fields(candidate, _CANDIDATE_FIELDS, f"{label} candidate")
        skill_a = _trimmed_text(candidate["skill_a"], f"{label} candidate skill_a")
        skill_b = _trimmed_text(candidate["skill_b"], f"{label} candidate skill_b")
        if skill_a not in skill_ids or skill_b not in skill_ids:
            raise ValueError(f"{label} candidate endpoint is outside the graph")
        if skill_a >= skill_b:
            raise ValueError(f"{label} candidate endpoints must use canonical order")
        pair = (skill_a, skill_b)
        if pair in seen_pairs:
            raise ValueError(f"duplicate relation decision candidate: {pair}")
        seen_pairs.add(pair)
        hits = candidate["hits"]
        if not isinstance(hits, list) or not hits:
            raise ValueError(f"{label} candidate hits must be a non-empty list")
        for hit_index, hit in enumerate(hits):
            hit_label = f"{label} hit {hit_index}"
            if not isinstance(hit, dict):
                raise ValueError(f"{hit_label} must be an object")
            _exact_fields(hit, _HIT_FIELDS, hit_label)
            if hit["channel"] not in _CHANNELS:
                raise ValueError(f"{hit_label} has an invalid relation channel")
            for field_name in ("query_skill", "matched_skill"):
                endpoint = _trimmed_text(hit[field_name], f"{hit_label} {field_name}")
                if endpoint not in skill_ids:
                    raise ValueError(f"{hit_label} endpoint is outside the graph")
            if type(hit["rank"]) is not int or hit["rank"] < 1:
                raise ValueError(f"{hit_label} rank must be a positive integer")
            for field_name in ("query_field", "matched_field"):
                if not isinstance(hit[field_name], str):
                    raise ValueError(f"{hit_label} {field_name} must be a string")
            _validate_evidence(hit["evidence"], skill_ids, hit_label)
        relation = row["relation"]
        if relation not in _RELATIONS:
            raise ValueError(f"{label} has an invalid relation")
        source = _trimmed_text(row["source_skill"], f"{label} source_skill")
        target = _trimmed_text(row["target_skill"], f"{label} target_skill")
        if source not in skill_ids or target not in skill_ids:
            raise ValueError(f"{label} endpoint is outside the graph")
        if {source, target} != {skill_a, skill_b}:
            raise ValueError(f"{label} endpoints do not match its candidate")
        _confidence(row["confidence"], label)
        _trimmed_text(row["reason"], f"{label} reason")
        _validate_evidence(row["evidence"], skill_ids, label)
        if relation != "none":
            edge_key = (source, target, relation)
            if edge_key in accepted:
                raise ValueError(f"duplicate accepted relation: {edge_key}")
            accepted.add(edge_key)
    return accepted


def _validate_evidence(value: Any, skill_ids: set[str], label: str) -> None:
    if not isinstance(value, list):
        raise ValueError(f"{label} evidence must be a list")
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            raise ValueError(f"{label} evidence {index} must be an object")
        _exact_fields(item, _EVIDENCE_FIELDS, f"{label} evidence {index}")
        skill_id = _trimmed_text(item["skill"], f"{label} evidence skill")
        if skill_id not in skill_ids:
            raise ValueError(f"{label} relation evidence skill is outside the graph")
        if type(item["line"]) is not int or item["line"] < 1:
            raise ValueError(f"{label} evidence line must be a positive integer")
        _trimmed_text(item["text"], f"{label} evidence text", strip=False)


def _validate_bm25(path: Path, skill_ids: set[str]) -> None:
    uri = f"{path.absolute().as_uri()}?mode=ro&immutable=1"
    try:
        with sqlite3.connect(uri, uri=True) as connection:
            connection.execute("PRAGMA query_only=ON")
            table = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'skills_fts'"
            ).fetchone()
            if table is None:
                raise ValueError("BM25 index is missing skills_fts")
            count, distinct_count = connection.execute(
                "SELECT COUNT(*), COUNT(DISTINCT skill_id) FROM skills_fts"
            ).fetchone()
            indexed_ids = {row[0] for row in connection.execute("SELECT skill_id FROM skills_fts")}
    except sqlite3.Error as exc:
        raise ValueError("BM25 index is not a readable canonical SQLite database") from exc
    if count != len(skill_ids) or distinct_count != len(skill_ids) or indexed_ids != skill_ids:
        raise ValueError("BM25 skill IDs do not exactly cover the identity map")


def _validate_embeddings_file(
    path: Path,
    matrix_path: Path,
    skill_ids: set[str],
    *,
    expected_model: str | None,
    expected_dimension: int | None,
) -> tuple[int, str, int, str, str]:
    try:
        store = load_binary_embedding_store(
            path,
            expected_model_id=expected_model,
            expected_dimension=expected_dimension,
        )
    except BinaryEmbeddingStoreError as exc:
        raise ValueError(f"binary embedding store is invalid: {exc}") from exc
    if store.matrix_path != matrix_path:
        raise ValueError("binary embedding matrix path is not canonical")
    skill_embeddings: set[str] = set()
    for row in store.rows:
        if row.skill_id not in skill_ids:
            raise ValueError("binary embedding metadata skill_id is outside the graph")
        if _SHA256.fullmatch(row.text_hash) is None:
            raise ValueError("binary embedding metadata text_hash is invalid")
        if row.kind == "skill":
            if row.skill_id in skill_embeddings:
                raise ValueError("duplicate skill embedding in binary metadata")
            skill_embeddings.add(row.skill_id)
    if skill_embeddings != skill_ids:
        raise ValueError("skill embeddings must cover every graph skill exactly once")
    return (
        len(store.rows),
        store.model_id,
        store.dimension,
        _file_sha256(path),
        _file_sha256(matrix_path),
    )


def _validate_summary(
    summary: dict[str, Any],
    *,
    build_id: str,
    skill_count: int,
    edge_count: int,
    relation_count: int,
    embedding_count: int,
    embedding_model: str,
    embedding_dimension: int,
) -> dict[str, str]:
    if summary.get("build_id") != build_id:
        raise ValueError("build summary build_id does not match status.json")
    if type(summary.get("skill_count")) is not int or summary["skill_count"] != skill_count:
        raise ValueError("build summary skill_count does not match identity map")
    builder = summary.get("builder")
    if not isinstance(builder, dict) or set(builder) != {
        "model",
        "provider_model",
        "reasoning_effort",
    }:
        raise ValueError("build summary builder must use the canonical fields")
    for field_name, value in builder.items():
        _trimmed_text(value, f"build summary builder {field_name}")
    embedding = summary.get("embedding")
    if (
        not isinstance(embedding, dict)
        or embedding.get("model_id") != embedding_model
        or embedding.get("dimension") != embedding_dimension
    ):
        raise ValueError("build summary embedding configuration does not match its artifact")
    optional_counts = {
        "edge_count": edge_count,
        "candidate_pair_count": relation_count,
    }
    for field_name, expected in optional_counts.items():
        if field_name in summary and summary[field_name] != expected:
            raise ValueError(f"build summary {field_name} does not match its artifact")
    if (
        "embedded_record_count" in embedding
        and embedding["embedded_record_count"] != embedding_count
    ):
        raise ValueError("build summary embedded_record_count does not match embeddings.json")
    return {
        "model": builder["model"],
        "provider_model": builder["provider_model"],
        "reasoning_effort": builder["reasoning_effort"],
    }


def _validate_wiki(root: Path, graph: GraphDocument) -> tuple[tuple[int, int, int], str]:
    workspace = Workspace(root)
    cards = workspace.wiki_skill_cards_dir
    sources = workspace.wiki_skill_sources_dir
    expected_skill_pages = {f"{slug(node.id)}.md" for node in graph.nodes}
    if len(expected_skill_pages) != len(graph.nodes):
        raise ValueError("wiki slug collision among graph skill IDs")
    actual_cards = _directory_file_names(cards, "wiki skill cards")
    actual_sources = _directory_file_names(sources, "wiki skill sources")
    if actual_cards != expected_skill_pages:
        raise ValueError("wiki skill card filenames do not exactly match graph skill slugs")
    if actual_sources != expected_skill_pages:
        raise ValueError("wiki skill source filenames do not exactly match graph skill slugs")
    wiki_files = [
        workspace.wiki_dir / "index.md",
        *(cards / name for name in sorted(actual_cards)),
        *(sources / name for name in sorted(actual_sources)),
    ]
    digest = hashlib.sha256()
    for path in wiki_files:
        if path.is_symlink():
            raise ValueError(f"wiki artifact may not be a symlink: {path}")
        relative = path.relative_to(workspace.wiki_dir).as_posix().encode("utf-8")
        content = _read_bytes(path)
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return (
        len(actual_cards),
        len(actual_sources),
        1,
    ), digest.hexdigest()


def _directory_file_names(path: Path, label: str) -> set[str]:
    names: set[str] = set()
    try:
        entries = tuple(path.iterdir())
    except OSError as exc:
        raise ValueError(f"cannot read {label} directory: {path}") from exc
    for entry in entries:
        if entry.is_symlink():
            raise ValueError(f"{label} may not contain symlinks: {entry}")
        if not entry.is_file():
            raise ValueError(f"{label} may contain only regular files: {entry}")
        names.add(entry.name)
    return names


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise ValueError(f"cannot hash graph artifact: {path}") from exc
    return digest.hexdigest()


def _exact_fields(payload: dict[str, Any], expected: set[str], label: str) -> None:
    if set(payload) != expected:
        raise ValueError(f"{label} must use canonical fields")


def _trimmed_text(value: Any, label: str, *, strip: bool = True) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    if strip and value != value.strip():
        raise ValueError(f"{label} must be trimmed")
    return value.strip() if strip else value


def _confidence(value: Any, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0 <= value <= 1
    ):
        raise ValueError(f"{label} confidence must be finite and between zero and one")
    return float(value)


__all__ = [
    "DEFAULT_GRAPH_EXPECTATIONS",
    "GraphExpectations",
    "GraphValidationReport",
    "validate_graph_workspace",
]

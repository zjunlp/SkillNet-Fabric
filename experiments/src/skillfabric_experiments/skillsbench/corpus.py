"""SkillsBench candidate-corpus manifest loading."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from skillfabric_experiments.core.artifacts import (
    bytes_sha256,
    canonical_json_sha256,
    is_sha256_digest,
    iter_jsonl,
    read_json_object,
)
from skillfabric_experiments.skillsbench.config import DATASET_ID
from skillfabric_experiments.skillsbench.identity import validate_canonical_id

_CONTENT_HASH = re.compile(r"[0-9a-f]{64}")
_MANIFEST_FIELDS = {
    "schema_version",
    "corpus_id",
    "skill_count",
    "included_layers",
    "excluded_layers",
    "nodes",
}
_EXTERNAL_NODES_FIELDS = {"format", "path", "records", "sha256"}
_NODE_RECORD_FIELDS = {"id", "content_hash"}


@dataclass(frozen=True, slots=True)
class CorpusManifest:
    """Resolved candidate skills and the compact identity of their manifest."""

    corpus_id: str
    skill_count: int
    included_layers: tuple[str, ...]
    excluded_layers: tuple[str, ...]
    nodes: Mapping[str, str]
    nodes_sha256: str
    manifest_sha256: str


ManifestSource = str | Path | Mapping[str, Any] | CorpusManifest


def load_corpus_manifest(source: ManifestSource) -> CorpusManifest:
    """Load a candidate-corpus manifest with inline or external JSONL nodes."""

    payload, base_dir = _load_manifest_payload(source)
    if set(payload) != _MANIFEST_FIELDS:
        raise ValueError("corpus manifest must use the canonical fields")
    if payload["schema_version"] != 1 or isinstance(payload["schema_version"], bool):
        raise ValueError("corpus manifest schema_version must be 1")
    corpus_id = _require_text(payload["corpus_id"], "corpus_id")
    if corpus_id != DATASET_ID:
        raise ValueError(f"corpus manifest corpus_id must be {DATASET_ID}")
    skill_count = _require_positive_integer(payload["skill_count"], "skill_count")
    included_layers = _string_tuple(payload["included_layers"], "included_layers")
    excluded_layers = _string_tuple(payload["excluded_layers"], "excluded_layers")
    if set(included_layers).intersection(excluded_layers):
        raise ValueError("included_layers and excluded_layers must be disjoint")

    raw_nodes = payload["nodes"]
    if isinstance(raw_nodes, Mapping) and set(raw_nodes) == _EXTERNAL_NODES_FIELDS:
        nodes = _load_external_nodes(
            raw_nodes,
            base_dir=base_dir,
            expected_records=skill_count,
        )
    elif isinstance(raw_nodes, Mapping):
        nodes = _load_node_mapping(raw_nodes)
    elif isinstance(raw_nodes, list):
        nodes = _load_node_records(raw_nodes, label="inline nodes")
    else:
        raise ValueError("corpus nodes must be a mapping, list, or JSONL descriptor")
    if len(nodes) != skill_count:
        raise ValueError(f"corpus manifest contains {len(nodes)} nodes, expected {skill_count}")

    ordered_nodes = dict(sorted(nodes.items()))
    nodes_sha256 = _nodes_sha256(ordered_nodes)
    manifest_sha256 = canonical_json_sha256(
        {
            "schema_version": 1,
            "corpus_id": corpus_id,
            "skill_count": skill_count,
            "included_layers": list(included_layers),
            "excluded_layers": list(excluded_layers),
            "nodes_sha256": nodes_sha256,
        }
    )
    return CorpusManifest(
        corpus_id=corpus_id,
        skill_count=skill_count,
        included_layers=included_layers,
        excluded_layers=excluded_layers,
        nodes=MappingProxyType(ordered_nodes),
        nodes_sha256=nodes_sha256,
        manifest_sha256=manifest_sha256,
    )


def _load_manifest_payload(source: ManifestSource) -> tuple[dict[str, Any], Path]:
    if isinstance(source, CorpusManifest):
        return (
            {
                "schema_version": 1,
                "corpus_id": source.corpus_id,
                "skill_count": source.skill_count,
                "included_layers": list(source.included_layers),
                "excluded_layers": list(source.excluded_layers),
                "nodes": dict(source.nodes),
            },
            Path.cwd(),
        )
    if isinstance(source, (str, Path)):
        path = Path(source).expanduser()
        if path.is_symlink():
            raise ValueError("corpus manifest may not be a symlink")
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError(f"cannot read corpus manifest: {path}") from error
        if not isinstance(payload, dict):
            raise ValueError("corpus manifest must be a JSON object")
        return payload, path.resolve().parent
    if isinstance(source, Mapping):
        return dict(source), Path.cwd()
    raise ValueError("corpus manifest must be a path or mapping")


def _load_external_nodes(
    descriptor: Mapping[str, Any],
    *,
    base_dir: Path,
    expected_records: int,
) -> dict[str, str]:
    if descriptor["format"] != "jsonl":
        raise ValueError("external corpus nodes format must be jsonl")
    relative = descriptor["path"]
    if (
        not isinstance(relative, str)
        or not relative
        or Path(relative).is_absolute()
        or ".." in Path(relative).parts
    ):
        raise ValueError("external corpus nodes path must be a safe relative path")
    records = _require_positive_integer(descriptor["records"], "nodes.records")
    if records != expected_records:
        raise ValueError("external corpus node count does not match skill_count")
    expected_digest = descriptor["sha256"]
    if not is_sha256_digest(expected_digest):
        raise ValueError("external corpus nodes sha256 must be a sha256 digest")

    path = base_dir / relative
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"external corpus nodes file is missing: {path}")
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise ValueError(f"cannot read external corpus nodes: {path}") from error
    actual_digest = bytes_sha256(raw)
    if actual_digest != expected_digest:
        raise ValueError("external corpus nodes sha256 does not match")
    try:
        lines = raw.decode("utf-8").splitlines()
    except UnicodeDecodeError as error:
        raise ValueError("external corpus nodes must be UTF-8") from error
    records_payload: list[Any] = []
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            raise ValueError(f"external corpus nodes line {line_number} is empty")
        try:
            records_payload.append(json.loads(line))
        except json.JSONDecodeError as error:
            raise ValueError(f"external corpus nodes line {line_number} is invalid JSON") from error
    if len(records_payload) != records:
        raise ValueError("external corpus nodes record count does not match")
    return _load_node_records(records_payload, label="external nodes")


def _load_node_mapping(raw_nodes: Mapping[str, Any]) -> dict[str, str]:
    nodes: dict[str, str] = {}
    for canonical_id, content_hash in raw_nodes.items():
        _add_node(nodes, canonical_id, content_hash, label="nodes")
    return nodes


def _load_node_records(raw_records: list[Any], *, label: str) -> dict[str, str]:
    nodes: dict[str, str] = {}
    for index, record in enumerate(raw_records):
        if not isinstance(record, dict) or set(record) != _NODE_RECORD_FIELDS:
            raise ValueError(f"{label}[{index}] must contain id and content_hash")
        _add_node(
            nodes,
            record["id"],
            record["content_hash"],
            label=f"{label}[{index}]",
        )
    return nodes


def _add_node(
    nodes: dict[str, str],
    canonical_id: Any,
    content_hash: Any,
    *,
    label: str,
) -> None:
    validate_canonical_id(canonical_id, label=f"{label}.id")
    if not isinstance(content_hash, str) or _CONTENT_HASH.fullmatch(content_hash) is None:
        raise ValueError(f"{label}.content_hash must be 64 lowercase hexadecimal characters")
    if canonical_id in nodes:
        raise ValueError(f"{label} contains duplicate node ID: {canonical_id}")
    nodes[canonical_id] = content_hash


def _require_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{label} must be a non-empty trimmed string")
    return value


def _require_positive_integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _string_tuple(value: Any, label: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be a list")
    result = tuple(_require_text(item, f"{label} item") for item in value)
    if len(set(result)) != len(result):
        raise ValueError(f"{label} must not contain duplicates")
    return result


def _nodes_sha256(nodes: Mapping[str, str]) -> str:
    return canonical_json_sha256(
        [
            {"id": canonical_id, "content_hash": content_hash}
            for canonical_id, content_hash in nodes.items()
        ]
    )


__all__ = ["CorpusManifest", "ManifestSource", "load_corpus_manifest"]


def release_corpus(root: Path) -> dict:
    """Reconstruct the routing corpus independently of execution package availability."""
    report = read_json_object(root / "graphs/skillsbench/reports/build_summary.json", label="graph")
    corpus = report["corpus"].copy()
    expected = corpus.pop("manifest_sha256"), corpus.pop("nodes_sha256")
    nodes = {}
    for relative, key in (
        ("skill_library/index.jsonl", "body_sha256"),
        ("skillsbench/gold/packages.jsonl", "skill_md_sha256"),
    ):
        for record in iter_jsonl(root / "data" / relative, label=relative):
            skill = record["canonical_id"]
            if skill in nodes:
                raise ValueError(f"Duplicate SkillsBench skill: {skill}")
            nodes[skill] = record[key].removeprefix("sha256:")
    payload = dict(corpus, schema_version=1, nodes=nodes)
    loaded = load_corpus_manifest(payload)
    if (loaded.manifest_sha256, loaded.nodes_sha256) != expected:
        raise ValueError("SkillsBench corpus differs from the graph build")
    return payload

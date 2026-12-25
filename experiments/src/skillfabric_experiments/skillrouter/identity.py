"""Fail-closed identity loading for the canonical SkillRouter corpus layers."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from skillfabric_experiments.skillrouter.config import DATA_ROOT, IDENTITY_ROOT
from skillfabric_experiments.skillrouter.data import (
    canonical_json_sha256,
    iter_hard_skills,
    strict_json_loads,
)

_INDEX_FIELDS = {
    "body_bytes",
    "body_sha256",
    "canonical_id",
    "description",
    "folder_name",
    "name",
    "name_repair",
    "skill_path",
    "source",
    "source_line",
    "source_name",
    "source_shard",
    "source_skill_id",
}
_MANIFEST_INDEX_FIELDS = {"bytes", "path", "records", "sha256"}
_LAYER_SOURCES = {
    "registry-base": frozenset({"pool", "distractor"}),
    "skillrouter-gold": frozenset({"gt"}),
}
_SHA256 = re.compile(r"[0-9a-f]{64}")
_GRAPH_ID = re.compile(r'skill:[^\s/\\.<>:"|?*]+-[0-9a-f]{16}')


@dataclass(frozen=True, slots=True)
class IdentityReport:
    """Deterministic validation report for one canonical corpus snapshot."""

    base_index_records: int
    gold_index_records: int
    index_records: int
    unique_content_hashes: int
    graph_ids: int
    source_identities: int
    hard_pool_ids: int
    complete_hard_pool_closure: bool
    base_index_sha256: str
    gold_index_sha256: str
    manifests_sha256: str
    mapping_sha256: str
    snapshot_sha256: str

    def digest_payload(self) -> dict[str, Any]:
        return {
            "base_index_records": self.base_index_records,
            "gold_index_records": self.gold_index_records,
            "index_records": self.index_records,
            "unique_content_hashes": self.unique_content_hashes,
            "graph_ids": self.graph_ids,
            "source_identities": self.source_identities,
            "hard_pool_ids": self.hard_pool_ids,
            "complete_hard_pool_closure": self.complete_hard_pool_closure,
            "base_index_sha256": self.base_index_sha256,
            "gold_index_sha256": self.gold_index_sha256,
            "manifests_sha256": self.manifests_sha256,
            "mapping_sha256": self.mapping_sha256,
        }

    def to_dict(self) -> dict[str, Any]:
        return {**self.digest_payload(), "snapshot_sha256": self.snapshot_sha256}


@dataclass(frozen=True, slots=True)
class IdentityMap:
    """A strict bijection between graph IDs and official SkillRouter IDs."""

    graph_to_source: Mapping[str, str]
    source_to_graph: Mapping[str, str]
    content_hash_by_graph_id: Mapping[str, str]
    report: IdentityReport

    def __post_init__(self) -> None:
        graph_to_source = dict(self.graph_to_source)
        source_to_graph = dict(self.source_to_graph)
        content_hashes = dict(self.content_hash_by_graph_id)
        if len(graph_to_source) != len(source_to_graph):
            raise ValueError("identity mapping is not bijective")
        if set(graph_to_source) != set(content_hashes):
            raise ValueError("identity content hashes do not cover every graph ID")
        if any(source_to_graph.get(source) != graph for graph, source in graph_to_source.items()):
            raise ValueError("identity reverse mapping is ambiguous")
        object.__setattr__(self, "graph_to_source", MappingProxyType(graph_to_source))
        object.__setattr__(self, "source_to_graph", MappingProxyType(source_to_graph))
        object.__setattr__(self, "content_hash_by_graph_id", MappingProxyType(content_hashes))

    def resolve_source(self, graph_id: str) -> str:
        try:
            return self.graph_to_source[graph_id]
        except KeyError as exc:
            raise KeyError(f"unknown graph ID: {graph_id}") from exc

    def resolve_graph(self, source_identity: str) -> str:
        try:
            return self.source_to_graph[source_identity]
        except KeyError as exc:
            raise KeyError(f"unknown source identity: {source_identity}") from exc

    source_identity_for = resolve_source
    graph_id_for = resolve_graph


@dataclass(frozen=True, slots=True)
class _IdentityIndexes:
    graph_to_source: Mapping[str, str]
    source_to_graph: Mapping[str, str]
    content_hash_by_graph_id: Mapping[str, str]
    base_index_records: int
    gold_index_records: int
    unique_content_hashes: int
    base_index_sha256: str
    gold_index_sha256: str
    manifests_sha256: str
    mapping_sha256: str


def load_identity_map(
    identity_root: str | Path = IDENTITY_ROOT,
    *,
    hard_pool_ids: Iterable[str] | None = None,
    data_root: str | Path = DATA_ROOT,
) -> IdentityMap:
    """Load the two canonical SkillRouter layer indexes as one identity map."""

    indexes = _load_identity_indexes(identity_root)
    checked_hard_ids = _load_hard_pool_ids(hard_pool_ids, data_root)
    mapped_sources = set(indexes.graph_to_source.values())
    if mapped_sources != checked_hard_ids:
        missing = sorted(checked_hard_ids - mapped_sources)
        extra = sorted(mapped_sources - checked_hard_ids)
        raise ValueError(
            "layer indexes and hard pool closure must match exactly; "
            f"unmapped={missing[:3]}, unknown={extra[:3]}"
        )

    report_payload = {
        **_index_report_payload(indexes),
        "hard_pool_ids": len(checked_hard_ids),
        "complete_hard_pool_closure": True,
    }
    report = IdentityReport(
        **report_payload,
        snapshot_sha256=canonical_json_sha256(report_payload),
    )
    return _identity_map_from_indexes(indexes, report)


def _load_identity_indexes(
    identity_root: str | Path,
) -> _IdentityIndexes:
    root = Path(identity_root).expanduser().resolve()
    content_hash_by_graph_id: dict[str, str] = {}
    graph_to_source: dict[str, str] = {}
    seen_source_ids: set[str] = set()
    unique_content_hashes: set[str] = set()
    layer_counts: dict[str, int] = {}
    layer_sha256: dict[str, str] = {}
    manifests: list[dict[str, Any]] = []

    for layer_id, allowed_sources in _LAYER_SOURCES.items():
        layer_root = root / ("skill_library" if layer_id == "registry-base" else "skillrouter/gold")
        manifest = _load_manifest(layer_root / "manifest.json", layer_id)
        index_path = layer_root / "index.jsonl"
        try:
            index_content = index_path.read_bytes()
        except OSError as exc:
            raise ValueError(f"cannot read identity index: {index_path}") from exc
        index_bytes = len(index_content)
        index_sha256 = hashlib.sha256(index_content).hexdigest()

        layer_count = 0
        for line_number, payload in _iter_jsonl(index_content, path=index_path):
            location = f"{index_path}:{line_number}"
            graph_id, source_identity, content_hash = _parse_index_record(
                payload,
                location=location,
                allowed_sources=allowed_sources,
            )
            if graph_id in content_hash_by_graph_id:
                raise ValueError(f"duplicate graph ID: {graph_id}")
            if source_identity in seen_source_ids:
                raise ValueError(f"duplicate source_skill_id: {source_identity}")
            content_hash_by_graph_id[graph_id] = content_hash
            graph_to_source[graph_id] = source_identity
            seen_source_ids.add(source_identity)
            unique_content_hashes.add(content_hash)
            layer_count += 1

        _validate_manifest_index(
            manifest,
            layer_id=layer_id,
            actual_records=layer_count,
            actual_bytes=index_bytes,
            actual_sha256=index_sha256,
        )
        layer_counts[layer_id] = layer_count
        layer_sha256[layer_id] = index_sha256
        manifests.append(manifest)

    source_to_graph = {source: graph for graph, source in graph_to_source.items()}
    if len(source_to_graph) != len(graph_to_source):
        raise ValueError("source_skill_id mapping is ambiguous")
    mapping_payload = [
        {
            "graph_id": graph_id,
            "source_identity": graph_to_source[graph_id],
            "content_hash": content_hash_by_graph_id[graph_id],
        }
        for graph_id in sorted(graph_to_source)
    ]
    return _IdentityIndexes(
        graph_to_source=MappingProxyType(graph_to_source),
        source_to_graph=MappingProxyType(source_to_graph),
        content_hash_by_graph_id=MappingProxyType(content_hash_by_graph_id),
        base_index_records=layer_counts["registry-base"],
        gold_index_records=layer_counts["skillrouter-gold"],
        unique_content_hashes=len(unique_content_hashes),
        base_index_sha256=layer_sha256["registry-base"],
        gold_index_sha256=layer_sha256["skillrouter-gold"],
        manifests_sha256=canonical_json_sha256(manifests),
        mapping_sha256=canonical_json_sha256(mapping_payload),
    )


def _identity_map_from_indexes(
    indexes: _IdentityIndexes,
    report: IdentityReport,
) -> IdentityMap:
    return IdentityMap(
        graph_to_source=indexes.graph_to_source,
        source_to_graph=indexes.source_to_graph,
        content_hash_by_graph_id=indexes.content_hash_by_graph_id,
        report=report,
    )


def _index_report_payload(indexes: _IdentityIndexes) -> dict[str, Any]:
    index_records = len(indexes.content_hash_by_graph_id)
    return {
        "base_index_records": indexes.base_index_records,
        "gold_index_records": indexes.gold_index_records,
        "index_records": index_records,
        "unique_content_hashes": indexes.unique_content_hashes,
        "graph_ids": len(indexes.graph_to_source),
        "source_identities": len(indexes.source_to_graph),
        "base_index_sha256": indexes.base_index_sha256,
        "gold_index_sha256": indexes.gold_index_sha256,
        "manifests_sha256": indexes.manifests_sha256,
        "mapping_sha256": indexes.mapping_sha256,
    }


def validate_identity(
    identity_root: str | Path = IDENTITY_ROOT,
    *,
    hard_pool_ids: Iterable[str] | None = None,
    data_root: str | Path = DATA_ROOT,
) -> IdentityReport:
    """Return the validation report for one strict identity mapping."""

    return load_identity_map(
        identity_root,
        hard_pool_ids=hard_pool_ids,
        data_root=data_root,
    ).report


validate_identities = validate_identity


def _load_manifest(path: Path, expected_layer_id: str) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"cannot read identity manifest: {path}") from exc
    payload = strict_json_loads(text, label=str(path))
    if not isinstance(payload, dict):
        raise ValueError(f"identity manifest must be an object: {path}")
    if type(payload.get("schema_version")) is not int or payload["schema_version"] != 1:
        raise ValueError(f"{path} schema_version must be integer 1")
    if payload.get("layer_id") != expected_layer_id:
        raise ValueError(f"{path} layer_id must be {expected_layer_id!r}")
    index = payload.get("index")
    if not isinstance(index, dict) or set(index) != _MANIFEST_INDEX_FIELDS:
        raise ValueError(f"{path} index must use canonical fields")
    if index["path"] != "index.jsonl":
        raise ValueError(f"{path} index.path must be 'index.jsonl'")
    _require_nonnegative_integer(index["records"], f"{path} index.records")
    _require_nonnegative_integer(index["bytes"], f"{path} index.bytes")
    _require_prefixed_sha256(index["sha256"], f"{path} index.sha256")
    return payload


def _validate_manifest_index(
    manifest: Mapping[str, Any],
    *,
    layer_id: str,
    actual_records: int,
    actual_bytes: int,
    actual_sha256: str,
) -> None:
    index = manifest["index"]
    if index["records"] != actual_records:
        raise ValueError(f"{layer_id} manifest index.records does not match index.jsonl")
    if index["bytes"] != actual_bytes:
        raise ValueError(f"{layer_id} manifest index.bytes does not match index.jsonl")
    if index["sha256"] != f"sha256:{actual_sha256}":
        raise ValueError(f"{layer_id} manifest index.sha256 does not match index.jsonl")


def _parse_index_record(
    payload: Any,
    *,
    location: str,
    allowed_sources: frozenset[str],
) -> tuple[str, str, str]:
    if not isinstance(payload, dict) or set(payload) != _INDEX_FIELDS:
        raise ValueError(f"index record must use canonical fields: {location}")

    graph_id = _require_graph_id(payload["canonical_id"], f"{location} canonical_id")
    content_hash = _require_prefixed_sha256(
        payload["body_sha256"],
        f"{location} body_sha256",
    )
    _require_nonnegative_integer(payload["body_bytes"], f"{location} body_bytes")
    name = _require_text(payload["name"], f"{location} name")
    _require_string(payload["description"], f"{location} description")
    name_repair = payload["name_repair"]
    if name_repair is not None and not isinstance(name_repair, str):
        raise ValueError(f"{location} name_repair must be null or a string")
    source = _require_text(payload["source"], f"{location} source")
    if source not in allowed_sources:
        raise ValueError(f"{location} source must be one of {sorted(allowed_sources)!r}")
    _require_positive_integer(payload["source_line"], f"{location} source_line")
    _require_string(payload["source_name"], f"{location} source_name")
    _require_text(payload["source_shard"], f"{location} source_shard")
    source_identity = _require_text(
        payload["source_skill_id"],
        f"{location} source_skill_id",
    )
    expected_suffix = hashlib.sha256(
        b"skillrouter-hard\0" + source_identity.encode("utf-8")
    ).hexdigest()[:16]
    if graph_id.rsplit("-", 1)[1] != expected_suffix:
        raise ValueError(f"{location} canonical_id suffix must match source_skill_id")

    folder_name = _require_text(payload["folder_name"], f"{location} folder_name")
    expected_folder = graph_id.removeprefix("skill:")
    if folder_name != expected_folder:
        raise ValueError(f"{location} folder_name must match canonical_id")
    expected_name = expected_folder.rsplit("-", 1)[0]
    if name != expected_name:
        raise ValueError(f"{location} name must match canonical_id")
    skill_path = _require_text(payload["skill_path"], f"{location} skill_path")
    if skill_path != f"skills/{folder_name}/SKILL.md":
        raise ValueError(f"{location} skill_path must match folder_name")
    return graph_id, source_identity, content_hash


def _iter_jsonl(content: bytes, *, path: Path) -> Iterable[tuple[int, Any]]:
    for line_number, raw_line in enumerate(content.splitlines(), start=1):
        if not raw_line.strip():
            continue
        try:
            line = raw_line.decode("utf-8")
        except UnicodeError as exc:
            raise ValueError(f"cannot read identity index: {path}") from exc
        yield (
            line_number,
            strict_json_loads(
                line,
                label=f"{path}:{line_number}",
            ),
        )


def _load_hard_pool_ids(
    values: Iterable[str] | None,
    data_root: str | Path,
) -> set[str]:
    raw_ids = (
        tuple(record.skill_id for record in iter_hard_skills(data_root))
        if values is None
        else tuple(values)
    )
    checked = tuple(_require_text(value, "hard pool skill ID") for value in raw_ids)
    if len(checked) != len(set(checked)):
        raise ValueError("hard pool skill IDs must be unique")
    return set(checked)


def _require_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{label} must be a non-empty, trimmed string")
    return value


def _require_string(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string")
    return value


def _require_nonnegative_integer(value: Any, label: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return value


def _require_positive_integer(value: Any, label: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _require_prefixed_sha256(value: Any, label: str) -> str:
    text = _require_text(value, label)
    prefix = "sha256:"
    if not text.startswith(prefix) or _SHA256.fullmatch(text.removeprefix(prefix)) is None:
        raise ValueError(f"{label} must be a sha256: lowercase digest")
    return text.removeprefix(prefix)


def _require_graph_id(value: Any, label: str) -> str:
    text = _require_text(value, label)
    if any(unicodedata.category(character) in {"Cc", "Cf"} for character in text):
        raise ValueError(f"{label} must not contain Unicode control or format characters")
    if _GRAPH_ID.fullmatch(text) is None:
        raise ValueError(f"{label} must use skill:<safe-name>-<16-lowercase-hex> format")
    return text

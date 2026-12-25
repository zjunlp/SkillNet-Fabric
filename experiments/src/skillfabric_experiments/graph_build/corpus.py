"""Compose and validate canonical dual-graph corpus manifests."""

from __future__ import annotations

import hashlib
import shutil
import uuid
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import Any

from skillfabric_experiments.core.artifacts import (
    atomic_write_json,
    atomic_write_jsonl,
    canonical_json_sha256,
    file_sha256,
    iter_jsonl,
    read_json_object,
)
from skillfabric_experiments.core.corpus_schema import (
    PACKAGE_RECORD_FIELDS,
    PLACEMENT_RECORD_FIELDS,
)
from skillfabric_experiments.graph_build.models import (
    FORMAL_GRAPH_DEFINITIONS,
    BuildRecord,
    GraphDefinition,
    GraphKind,
    PreparedCorpus,
)

SOURCE_LAYERS = {
    "registry-base": "skill_library",
    "skillrouter-gold": "skillrouter/gold",
    "skillsbench-v1.1-gold": "skillsbench/gold",
}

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
_CORPUS_FIELDS = {
    "schema_version",
    "corpus_id",
    "skill_count",
    "included_layers",
    "excluded_layers",
    "nodes",
}
_EXTERNAL_FILE_FIELDS = {"format", "path", "records", "sha256"}
_PROVENANCE_FIELDS = {
    "schema_version",
    "graph",
    "corpus_manifest_sha256",
    "build_records",
    "layers",
    "placements",
}
_SourceLayerState = tuple[
    dict[str, list[BuildRecord]],
    dict[str, dict[str, Any]],
    tuple[dict[str, Any], ...],
]


def prepare_corpora(
    corpus_root: str | Path,
    output_root: str | Path,
    *,
    definitions: Mapping[GraphKind, GraphDefinition] = FORMAL_GRAPH_DEFINITIONS,
) -> dict[GraphKind, PreparedCorpus]:
    """Prepare both graph manifests in one atomic, source-preserving operation."""

    source_root = _directory(corpus_root, "release data root")
    output = Path(output_root)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"manifest output already exists: {output}")
    if not definitions:
        raise ValueError("at least one graph definition is required")
    for graph, definition in definitions.items():
        if graph != definition.graph:
            raise ValueError("graph definition mapping key mismatch")

    layer_records, layer_provenance, placements = _load_source_layers(source_root)
    staging = output.with_name(f".{output.name}.staging-{uuid.uuid4().hex}")
    staging.mkdir(parents=True, exist_ok=False)
    prepared: dict[GraphKind, PreparedCorpus] = {}
    try:
        for graph in sorted(definitions, key=lambda item: item.value):
            _write_prepared_graph(
                staging / graph.value,
                source_root=source_root,
                definition=definitions[graph],
                layer_records=layer_records,
                layer_provenance=layer_provenance,
                placements=placements,
            )
        current_source_state = _load_source_layers(source_root)
        for graph in sorted(definitions, key=lambda item: item.value):
            validated = validate_prepared_corpus(
                source_root,
                staging / graph.value,
                definition=definitions[graph],
                _source_state=current_source_state,
            )
            prepared[graph] = replace(
                validated,
                root=(output / graph.value).resolve(),
            )
        output.parent.mkdir(parents=True, exist_ok=True)
        staging.replace(output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return prepared


def validate_prepared_corpus(
    corpus_root: str | Path,
    manifest_root: str | Path,
    *,
    definition: GraphDefinition,
    _source_state: _SourceLayerState | None = None,
) -> PreparedCorpus:
    """Validate a generated manifest and every referenced Skill byte."""

    source_root = _directory(corpus_root, "release data root")
    root = _directory(manifest_root, "prepared corpus root")
    manifest_path = _regular_file(root, "corpus.json")
    records_path = _regular_file(root, "build-records.jsonl")
    provenance_path = _regular_file(root, "provenance.json")
    manifest = read_json_object(manifest_path, label="corpus manifest")
    _validate_manifest_header(manifest, definition)
    descriptor = manifest["nodes"]
    if not isinstance(descriptor, dict) or set(descriptor) != _EXTERNAL_FILE_FIELDS:
        raise ValueError("corpus nodes descriptor must use the canonical fields")
    nodes_path = _descriptor_path(root, descriptor, "corpus nodes")
    _validate_descriptor(nodes_path, descriptor, definition.skill_count, "corpus nodes")

    node_rows = list(iter_jsonl(nodes_path, label="corpus nodes"))
    nodes: dict[str, str] = {}
    for row in node_rows:
        if set(row) != {"id", "content_hash"}:
            raise ValueError("corpus node must use the canonical fields")
        record = BuildRecord.from_dict(
            {
                "id": row["id"],
                "name": "validation-placeholder",
                "description": "",
                "content_hash": f"sha256:{row['content_hash']}",
                "layer_id": "validation",
                "skill_md_path": "validation/SKILL.md",
            }
        )
        if record.id in nodes:
            raise ValueError(f"duplicate canonical Skill ID: {record.id}")
        nodes[record.id] = record.content_hash.removeprefix("sha256:")
    if list(nodes) != sorted(nodes):
        raise ValueError("corpus nodes must use canonical ID order")

    provenance = read_json_object(provenance_path, label="corpus provenance")
    if set(provenance) != _PROVENANCE_FIELDS or provenance.get("schema_version") != 1:
        raise ValueError("corpus provenance must use the canonical fields")
    if provenance.get("graph") != definition.graph.value:
        raise ValueError("corpus provenance graph mismatch")
    build_descriptor = provenance.get("build_records")
    if not isinstance(build_descriptor, dict) or set(build_descriptor) != _EXTERNAL_FILE_FIELDS:
        raise ValueError("build-records descriptor must use the canonical fields")
    if build_descriptor.get("path") != "build-records.jsonl":
        raise ValueError("build-records descriptor path is not canonical")
    _validate_descriptor(
        records_path,
        build_descriptor,
        definition.skill_count,
        "build records",
    )
    records = [
        BuildRecord.from_dict(row) for row in iter_jsonl(records_path, label="build records")
    ]
    if [record.id for record in records] != sorted(nodes):
        raise ValueError("build records and node closure differ")
    if {record.id: record.content_hash.removeprefix("sha256:") for record in records} != nodes:
        raise ValueError("build record content hashes and node closure differ")

    source_records, _, placements = (
        _load_source_layers(source_root) if _source_state is None else _source_state
    )
    expected_records = sorted(
        (record for layer_id in definition.included_layers for record in source_records[layer_id]),
        key=lambda record: record.id,
    )
    if records != expected_records:
        raise ValueError("prepared build records differ from the current source layers")
    placement_rows = len(placements) if "skillsbench-v1.1-gold" in definition.included_layers else 0
    expected_placements = {
        "records": placement_rows,
        "sha256": canonical_json_sha256(list(placements)) if placement_rows else None,
    }
    if provenance.get("placements") != expected_placements:
        raise ValueError("corpus placement provenance differs from the current source layers")

    nodes_sha256 = canonical_json_sha256(
        [{"id": node_id, "content_hash": nodes[node_id]} for node_id in sorted(nodes)]
    )
    manifest_sha256 = canonical_json_sha256(
        {
            "schema_version": 1,
            "corpus_id": definition.corpus_id,
            "skill_count": definition.skill_count,
            "included_layers": list(definition.included_layers),
            "excluded_layers": list(definition.excluded_layers),
            "nodes_sha256": nodes_sha256,
        }
    )
    if provenance.get("corpus_manifest_sha256") != manifest_sha256:
        raise ValueError("corpus provenance manifest digest mismatch")
    return PreparedCorpus(
        graph=definition.graph,
        root=root.resolve(),
        definition=definition,
        nodes=tuple(sorted(nodes.items())),
        nodes_sha256=nodes_sha256,
        manifest_sha256=manifest_sha256,
        build_records_sha256=file_sha256(records_path),
    )


def _load_source_layers(
    root: Path,
) -> _SourceLayerState:
    records: dict[str, list[BuildRecord]] = {}
    provenance: dict[str, dict[str, Any]] = {}
    for layer_id in ("registry-base", "skillrouter-gold"):
        layer_records, layer_info = _load_index_layer(root, layer_id)
        records[layer_id] = layer_records
        provenance[layer_id] = layer_info
    package_records, package_info, placements = _load_package_layer(root)
    records["skillsbench-v1.1-gold"] = package_records
    provenance["skillsbench-v1.1-gold"] = package_info
    return records, provenance, placements


def _load_index_layer(root: Path, layer_id: str) -> tuple[list[BuildRecord], dict[str, Any]]:
    layer_root = _directory(root / SOURCE_LAYERS[layer_id], f"{layer_id} layer")
    manifest_path = _regular_file(layer_root, "manifest.json")
    manifest = read_json_object(manifest_path, label=f"{layer_id} manifest")
    if manifest.get("schema_version") != 1 or manifest.get("layer_id") != layer_id:
        raise ValueError(f"{layer_id} manifest identity mismatch")
    descriptor = manifest.get("index")
    if not isinstance(descriptor, dict) or set(descriptor) != {
        "bytes",
        "path",
        "records",
        "sha256",
    }:
        raise ValueError(f"{layer_id} index descriptor is invalid")
    index_path = _descriptor_path(layer_root, {**descriptor, "format": "jsonl"}, layer_id)
    _validate_descriptor(
        index_path, {**descriptor, "format": "jsonl"}, descriptor["records"], layer_id
    )
    rows = list(iter_jsonl(index_path, label=f"{layer_id} index"))
    if len(rows) != descriptor["records"]:
        raise ValueError(f"{layer_id} index record count mismatch")
    result: list[BuildRecord] = []
    for row in rows:
        if set(row) != _INDEX_FIELDS:
            raise ValueError(f"{layer_id} index record must use canonical fields")
        skill_path = _source_skill_path(root, layer_id, row["skill_path"])
        _validate_source_skill(
            skill_path,
            expected_bytes=row["body_bytes"],
            expected_digest=row["body_sha256"],
            label=f"{layer_id} Skill",
        )
        result.append(
            BuildRecord(
                id=row["canonical_id"],
                name=row["name"],
                description=row["description"],
                content_hash=row["body_sha256"],
                layer_id=layer_id,
                skill_md_path=skill_path.relative_to(root).as_posix(),
            )
        )
    return result, {
        "layer_id": layer_id,
        "manifest_sha256": file_sha256(manifest_path),
        "records_path": index_path.relative_to(root).as_posix(),
        "records": len(result),
        "records_sha256": file_sha256(index_path),
    }


def _load_package_layer(
    root: Path,
) -> tuple[list[BuildRecord], dict[str, Any], tuple[dict[str, Any], ...]]:
    layer_id = "skillsbench-v1.1-gold"
    layer_root = _directory(root / SOURCE_LAYERS[layer_id], f"{layer_id} layer")
    manifest_path = _regular_file(layer_root, "manifest.json")
    manifest = read_json_object(manifest_path, label=f"{layer_id} manifest")
    if (
        manifest.get("schema_version") != 1
        or manifest.get("layer_id") != layer_id
        or manifest.get("dataset") != "skillsbench@1.1"
    ):
        raise ValueError(f"{layer_id} manifest identity mismatch")
    descriptors = manifest.get("files")
    if not isinstance(descriptors, list) or len(descriptors) != 2:
        raise ValueError(f"{layer_id} manifest files are invalid")
    by_name: dict[str, dict[str, Any]] = {}
    for descriptor in descriptors:
        if not isinstance(descriptor, dict) or set(descriptor) != {
            "bytes",
            "path",
            "records",
            "sha256",
        }:
            raise ValueError(f"{layer_id} file descriptor is invalid")
        if descriptor["path"] in by_name:
            raise ValueError(f"{layer_id} contains duplicate file descriptor")
        by_name[descriptor["path"]] = descriptor
    if set(by_name) != {"packages.jsonl", "placements.jsonl"}:
        raise ValueError(f"{layer_id} manifest file closure is invalid")
    packages_path = _descriptor_path(
        layer_root,
        {**by_name["packages.jsonl"], "format": "jsonl"},
        "SkillsBench packages",
    )
    placements_path = _descriptor_path(
        layer_root,
        {**by_name["placements.jsonl"], "format": "jsonl"},
        "SkillsBench placements",
    )
    _validate_descriptor(
        packages_path,
        {**by_name["packages.jsonl"], "format": "jsonl"},
        by_name["packages.jsonl"]["records"],
        "SkillsBench packages",
    )
    _validate_descriptor(
        placements_path,
        {**by_name["placements.jsonl"], "format": "jsonl"},
        by_name["placements.jsonl"]["records"],
        "SkillsBench placements",
    )
    package_rows = list(iter_jsonl(packages_path, label="SkillsBench packages"))
    result: list[BuildRecord] = []
    packages: dict[str, dict[str, Any]] = {}
    for row in package_rows:
        if set(row) != PACKAGE_RECORD_FIELDS:
            raise ValueError("SkillsBench package record must use canonical fields")
        skill_id = row["canonical_id"]
        if skill_id in packages:
            raise ValueError(f"duplicate canonical Skill ID: {skill_id}")
        package_root = _source_path(root, layer_id, row["package_path"], "package_path")
        digest, count, total = _directory_digest(package_root)
        if (digest, count, total) != (
            row["package_sha256"],
            row["file_count"],
            row["bytes"],
        ):
            raise ValueError(f"SkillsBench package digest mismatch: {skill_id}")
        skill_path = _source_skill_path(root, layer_id, row["skill_path"])
        _validate_source_skill(
            skill_path,
            expected_bytes=skill_path.stat().st_size,
            expected_digest=row["skill_md_sha256"],
            label="SkillsBench Skill",
        )
        packages[skill_id] = row
        result.append(
            BuildRecord(
                id=skill_id,
                name=row["name"],
                description=row["description"],
                content_hash=row["skill_md_sha256"],
                layer_id=layer_id,
                skill_md_path=skill_path.relative_to(root).as_posix(),
            )
        )
    placements = tuple(iter_jsonl(placements_path, label="SkillsBench placements"))
    counts: dict[str, int] = dict.fromkeys(packages, 0)
    for row in placements:
        if set(row) != PLACEMENT_RECORD_FIELDS:
            raise ValueError("SkillsBench placement record must use canonical fields")
        skill_id = row.get("canonical_id")
        if skill_id not in packages:
            raise ValueError("SkillsBench placement references unknown canonical Skill ID")
        counts[skill_id] += 1
    for skill_id, row in packages.items():
        if counts[skill_id] != row["placement_count"]:
            raise ValueError(f"SkillsBench placement count mismatch: {skill_id}")
    return (
        result,
        {
            "layer_id": layer_id,
            "manifest_sha256": file_sha256(manifest_path),
            "records_path": packages_path.relative_to(root).as_posix(),
            "records": len(result),
            "records_sha256": file_sha256(packages_path),
        },
        placements,
    )


def _write_prepared_graph(
    root: Path,
    *,
    source_root: Path,
    definition: GraphDefinition,
    layer_records: Mapping[str, list[BuildRecord]],
    layer_provenance: Mapping[str, dict[str, Any]],
    placements: tuple[dict[str, Any], ...],
) -> None:
    del source_root
    records: list[BuildRecord] = []
    for layer_id in definition.included_layers:
        records.extend(layer_records[layer_id])
    records.sort(key=lambda record: record.id)
    if len(records) != definition.skill_count:
        raise ValueError(
            f"{definition.graph.value} contains {len(records)} Skills, "
            f"expected {definition.skill_count}"
        )
    ids: set[str] = set()
    paths: set[str] = set()
    for record in records:
        if record.id in ids:
            raise ValueError(f"duplicate canonical Skill ID: {record.id}")
        if record.skill_md_path in paths:
            raise ValueError(f"duplicate Skill path: {record.skill_md_path}")
        ids.add(record.id)
        paths.add(record.skill_md_path)
    root.mkdir(parents=True, exist_ok=False)
    nodes_path = root / "nodes.jsonl"
    records_path = root / "build-records.jsonl"
    atomic_write_jsonl(
        nodes_path,
        (
            {"id": record.id, "content_hash": record.content_hash.removeprefix("sha256:")}
            for record in records
        ),
    )
    atomic_write_jsonl(records_path, (record.to_dict() for record in records))
    manifest = {
        "schema_version": 1,
        "corpus_id": definition.corpus_id,
        "skill_count": definition.skill_count,
        "included_layers": list(definition.included_layers),
        "excluded_layers": list(definition.excluded_layers),
        "nodes": {
            "format": "jsonl",
            "path": "nodes.jsonl",
            "records": len(records),
            "sha256": file_sha256(nodes_path),
        },
    }
    node_mapping = {record.id: record.content_hash.removeprefix("sha256:") for record in records}
    nodes_sha256 = canonical_json_sha256(
        [
            {"id": skill_id, "content_hash": node_mapping[skill_id]}
            for skill_id in sorted(node_mapping)
        ]
    )
    manifest_sha256 = canonical_json_sha256(
        {
            "schema_version": 1,
            "corpus_id": definition.corpus_id,
            "skill_count": definition.skill_count,
            "included_layers": list(definition.included_layers),
            "excluded_layers": list(definition.excluded_layers),
            "nodes_sha256": nodes_sha256,
        }
    )
    atomic_write_json(root / "corpus.json", manifest)
    placement_rows = len(placements) if "skillsbench-v1.1-gold" in definition.included_layers else 0
    placement_digest = canonical_json_sha256(list(placements)) if placement_rows else None
    atomic_write_json(
        root / "provenance.json",
        {
            "schema_version": 1,
            "graph": definition.graph.value,
            "corpus_manifest_sha256": manifest_sha256,
            "build_records": {
                "format": "jsonl",
                "path": "build-records.jsonl",
                "records": len(records),
                "sha256": file_sha256(records_path),
            },
            "layers": [layer_provenance[layer] for layer in definition.included_layers],
            "placements": {"records": placement_rows, "sha256": placement_digest},
        },
    )


def _validate_manifest_header(payload: dict[str, Any], definition: GraphDefinition) -> None:
    if set(payload) != _CORPUS_FIELDS:
        raise ValueError("corpus manifest must use the canonical fields")
    expected = {
        "schema_version": 1,
        "corpus_id": definition.corpus_id,
        "skill_count": definition.skill_count,
        "included_layers": list(definition.included_layers),
        "excluded_layers": list(definition.excluded_layers),
    }
    if {key: payload.get(key) for key in expected} != expected:
        raise ValueError("corpus manifest identity does not match graph definition")


def _validate_descriptor(
    path: Path,
    descriptor: Mapping[str, Any],
    expected_records: Any,
    label: str,
) -> None:
    if descriptor.get("format") != "jsonl":
        raise ValueError(f"{label} format must be jsonl")
    if type(expected_records) is not int or expected_records < 0:
        raise ValueError(f"{label} records must be a non-negative integer")
    if descriptor.get("records") != expected_records:
        raise ValueError(f"{label} record count declaration mismatch")
    if descriptor.get("bytes") is not None and descriptor["bytes"] != path.stat().st_size:
        raise ValueError(f"{label} byte count mismatch")
    if descriptor.get("sha256") != file_sha256(path):
        raise ValueError(f"{label} digest mismatch")


def _descriptor_path(root: Path, descriptor: Mapping[str, Any], label: str) -> Path:
    relative = descriptor.get("path")
    if not isinstance(relative, str):
        raise ValueError(f"{label} path must be a string")
    return _contained_path(root, relative, label=label, require_file=True)


def _source_skill_path(root: Path, layer_id: str, relative: Any) -> Path:
    return _source_path(root, layer_id, relative, "skill_path", require_file=True)


def _source_path(
    root: Path,
    layer_id: str,
    relative: Any,
    label: str,
    *,
    require_file: bool = False,
) -> Path:
    if not isinstance(relative, str):
        raise ValueError(f"{layer_id} {label} must be a string")
    return _contained_path(
        root,
        f"{SOURCE_LAYERS[layer_id]}/{relative}",
        label=f"{layer_id} {label}",
        require_file=require_file,
    )


def _contained_path(
    root: Path,
    relative: str,
    *,
    label: str,
    require_file: bool,
) -> Path:
    if not relative or "\\" in relative:
        raise ValueError(f"{label} must be a safe relative POSIX path")
    parts = PurePosixPath(relative)
    if parts.is_absolute() or any(part in {"", ".", ".."} for part in parts.parts):
        raise ValueError(f"{label} escapes its root")
    current = root
    for part in parts.parts:
        current /= part
        if current.is_symlink():
            raise ValueError(f"{label} may not contain a symlink: {current}")
    try:
        current.resolve().relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"{label} escapes its root") from exc
    if not current.exists():
        raise FileNotFoundError(f"{label} is missing: {current}")
    if require_file and not current.is_file():
        raise ValueError(f"{label} must be a regular file")
    if not require_file and not current.is_dir():
        raise ValueError(f"{label} must be a directory")
    return current


def _validate_source_skill(
    path: Path,
    *,
    expected_bytes: Any,
    expected_digest: Any,
    label: str,
) -> None:
    if type(expected_bytes) is not int or expected_bytes < 0:
        raise ValueError(f"{label} byte count is invalid")
    if path.stat().st_size != expected_bytes:
        raise ValueError(f"{label} byte count mismatch: {path}")
    if not isinstance(expected_digest, str) or file_sha256(path) != expected_digest:
        raise ValueError(f"{label} digest mismatch: {path}")
    try:
        path.read_bytes().decode("utf-8")
    except UnicodeError as exc:
        raise ValueError(f"{label} is not valid UTF-8: {path}") from exc


def _directory_digest(root: Path) -> tuple[str, int, int]:
    files: list[Path] = []
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"package may not contain symlink: {path}")
        if path.is_file():
            files.append(path)
        elif not path.is_dir():
            raise ValueError(f"package contains unsupported entry: {path}")
    digest = hashlib.sha256()
    total = 0
    for path in sorted(files, key=lambda item: item.relative_to(root).as_posix()):
        content = path.read_bytes()
        digest.update(
            path.relative_to(root).as_posix().encode("utf-8")
            + b"\0"
            + hashlib.sha256(content).digest()
        )
        total += len(content)
    return "sha256:" + digest.hexdigest(), len(files), total


def _directory(path: str | Path, label: str) -> Path:
    root = Path(path)
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"{label} must be an existing non-symlink directory: {root}")
    return root.resolve()


def _regular_file(root: Path, relative: str) -> Path:
    return _contained_path(root, relative, label=relative, require_file=True)


__all__ = ["prepare_corpora", "validate_prepared_corpus"]

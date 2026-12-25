"""G_SR cache snapshots for seeding G_SB builds."""

from __future__ import annotations

import os
import shutil
import uuid
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

from skillfabric_experiments.core.artifacts import (
    atomic_write_json,
    canonical_json_sha256,
    file_sha256,
    read_json_object,
)
from skillfabric_experiments.graph_build.large_scale.embedding_store import (
    BinaryEmbeddingStore,
    BinaryEmbeddingStoreError,
    EmbeddingMetadataRow,
    load_binary_embedding_store,
)
from skillfabric_experiments.graph_build.models import BuildProtocol, GraphKind

_EMBEDDING_METADATA = "graph/embeddings.json"
_EMBEDDING_MATRIX = "graph/embeddings.npy"
_REUSABLE_FILES = (
    "cache/contracts.json",
    "cache/relation_decisions.json",
    _EMBEDDING_METADATA,
    _EMBEDDING_MATRIX,
)
_SOURCE_IDENTITY_FILES = (
    "status.json",
    "cache/contracts.json",
    "cache/relation_decisions.json",
    "graph/graph.json",
    "graph/registry.jsonl",
    "graph/contracts.jsonl",
    "graph/relation_decisions.jsonl",
    "graph/bm25.sqlite",
    _EMBEDDING_METADATA,
    _EMBEDDING_MATRIX,
    "reports/build_summary.json",
    "wiki/index.md",
)
_SNAPSHOT_FIELDS = {"schema_version", "source", "protocol", "files"}
_SOURCE_FIELDS = {
    "graph",
    "build_id",
    "workspace_sha256",
    "corpus_manifest_sha256",
}
_FILE_FIELDS = {"source", "target", "bytes", "sha256"}


class CacheSnapshotError(ValueError):
    """A cache snapshot is incomplete, incompatible, or has drifted."""


@dataclass(frozen=True, slots=True)
class CacheFile:
    source: str
    target: str
    bytes: int
    sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "bytes": self.bytes,
            "sha256": self.sha256,
        }


@dataclass(frozen=True, slots=True)
class CacheSnapshot:
    root: Path
    source_graph: GraphKind
    source_build_id: str
    source_workspace_sha256: str
    source_corpus_manifest_sha256: str
    files: tuple[CacheFile, ...]
    snapshot_sha256: str


@dataclass(frozen=True, slots=True)
class CacheSeedReport:
    snapshot_sha256: str
    source_graph: GraphKind
    source_build_id: str
    source_workspace_sha256: str
    source_corpus_manifest_sha256: str
    files: tuple[CacheFile, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "snapshot_sha256": self.snapshot_sha256,
            "source_graph": self.source_graph.value,
            "source_build_id": self.source_build_id,
            "source_workspace_sha256": self.source_workspace_sha256,
            "source_corpus_manifest_sha256": self.source_corpus_manifest_sha256,
            "files": [record.to_dict() for record in self.files],
        }


@dataclass(frozen=True, slots=True)
class EnsuredCacheSnapshot:
    snapshot: CacheSnapshot
    reused: bool


def create_cache_snapshot(
    source_workspace: str | Path,
    destination: str | Path,
    *,
    source_graph: GraphKind,
    expected_build_id: str,
    protocol: BuildProtocol,
) -> CacheSnapshot:
    """Copy reusable cache files from a validated G_SR workspace."""

    if source_graph is not GraphKind.G_SR:
        raise CacheSnapshotError("cache snapshots may only originate from G_SR")
    source = _directory(source_workspace, "source workspace")
    target = Path(destination)
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"cache snapshot output already exists: {target}")
    _validate_source_workspace(source, expected_build_id, protocol)
    for checkpoint in (
        source / "cache" / "contracts.checkpoints",
        source / "cache" / "relation_decisions.checkpoints",
    ):
        if checkpoint.exists() or checkpoint.is_symlink():
            raise CacheSnapshotError(f"uncompacted checkpoint artifact exists: {checkpoint}")

    summary = read_json_object(
        source / "reports" / "build_summary.json",
        label="source build summary",
    )
    corpus_manifest = summary["corpus"]["manifest_sha256"]
    workspace_digest = _source_workspace_digest(source)
    staging = target.with_name(f".{target.name}.staging-{uuid.uuid4().hex}")
    staging.mkdir(parents=True, exist_ok=False)
    try:
        files: list[CacheFile] = []
        for relative in _REUSABLE_FILES:
            source_path = _regular_file(source, relative)
            destination_path = staging / relative
            _copy_file_atomic(source_path, destination_path)
            files.append(
                CacheFile(
                    source=relative,
                    target=relative,
                    bytes=destination_path.stat().st_size,
                    sha256=file_sha256(destination_path),
                )
            )
        payload = {
            "schema_version": 1,
            "source": {
                "graph": source_graph.value,
                "build_id": expected_build_id,
                "workspace_sha256": workspace_digest,
                "corpus_manifest_sha256": corpus_manifest,
            },
            "protocol": protocol.to_dict(),
            "files": [record.to_dict() for record in files],
        }
        atomic_write_json(staging / "cache_snapshot.json", payload)
        snapshot = replace(
            load_cache_snapshot(staging, protocol=protocol),
            root=target.resolve(),
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        staging.replace(target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return snapshot


def ensure_cache_snapshot(
    source_workspace: str | Path,
    destination: str | Path,
    *,
    expected_build_id: str,
    protocol: BuildProtocol,
) -> EnsuredCacheSnapshot:
    """Create a snapshot or verify the existing one against its source."""

    source = _directory(source_workspace, "source workspace")
    target = Path(destination)
    if not target.exists() and not target.is_symlink():
        return EnsuredCacheSnapshot(
            snapshot=create_cache_snapshot(
                source,
                target,
                source_graph=GraphKind.G_SR,
                expected_build_id=expected_build_id,
                protocol=protocol,
            ),
            reused=False,
        )
    snapshot = load_cache_snapshot(target, protocol=protocol)
    _validate_source_workspace(source, expected_build_id, protocol)
    summary = read_json_object(
        source / "reports" / "build_summary.json",
        label="source build summary",
    )
    if snapshot.source_build_id != expected_build_id:
        raise CacheSnapshotError("cache snapshot source build does not match expected build")
    if snapshot.source_workspace_sha256 != _source_workspace_digest(source):
        raise CacheSnapshotError("cache snapshot source workspace has drifted")
    if snapshot.source_corpus_manifest_sha256 != summary["corpus"]["manifest_sha256"]:
        raise CacheSnapshotError("cache snapshot source corpus has drifted")
    return EnsuredCacheSnapshot(snapshot=snapshot, reused=True)


def load_cache_snapshot(
    snapshot_root: str | Path,
    *,
    protocol: BuildProtocol,
) -> CacheSnapshot:
    root = _directory(snapshot_root, "cache snapshot")
    manifest_path = _regular_file(root, "cache_snapshot.json")
    payload = read_json_object(manifest_path, label="cache snapshot manifest")
    if set(payload) != _SNAPSHOT_FIELDS or payload.get("schema_version") != 1:
        raise CacheSnapshotError("cache snapshot manifest must use the canonical fields")
    source = payload.get("source")
    if not isinstance(source, dict) or set(source) != _SOURCE_FIELDS:
        raise CacheSnapshotError("cache snapshot source must use the canonical fields")
    try:
        source_graph = GraphKind(source["graph"])
    except (TypeError, ValueError) as exc:
        raise CacheSnapshotError("cache snapshot source graph is invalid") from exc
    if source_graph is not GraphKind.G_SR:
        raise CacheSnapshotError("cache snapshot source graph must be G_SR")
    for field in (
        "build_id",
        "workspace_sha256",
        "corpus_manifest_sha256",
    ):
        if not isinstance(source[field], str) or not source[field]:
            raise CacheSnapshotError(f"cache snapshot source {field} is invalid")
    if payload.get("protocol") != protocol.to_dict():
        raise CacheSnapshotError("cache snapshot protocol is incompatible")
    rows = payload.get("files")
    if not isinstance(rows, list) or len(rows) != len(_REUSABLE_FILES):
        raise CacheSnapshotError("cache snapshot file closure is invalid")
    records: list[CacheFile] = []
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, dict) or set(row) != _FILE_FIELDS:
            raise CacheSnapshotError("cache snapshot file record is invalid")
        if row["source"] != row["target"] or row["target"] not in _REUSABLE_FILES:
            raise CacheSnapshotError("cache snapshot contains a non-reusable file")
        if row["target"] in seen:
            raise CacheSnapshotError("cache snapshot contains duplicate target file")
        if type(row["bytes"]) is not int or row["bytes"] < 0:
            raise CacheSnapshotError("cache snapshot file size is invalid")
        path = _regular_file(root, row["target"])
        if path.stat().st_size != row["bytes"]:
            raise CacheSnapshotError(f"cache snapshot digest/byte count mismatch: {row['target']}")
        if file_sha256(path) != row["sha256"]:
            raise CacheSnapshotError(f"cache snapshot digest mismatch: {row['target']}")
        seen.add(row["target"])
        records.append(
            CacheFile(
                source=row["source"],
                target=row["target"],
                bytes=row["bytes"],
                sha256=row["sha256"],
            )
        )
    if seen != set(_REUSABLE_FILES):
        raise CacheSnapshotError("cache snapshot file closure is incomplete")
    _load_embedding_store(root, label="snapshot embedding cache", protocol=protocol)
    records.sort(key=lambda record: record.target)
    return CacheSnapshot(
        root=root,
        source_graph=source_graph,
        source_build_id=source["build_id"],
        source_workspace_sha256=source["workspace_sha256"],
        source_corpus_manifest_sha256=source["corpus_manifest_sha256"],
        files=tuple(records),
        snapshot_sha256=canonical_json_sha256(payload),
    )


def seed_cache_snapshot(
    snapshot_root: str | Path,
    destination_workspace: str | Path,
    *,
    expected_source_build_id: str,
    protocol: BuildProtocol,
) -> CacheSeedReport:
    """Copy a validated snapshot into one isolated destination workspace."""

    snapshot = load_cache_snapshot(snapshot_root, protocol=protocol)
    if snapshot.source_build_id != expected_source_build_id:
        raise CacheSnapshotError("cache snapshot source build does not match expected parent")
    destination = Path(destination_workspace)
    if destination.is_symlink():
        raise CacheSnapshotError("destination workspace may not be a symlink")
    targets = [destination / record.target for record in snapshot.files]
    if any(path.exists() or path.is_symlink() for path in targets):
        raise CacheSnapshotError("cache seed target already exists")
    report_path = destination / "reports" / "cache_seed.json"
    if report_path.exists() or report_path.is_symlink():
        raise CacheSnapshotError("cache seed report already exists")

    copied: list[Path] = []
    try:
        for record, target in zip(snapshot.files, targets, strict=True):
            _copy_file_atomic(snapshot.root / record.source, target)
            copied.append(target)
        report = CacheSeedReport(
            snapshot_sha256=snapshot.snapshot_sha256,
            source_graph=snapshot.source_graph,
            source_build_id=snapshot.source_build_id,
            source_workspace_sha256=snapshot.source_workspace_sha256,
            source_corpus_manifest_sha256=snapshot.source_corpus_manifest_sha256,
            files=snapshot.files,
        )
        atomic_write_json(report_path, report.to_dict())
        return report
    except BaseException:
        report_path.unlink(missing_ok=True)
        for path in copied:
            path.unlink(missing_ok=True)
        raise


def validate_seeded_cache_snapshot(
    snapshot_root: str | Path,
    destination_workspace: str | Path,
    *,
    expected_source_build_id: str,
    target_skill_ids: set[str],
    protocol: BuildProtocol,
) -> CacheSeedReport:
    """Verify that the resumed cache retains the original G_SR entries."""

    snapshot = load_cache_snapshot(snapshot_root, protocol=protocol)
    if snapshot.source_build_id != expected_source_build_id:
        raise CacheSnapshotError("cache snapshot source build does not match expected parent")
    if (
        not isinstance(target_skill_ids, set)
        or not target_skill_ids
        or any(not isinstance(skill_id, str) or not skill_id for skill_id in target_skill_ids)
    ):
        raise CacheSnapshotError("target Skill IDs must be a non-empty set of strings")
    destination = _directory(destination_workspace, "seeded cache workspace")
    report = CacheSeedReport(
        snapshot_sha256=snapshot.snapshot_sha256,
        source_graph=snapshot.source_graph,
        source_build_id=snapshot.source_build_id,
        source_workspace_sha256=snapshot.source_workspace_sha256,
        source_corpus_manifest_sha256=snapshot.source_corpus_manifest_sha256,
        files=snapshot.files,
    )
    payload = read_json_object(
        _regular_file(destination, "reports/cache_seed.json"),
        label="cache seed report",
    )
    if payload != report.to_dict():
        raise CacheSnapshotError("cache seed report is not canonical")

    for relative in ("cache/contracts.json", "cache/relation_decisions.json"):
        source = read_json_object(
            _regular_file(snapshot.root, relative),
            label=f"snapshot {relative}",
        )
        target = read_json_object(
            _regular_file(destination, relative),
            label=f"seeded {relative}",
        )
        if any(target.get(key) != value for key, value in source.items()):
            raise CacheSnapshotError(f"seeded cache entry drift: {relative}")

    source_embeddings = _load_embedding_store(
        snapshot.root,
        label="snapshot embedding cache",
        protocol=protocol,
    )
    target_embeddings = _load_embedding_store(
        destination,
        label="seeded embedding cache",
        protocol=protocol,
    )
    _validate_embedding_seed(
        source_embeddings,
        target_embeddings,
        target_skill_ids=target_skill_ids,
    )
    return report


def _validate_source_workspace(root: Path, build_id: str, protocol: BuildProtocol) -> None:
    status = read_json_object(root / "status.json", label="source status")
    if status != {"state": "ready", "stage": "complete", "build_id": build_id}:
        raise CacheSnapshotError("source graph workspace is not the expected ready build")
    for relative in _SOURCE_IDENTITY_FILES:
        _regular_file(root, relative)
    summary = read_json_object(
        root / "reports" / "build_summary.json", label="source build summary"
    )
    if summary.get("build_id") != build_id:
        raise CacheSnapshotError("source build summary build_id mismatch")
    corpus = summary.get("corpus")
    if (
        not isinstance(corpus, dict)
        or not isinstance(corpus.get("manifest_sha256"), str)
        or not corpus["manifest_sha256"].startswith("sha256:")
    ):
        raise CacheSnapshotError("source corpus manifest provenance is missing")
    if summary.get("builder") != protocol.builder_dict():
        raise CacheSnapshotError("source builder protocol is incompatible")
    embedding = summary.get("embedding")
    if (
        not isinstance(embedding, dict)
        or {key: embedding.get(key) for key in protocol.embedding_dict()}
        != protocol.embedding_dict()
    ):
        raise CacheSnapshotError("source embedding protocol is incompatible")
    if summary.get("cache_protocol") != protocol.cache_protocol_dict():
        raise CacheSnapshotError("source prompt cache protocol is incompatible")
    for relative in ("cache/contracts.json", "cache/relation_decisions.json"):
        payload = read_json_object(root / relative, label=relative)
        if any(not isinstance(value, dict) for value in payload.values()):
            raise CacheSnapshotError(f"{relative} must map keys to objects")
    _load_embedding_store(root, label="embedding cache", protocol=protocol)


def _validate_embedding_seed(
    source: BinaryEmbeddingStore,
    target: BinaryEmbeddingStore,
    *,
    target_skill_ids: set[str],
) -> None:
    target_by_key = {row.key: row for row in target.rows}
    for source_row in source.rows:
        if source_row.skill_id not in target_skill_ids:
            continue
        target_row = target_by_key.get(source_row.key)
        if target_row is None or _embedding_identity(target_row) != _embedding_identity(source_row):
            raise CacheSnapshotError("seeded embedding cache entry drift")
        if not np.array_equal(
            source.matrix[source_row.row],
            target.matrix[target_row.row],
            equal_nan=False,
        ):
            raise CacheSnapshotError("seeded embedding cache entry drift")


def _load_embedding_store(
    root: Path,
    *,
    label: str,
    protocol: BuildProtocol,
) -> BinaryEmbeddingStore:
    metadata = _regular_file(root, _EMBEDDING_METADATA)
    _regular_file(root, _EMBEDDING_MATRIX)
    try:
        return load_binary_embedding_store(
            metadata,
            expected_model_id=protocol.embedding_model,
            expected_dimension=protocol.embedding_dimension,
        )
    except BinaryEmbeddingStoreError as exc:
        raise CacheSnapshotError(f"{label} is invalid: {exc}") from exc


def _embedding_identity(
    row: EmbeddingMetadataRow,
) -> tuple[str, str, str, str, str]:
    return (
        row.key,
        row.skill_id,
        row.kind,
        row.field_name,
        row.text_hash,
    )


def _source_workspace_digest(root: Path) -> str:
    return canonical_json_sha256(
        [
            {"path": relative, "sha256": file_sha256(_regular_file(root, relative))}
            for relative in _SOURCE_IDENTITY_FILES
        ]
    )


def _copy_file_atomic(source: Path, target: Path) -> None:
    if source.is_symlink() or not source.is_file():
        raise CacheSnapshotError(f"cache source must be a regular non-symlink file: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.parent.is_symlink():
        raise CacheSnapshotError(f"cache target parent may not be a symlink: {target.parent}")
    temporary = target.with_name(target.name + ".tmp")
    if temporary.exists() or temporary.is_symlink():
        raise CacheSnapshotError(f"cache temporary target already exists: {temporary}")
    try:
        with source.open("rb") as reader, temporary.open("xb") as writer:
            shutil.copyfileobj(reader, writer, length=1024 * 1024)
            writer.flush()
            os.fsync(writer.fileno())
        temporary.replace(target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _directory(path: str | Path, label: str) -> Path:
    root = Path(path)
    if root.is_symlink() or not root.is_dir():
        raise CacheSnapshotError(f"{label} must be an existing non-symlink directory")
    return root.resolve()


def _regular_file(root: Path, relative: str) -> Path:
    parts = PurePosixPath(relative)
    if parts.is_absolute() or any(part in {"", ".", ".."} for part in parts.parts):
        raise CacheSnapshotError(f"invalid cache path: {relative}")
    current = root
    for part in parts.parts:
        current /= part
        if current.is_symlink():
            raise CacheSnapshotError(f"cache path may not contain symlink: {current}")
    try:
        current.resolve().relative_to(root.resolve())
    except ValueError as exc:
        raise CacheSnapshotError(f"cache path escapes its root: {relative}") from exc
    if not current.is_file():
        raise CacheSnapshotError(f"required cache artifact is missing: {relative}")
    return current


__all__ = [
    "CacheSeedReport",
    "CacheSnapshot",
    "CacheSnapshotError",
    "EnsuredCacheSnapshot",
    "create_cache_snapshot",
    "ensure_cache_snapshot",
    "load_cache_snapshot",
    "seed_cache_snapshot",
    "validate_seeded_cache_snapshot",
]

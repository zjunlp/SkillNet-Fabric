"""Validated float32 embedding metadata and memory-mapped matrix storage."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from skillfabric.graph.semantic.models import EmbeddingKind, EmbeddingRecord

from skillfabric_experiments.core.artifacts import read_json_object

_STORE_FIELDS = {"model_id", "dimension", "dtype", "matrix_file", "records"}
_ROW_FIELDS = {"row", "key", "skill_id", "kind", "field_name", "text_hash"}
_KINDS = {"skill", "requires", "produces"}
_VALIDATION_CHUNK_ROWS = 4096


class BinaryEmbeddingStoreError(ValueError):
    """Embedding metadata or matrix is unsafe, corrupt, or incompatible."""


@dataclass(frozen=True, slots=True)
class EmbeddingMetadataRow:
    row: int
    key: str
    skill_id: str
    kind: EmbeddingKind
    field_name: str
    text_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "row": self.row,
            "key": self.key,
            "skill_id": self.skill_id,
            "kind": self.kind,
            "field_name": self.field_name,
            "text_hash": self.text_hash,
        }


@dataclass(frozen=True, slots=True)
class BinaryEmbeddingStore:
    model_id: str
    dimension: int
    rows: tuple[EmbeddingMetadataRow, ...]
    matrix: np.ndarray
    matrix_path: Path

    @property
    def row_by_key(self) -> dict[str, int]:
        return {record.key: record.row for record in self.rows}


class BinaryEmbeddingStoreWriter:
    """Transactionally stream vectors into a staged memory-mapped matrix."""

    def __init__(
        self,
        path: str | Path,
        *,
        model_id: str,
        dimension: int,
        rows: tuple[EmbeddingMetadataRow, ...],
    ) -> None:
        self.target = Path(path)
        self.model_id = _required_string(model_id, label="model_id")
        self.dimension = _positive_int(dimension, label="dimension")
        self.rows = _validated_metadata_tuple(rows)
        self.matrix_target = self.target.with_suffix(".npy")
        _prepare_write_target(self.target)
        _prepare_write_target(self.matrix_target)
        self.metadata_temp = self.target.with_name(self.target.name + ".tmp")
        self.matrix_temp = self.matrix_target.with_name(self.matrix_target.name + ".tmp")
        for temporary in (self.metadata_temp, self.matrix_temp):
            if temporary.exists() or temporary.is_symlink():
                raise BinaryEmbeddingStoreError(
                    f"embedding staging path already exists: {temporary}"
                )
        self._matrix: np.memmap | None = np.lib.format.open_memmap(
            self.matrix_temp,
            mode="w+",
            dtype=np.float32,
            shape=(len(rows), self.dimension),
        )
        self._written = np.zeros(len(rows), dtype=np.bool_)
        self._published = False

    def __enter__(self) -> BinaryEmbeddingStoreWriter:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _traceback: object) -> None:
        self.close()

    def write_rows(self, start: int, values: Any) -> None:
        """Write one contiguous, previously unwritten row range."""

        if self._matrix is None or self._published:
            raise BinaryEmbeddingStoreError("embedding store writer is closed")
        if isinstance(start, bool) or not isinstance(start, int) or start < 0:
            raise BinaryEmbeddingStoreError("embedding row start must be a non-negative integer")
        try:
            matrix = np.asarray(values, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise BinaryEmbeddingStoreError("embedding rows must contain numbers") from exc
        if matrix.ndim != 2 or matrix.shape[1] != self.dimension:
            raise BinaryEmbeddingStoreError("embedding rows have the wrong shape")
        stop = start + matrix.shape[0]
        if stop > len(self.rows):
            raise BinaryEmbeddingStoreError("embedding row range exceeds metadata")
        if np.any(self._written[start:stop]):
            raise BinaryEmbeddingStoreError("embedding rows may only be written once")
        if not np.isfinite(matrix).all() or np.any(~np.any(matrix != 0.0, axis=1)):
            raise BinaryEmbeddingStoreError("embedding rows must be finite and non-zero")
        self._matrix[start:stop] = matrix
        self._written[start:stop] = True

    def publish(
        self,
        *,
        before_replace: Callable[[Path, Path], None] | None = None,
    ) -> None:
        """Atomically expose metadata after every matrix row is durable."""

        if self._matrix is None or self._published:
            raise BinaryEmbeddingStoreError("embedding store writer is closed")
        if not bool(np.all(self._written)):
            raise BinaryEmbeddingStoreError("embedding matrix contains unwritten rows")
        self._matrix.flush()
        del self._matrix
        self._matrix = None
        _fsync_file(self.matrix_temp)
        payload = {
            "model_id": self.model_id,
            "dimension": self.dimension,
            "dtype": "float32",
            "matrix_file": self.matrix_target.name,
            "records": [row.to_dict() for row in self.rows],
        }
        with self.metadata_temp.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        if before_replace is not None:
            before_replace(self.metadata_temp, self.matrix_temp)
            if (
                self.metadata_temp.is_symlink()
                or not self.metadata_temp.is_file()
                or self.matrix_temp.is_symlink()
                or not self.matrix_temp.is_file()
            ):
                raise BinaryEmbeddingStoreError(
                    "embedding pre-publication hook changed staging artifacts"
                )
        self.matrix_temp.replace(self.matrix_target)
        self.metadata_temp.replace(self.target)
        self._published = True

    def close(self) -> None:
        """Close the mapping and remove unpublished staging artifacts."""

        if self._matrix is not None:
            del self._matrix
            self._matrix = None
        self.metadata_temp.unlink(missing_ok=True)
        self.matrix_temp.unlink(missing_ok=True)


def write_binary_embedding_store(
    path: str | Path,
    *,
    model_id: str,
    dimension: int,
    records: list[EmbeddingRecord],
) -> None:
    """Stage and publish one metadata file and its C-contiguous float32 matrix."""

    metadata_rows: list[EmbeddingMetadataRow] = []
    seen_keys: set[str] = set()
    for row, record in enumerate(records):
        metadata_rows.append(_metadata_from_record(record, row=row, seen_keys=seen_keys))
    with BinaryEmbeddingStoreWriter(
        path,
        model_id=model_id,
        dimension=dimension,
        rows=tuple(metadata_rows),
    ) as writer:
        for row, record in enumerate(records):
            vector = _validated_vector(record.vector, dimension=dimension, label=record.key)
            writer.write_rows(row, vector.reshape(1, -1))
        writer.publish()


def discard_unpublished_binary_embedding_staging(path: str | Path) -> None:
    """Remove only the fixed staging files left by an interrupted writer."""

    target = Path(path)
    matrix_target = target.with_suffix(".npy")
    for temporary in (
        target.with_name(target.name + ".tmp"),
        matrix_target.with_name(matrix_target.name + ".tmp"),
    ):
        if not temporary.exists() and not temporary.is_symlink():
            continue
        if temporary.is_symlink() or not temporary.is_file():
            raise BinaryEmbeddingStoreError(
                f"embedding staging path must be a regular file: {temporary}"
            )
        temporary.unlink()


def load_binary_embedding_store(
    path: str | Path,
    *,
    expected_model_id: str | None = None,
    expected_dimension: int | None = None,
) -> BinaryEmbeddingStore:
    """Load and validate one binary store, leaving its matrix memory mapped."""

    target = Path(path)
    try:
        payload = read_json_object(target, label="binary embedding store")
    except (OSError, ValueError) as exc:
        raise BinaryEmbeddingStoreError(f"failed to read binary embedding store: {exc}") from exc
    if set(payload) != _STORE_FIELDS:
        raise BinaryEmbeddingStoreError(
            "binary embedding store must use the exact canonical fields"
        )
    model_id = _required_string(payload.get("model_id"), label="model_id")
    dimension = _positive_int(payload.get("dimension"), label="dimension")
    if payload.get("dtype") != "float32":
        raise BinaryEmbeddingStoreError("binary embedding store dtype must be float32")
    if expected_model_id is not None and model_id != expected_model_id:
        raise BinaryEmbeddingStoreError("binary embedding store model is incompatible")
    if expected_dimension is not None and dimension != expected_dimension:
        raise BinaryEmbeddingStoreError("binary embedding store dimension is incompatible")

    matrix_name = payload.get("matrix_file")
    expected_matrix_name = target.with_suffix(".npy").name
    if (
        not isinstance(matrix_name, str)
        or Path(matrix_name).name != matrix_name
        or matrix_name in {"", ".", ".."}
        or matrix_name != expected_matrix_name
    ):
        raise BinaryEmbeddingStoreError(
            "binary embedding store matrix_file is unsafe or unexpected"
        )
    matrix_path = target.parent / matrix_name
    if matrix_path.is_symlink():
        raise BinaryEmbeddingStoreError("binary embedding matrix may not be a symlink")
    if not matrix_path.is_file():
        raise BinaryEmbeddingStoreError("binary embedding matrix is missing")

    raw_rows = payload.get("records")
    if not isinstance(raw_rows, list):
        raise BinaryEmbeddingStoreError("binary embedding store records must be a list")
    rows = _metadata_rows(raw_rows)
    try:
        matrix = np.load(matrix_path, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise BinaryEmbeddingStoreError(f"failed to load binary embedding matrix: {exc}") from exc
    if (
        not isinstance(matrix, np.memmap)
        or matrix.dtype != np.dtype("float32")
        or matrix.ndim != 2
        or matrix.shape != (len(rows), dimension)
        or not matrix.flags.c_contiguous
    ):
        raise BinaryEmbeddingStoreError(
            "binary embedding matrix shape, dtype, or layout is invalid"
        )
    _validate_matrix_values(matrix)
    return BinaryEmbeddingStore(
        model_id=model_id,
        dimension=dimension,
        rows=rows,
        matrix=matrix,
        matrix_path=matrix_path,
    )


def _metadata_from_record(
    record: EmbeddingRecord,
    *,
    row: int,
    seen_keys: set[str],
) -> EmbeddingMetadataRow:
    key = _required_string(record.key, label=f"record {row} key")
    if key in seen_keys:
        raise BinaryEmbeddingStoreError(f"binary embedding store contains duplicate key: {key}")
    seen_keys.add(key)
    if record.kind not in _KINDS:
        raise BinaryEmbeddingStoreError(f"record {row} kind is invalid")
    return EmbeddingMetadataRow(
        row=row,
        key=key,
        skill_id=_required_string(record.skill_id, label=f"record {row} skill_id"),
        kind=record.kind,
        field_name=_string(record.field_name, label=f"record {row} field_name"),
        text_hash=_required_string(record.text_hash, label=f"record {row} text_hash"),
    )


def _metadata_rows(raw_rows: list[Any]) -> tuple[EmbeddingMetadataRow, ...]:
    rows: list[EmbeddingMetadataRow] = []
    seen_keys: set[str] = set()
    for expected_row, raw in enumerate(raw_rows):
        if not isinstance(raw, dict) or set(raw) != _ROW_FIELDS:
            raise BinaryEmbeddingStoreError(
                f"embedding metadata row {expected_row} has invalid fields"
            )
        row = raw.get("row")
        if isinstance(row, bool) or not isinstance(row, int) or row != expected_row:
            raise BinaryEmbeddingStoreError("embedding metadata rows must be unique and contiguous")
        key = _required_string(raw.get("key"), label=f"row {row} key")
        if key in seen_keys:
            raise BinaryEmbeddingStoreError(f"embedding metadata contains duplicate key: {key}")
        seen_keys.add(key)
        kind = raw.get("kind")
        if kind not in _KINDS:
            raise BinaryEmbeddingStoreError(f"embedding metadata row {row} kind is invalid")
        rows.append(
            EmbeddingMetadataRow(
                row=row,
                key=key,
                skill_id=_required_string(raw.get("skill_id"), label=f"row {row} skill_id"),
                kind=kind,
                field_name=_string(raw.get("field_name"), label=f"row {row} field_name"),
                text_hash=_required_string(raw.get("text_hash"), label=f"row {row} text_hash"),
            )
        )
    return tuple(rows)


def _validated_vector(value: Any, *, dimension: int, label: str) -> np.ndarray:
    try:
        vector = np.asarray(value, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise BinaryEmbeddingStoreError(f"embedding vector {label} must contain numbers") from exc
    if vector.ndim != 1 or vector.shape[0] != dimension:
        raise BinaryEmbeddingStoreError(f"embedding vector {label} has the wrong shape")
    if not np.isfinite(vector).all() or not np.any(vector != 0.0):
        raise BinaryEmbeddingStoreError(f"embedding vector {label} must be finite and non-zero")
    return vector


def _validate_matrix_values(matrix: np.ndarray) -> None:
    for start in range(0, matrix.shape[0], _VALIDATION_CHUNK_ROWS):
        chunk = matrix[start : start + _VALIDATION_CHUNK_ROWS]
        if not np.isfinite(chunk).all():
            raise BinaryEmbeddingStoreError("binary embedding matrix contains non-finite values")
        if np.any(~np.any(chunk != 0.0, axis=1)):
            raise BinaryEmbeddingStoreError("binary embedding matrix contains a zero vector")


def _validated_metadata_tuple(
    rows: tuple[EmbeddingMetadataRow, ...],
) -> tuple[EmbeddingMetadataRow, ...]:
    if not isinstance(rows, tuple):
        raise BinaryEmbeddingStoreError("embedding metadata rows must be a tuple")
    return _metadata_rows([row.to_dict() for row in rows])


def _prepare_write_target(path: Path) -> None:
    if path.is_symlink():
        raise BinaryEmbeddingStoreError(f"embedding store target may not be a symlink: {path}")
    if path.exists() and not path.is_file():
        raise BinaryEmbeddingStoreError(f"embedding store target must be a regular file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.parent.is_symlink():
        raise BinaryEmbeddingStoreError("embedding store parent may not be a symlink")


def _fsync_file(path: Path) -> None:
    with path.open("rb") as handle:
        os.fsync(handle.fileno())


def _positive_int(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise BinaryEmbeddingStoreError(f"binary embedding store {label} must be positive")
    return value


def _required_string(value: Any, *, label: str) -> str:
    result = _string(value, label=label).strip()
    if not result:
        raise BinaryEmbeddingStoreError(f"binary embedding store {label} must be non-empty")
    return result


def _string(value: Any, *, label: str) -> str:
    if not isinstance(value, str):
        raise BinaryEmbeddingStoreError(f"binary embedding store {label} must be a string")
    return value


__all__ = [
    "BinaryEmbeddingStore",
    "BinaryEmbeddingStoreError",
    "BinaryEmbeddingStoreWriter",
    "EmbeddingMetadataRow",
    "discard_unpublished_binary_embedding_staging",
    "load_binary_embedding_store",
    "write_binary_embedding_store",
]

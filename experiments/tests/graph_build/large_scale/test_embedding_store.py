from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from skillfabric.graph.semantic.models import EmbeddingRecord

from skillfabric_experiments.core.artifacts import file_sha256
from skillfabric_experiments.graph_build.large_scale.embedding_store import (
    BinaryEmbeddingStoreError,
    BinaryEmbeddingStoreWriter,
    EmbeddingMetadataRow,
    discard_unpublished_binary_embedding_staging,
    load_binary_embedding_store,
    write_binary_embedding_store,
)


def _records() -> list[EmbeddingRecord]:
    return [
        EmbeddingRecord(
            key="skill:skill:alpha",
            skill_id="skill:alpha",
            kind="skill",
            field_name="",
            text_hash="hash-alpha",
            vector=(1.0, 0.0, 0.0),
        ),
        EmbeddingRecord(
            key="requires:skill:beta:0",
            skill_id="skill:beta",
            kind="requires",
            field_name="input",
            text_hash="hash-beta-input",
            vector=(0.0, 1.0, 0.0),
        ),
    ]


def test_binary_store_round_trip_uses_float32_mmap_and_vector_free_metadata(
    tmp_path: Path,
) -> None:
    path = tmp_path / "embeddings.json"

    write_binary_embedding_store(path, model_id="model", dimension=3, records=_records())
    store = load_binary_embedding_store(
        path,
        expected_model_id="model",
        expected_dimension=3,
    )

    metadata = json.loads(path.read_text(encoding="utf-8"))
    assert set(metadata) == {"model_id", "dimension", "dtype", "matrix_file", "records"}
    assert metadata["dtype"] == "float32"
    assert metadata["matrix_file"] == "embeddings.npy"
    assert metadata["records"][0]["row"] == 0
    assert "vector" not in json.dumps(metadata)
    assert isinstance(store.matrix, np.memmap)
    assert store.matrix.flags.c_contiguous
    assert store.matrix.dtype == np.float32
    assert store.matrix.shape == (2, 3)
    assert store.row_by_key == {"skill:skill:alpha": 0, "requires:skill:beta:0": 1}


@pytest.mark.parametrize("failure", ["duplicate_row", "nan", "zero", "wrong_shape"])
def test_binary_store_rejects_corrupt_metadata_or_matrix(tmp_path: Path, failure: str) -> None:
    path = tmp_path / "embeddings.json"
    write_binary_embedding_store(path, model_id="model", dimension=3, records=_records())

    if failure == "duplicate_row":
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["records"][1]["row"] = 0
        path.write_text(json.dumps(payload), encoding="utf-8")
    else:
        matrix_path = tmp_path / "embeddings.npy"
        matrix = np.load(matrix_path).copy()
        if failure == "nan":
            matrix[0, 0] = np.nan
        elif failure == "zero":
            matrix[0] = 0
        else:
            matrix = matrix[:, :2]
        with matrix_path.open("wb") as handle:
            np.save(handle, matrix, allow_pickle=False)

    with pytest.raises(BinaryEmbeddingStoreError):
        load_binary_embedding_store(path)


def test_binary_store_rejects_symlink_and_matrix_path_escape(tmp_path: Path) -> None:
    path = tmp_path / "embeddings.json"
    write_binary_embedding_store(path, model_id="model", dimension=3, records=_records())
    matrix_path = tmp_path / "embeddings.npy"
    original = tmp_path / "original.npy"
    matrix_path.replace(original)
    matrix_path.symlink_to(original)

    with pytest.raises(BinaryEmbeddingStoreError, match="symlink"):
        load_binary_embedding_store(path)

    matrix_path.unlink()
    original.replace(matrix_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["matrix_file"] = "../outside.npy"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(BinaryEmbeddingStoreError, match="matrix_file"):
        load_binary_embedding_store(path)


def test_binary_store_rejects_symlink_targets_on_write(tmp_path: Path) -> None:
    real = tmp_path / "real.json"
    real.write_text("{}", encoding="utf-8")
    target = tmp_path / "embeddings.json"
    target.symlink_to(real)

    with pytest.raises(BinaryEmbeddingStoreError, match="symlink"):
        write_binary_embedding_store(target, model_id="model", dimension=3, records=_records())


def test_streaming_writer_publishes_only_after_every_row_is_written(tmp_path: Path) -> None:
    path = tmp_path / "embeddings.json"
    rows = tuple(
        EmbeddingMetadataRow(
            row=index,
            key=record.key,
            skill_id=record.skill_id,
            kind=record.kind,
            field_name=record.field_name,
            text_hash=record.text_hash,
        )
        for index, record in enumerate(_records())
    )

    with BinaryEmbeddingStoreWriter(path, model_id="model", dimension=3, rows=rows) as writer:
        writer.write_rows(0, np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32))
        with pytest.raises(BinaryEmbeddingStoreError, match="unwritten"):
            writer.publish()
        writer.write_rows(1, np.asarray([[0.0, 1.0, 0.0]], dtype=np.float32))
        writer.publish()

    assert load_binary_embedding_store(path).matrix.shape == (2, 3)


def test_streaming_writer_records_staged_identity_before_replacing_targets(
    tmp_path: Path,
) -> None:
    path = tmp_path / "embeddings.json"
    write_binary_embedding_store(
        path,
        model_id="model",
        dimension=3,
        records=_records()[:1],
    )
    rows = tuple(
        EmbeddingMetadataRow(
            row=index,
            key=record.key,
            skill_id=record.skill_id,
            kind=record.kind,
            field_name=record.field_name,
            text_hash=record.text_hash,
        )
        for index, record in enumerate(_records())
    )
    staged_identity: dict[str, str] = {}

    def record_identity(metadata_path: Path, matrix_path: Path) -> None:
        assert load_binary_embedding_store(path).matrix.shape == (1, 3)
        staged_identity["metadata"] = file_sha256(metadata_path)
        staged_identity["matrix"] = file_sha256(matrix_path)

    with BinaryEmbeddingStoreWriter(
        path,
        model_id="model",
        dimension=3,
        rows=rows,
    ) as writer:
        writer.write_rows(
            0,
            np.asarray(
                [
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                ],
                dtype=np.float32,
            ),
        )
        writer.publish(before_replace=record_identity)

    assert staged_identity == {
        "metadata": file_sha256(path),
        "matrix": file_sha256(path.with_suffix(".npy")),
    }
    assert load_binary_embedding_store(path).matrix.shape == (2, 3)


def test_streaming_writer_cleans_staging_files_after_failure(tmp_path: Path) -> None:
    path = tmp_path / "embeddings.json"
    record = _records()[0]
    rows = (
        EmbeddingMetadataRow(
            row=0,
            key=record.key,
            skill_id=record.skill_id,
            kind=record.kind,
            field_name=record.field_name,
            text_hash=record.text_hash,
        ),
    )

    with (
        pytest.raises(RuntimeError, match="stop"),
        BinaryEmbeddingStoreWriter(path, model_id="model", dimension=3, rows=rows),
    ):
        raise RuntimeError("stop")

    assert not path.exists()
    assert not path.with_suffix(".npy").exists()
    assert not list(tmp_path.glob("*.tmp"))


def test_discard_staging_rejects_symlink_without_touching_target(tmp_path: Path) -> None:
    path = tmp_path / "embeddings.json"
    outside = tmp_path / "outside"
    outside.write_text("preserve\n", encoding="utf-8")
    metadata_temp = tmp_path / "embeddings.json.tmp"
    metadata_temp.symlink_to(outside)

    with pytest.raises(BinaryEmbeddingStoreError, match="regular file"):
        discard_unpublished_binary_embedding_staging(path)

    assert metadata_temp.is_symlink()
    assert outside.read_text(encoding="utf-8") == "preserve\n"

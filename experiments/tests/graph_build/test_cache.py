from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from skillfabric.graph.semantic.models import EmbeddingRecord

import skillfabric_experiments.graph_build.cache as cache_module
from skillfabric_experiments.graph_build.cache import (
    CacheSnapshotError,
    create_cache_snapshot,
    ensure_cache_snapshot,
    load_cache_snapshot,
    seed_cache_snapshot,
    validate_seeded_cache_snapshot,
)
from skillfabric_experiments.graph_build.large_scale.embedding_store import (
    write_binary_embedding_store,
)
from skillfabric_experiments.graph_build.models import (
    DEFAULT_RUNTIME_TUNING,
    FORMAL_BUILD_PROTOCOL,
    GraphKind,
)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_embeddings(path: Path, rows: list[tuple[str, str, float]]) -> None:
    write_binary_embedding_store(
        path,
        model_id="openai/bge-m3",
        dimension=1024,
        records=[
            EmbeddingRecord(
                key=key,
                skill_id=skill_id,
                kind="skill",
                field_name="",
                text_hash="a" * 64,
                vector=(value, *([0.0] * 1023)),
            )
            for key, skill_id, value in rows
        ],
    )


def _source_workspace(tmp_path: Path) -> Path:
    root = tmp_path / "G_SR"
    _write_json(
        root / "status.json",
        {"state": "ready", "stage": "complete", "build_id": "gsr-build-1"},
    )
    _write_json(root / "cache" / "contracts.json", {"contract-key": {"skill_id": "x"}})
    _write_json(
        root / "cache" / "relation_decisions.json",
        {"relation-key": {"relation": "none"}},
    )
    _write_embeddings(
        root / "graph" / "embeddings.json",
        [("shared", "skill:shared", 1.0)],
    )
    for relative in (
        "graph/graph.json",
        "graph/registry.jsonl",
        "graph/contracts.jsonl",
        "graph/relation_decisions.jsonl",
        "graph/bm25.sqlite",
    ):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"fixture:{relative}\n", encoding="utf-8")
    _write_json(
        root / "reports" / "build_summary.json",
        {
            "build_id": "gsr-build-1",
            "corpus": {"manifest_sha256": "sha256:" + "a" * 64},
            "builder": {
                "model": "gpt-5.6-luna",
                "provider_model": "openai/responses/gpt-5.6-luna",
                "reasoning_effort": "medium",
            },
            "embedding": {
                "model_id": "openai/bge-m3",
                "dimension": 1024,
                "batch_size": 16,
                "concurrency": 4,
                "timeout_seconds": 30.0,
                "max_retries": 8,
            },
            "cache_protocol": FORMAL_BUILD_PROTOCOL.cache_protocol_dict(),
        },
    )
    (root / "wiki").mkdir()
    (root / "wiki" / "index.md").write_text("wiki\n", encoding="utf-8")
    return root


def test_cache_snapshot_copies_only_reusable_stage_caches(tmp_path: Path) -> None:
    source = _source_workspace(tmp_path)
    destination = tmp_path / "snapshot"

    snapshot = create_cache_snapshot(
        source,
        destination,
        source_graph=GraphKind.G_SR,
        expected_build_id="gsr-build-1",
        protocol=FORMAL_BUILD_PROTOCOL,
    )

    assert snapshot.source_build_id == "gsr-build-1"
    assert snapshot.source_corpus_manifest_sha256 == "sha256:" + "a" * 64
    assert {record.target for record in snapshot.files} == {
        "cache/contracts.json",
        "cache/relation_decisions.json",
        "graph/embeddings.json",
        "graph/embeddings.npy",
    }
    assert (destination / "cache_snapshot.json").is_file()
    assert not (destination / "graph" / "graph.json").exists()
    assert not (destination / "graph" / "bm25.sqlite").exists()
    assert not (destination / "wiki").exists()


def test_cache_snapshot_compatibility_ignores_source_runtime_tuning(tmp_path: Path) -> None:
    source = _source_workspace(tmp_path)
    summary_path = source / "reports" / "build_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["runtime_tuning"] = {
        **DEFAULT_RUNTIME_TUNING.to_dict(),
        "embedding_batch_size": 64,
        "embedding_concurrency": 9,
        "llm_concurrency": 7,
    }
    summary["embedding"].update(
        {"batch_size": 64, "concurrency": 9, "timeout_seconds": 60.0, "max_retries": 12}
    )
    _write_json(summary_path, summary)

    snapshot = create_cache_snapshot(
        source,
        tmp_path / "snapshot",
        source_graph=GraphKind.G_SR,
        expected_build_id="gsr-build-1",
        protocol=FORMAL_BUILD_PROTOCOL,
    )

    assert snapshot.source_build_id == "gsr-build-1"


def test_cache_snapshot_does_not_publish_before_manifest_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _source_workspace(tmp_path)
    destination = tmp_path / "snapshot"

    def reject(*_args: object, **_kwargs: object) -> object:
        raise CacheSnapshotError("snapshot rejected")

    monkeypatch.setattr(cache_module, "load_cache_snapshot", reject)

    with pytest.raises(CacheSnapshotError, match="snapshot rejected"):
        create_cache_snapshot(
            source,
            destination,
            source_graph=GraphKind.G_SR,
            expected_build_id="gsr-build-1",
            protocol=FORMAL_BUILD_PROTOCOL,
        )

    assert not destination.exists()


def test_seed_cache_snapshot_isolated_from_source_and_records_provenance(tmp_path: Path) -> None:
    source = _source_workspace(tmp_path)
    snapshot_root = tmp_path / "snapshot"
    created = create_cache_snapshot(
        source,
        snapshot_root,
        source_graph=GraphKind.G_SR,
        expected_build_id="gsr-build-1",
        protocol=FORMAL_BUILD_PROTOCOL,
    )
    destination = tmp_path / "G_SB-work"

    report = seed_cache_snapshot(
        snapshot_root,
        destination,
        expected_source_build_id="gsr-build-1",
        protocol=FORMAL_BUILD_PROTOCOL,
    )

    assert report.snapshot_sha256 == created.snapshot_sha256
    assert (destination / "cache" / "contracts.json").is_file()
    assert (destination / "cache" / "relation_decisions.json").is_file()
    assert (destination / "graph" / "embeddings.json").is_file()
    assert (destination / "graph" / "embeddings.npy").is_file()
    assert (destination / "reports" / "cache_seed.json").is_file()
    assert not (destination / "graph" / "graph.json").exists()
    (source / "cache" / "contracts.json").write_text("changed\n", encoding="utf-8")
    assert (destination / "cache" / "contracts.json").read_text(encoding="utf-8") != "changed\n"


def test_seeded_embedding_validation_allows_source_only_removal_but_rejects_bad_rows(
    tmp_path: Path,
) -> None:
    source = _source_workspace(tmp_path)

    _write_embeddings(
        source / "graph" / "embeddings.json",
        [
            ("shared", "skill:shared", 1.0),
            ("source-only", "skill:source-only", 2.0),
        ],
    )
    snapshot_root = tmp_path / "snapshot"
    create_cache_snapshot(
        source,
        snapshot_root,
        source_graph=GraphKind.G_SR,
        expected_build_id="gsr-build-1",
        protocol=FORMAL_BUILD_PROTOCOL,
    )
    destination = tmp_path / "G_SB-work"
    seed_cache_snapshot(
        snapshot_root,
        destination,
        expected_source_build_id="gsr-build-1",
        protocol=FORMAL_BUILD_PROTOCOL,
    )
    target_path = destination / "graph" / "embeddings.json"
    _write_embeddings(target_path, [("shared", "skill:shared", 1.0)])

    validate_seeded_cache_snapshot(
        snapshot_root,
        destination,
        expected_source_build_id="gsr-build-1",
        target_skill_ids={"skill:shared", "skill:new"},
        protocol=FORMAL_BUILD_PROTOCOL,
    )

    target = json.loads(target_path.read_text(encoding="utf-8"))
    target["records"].append({"key": "bad", "skill_id": "skill:new"})
    _write_json(target_path, target)
    with pytest.raises(CacheSnapshotError, match="embedding"):
        validate_seeded_cache_snapshot(
            snapshot_root,
            destination,
            expected_source_build_id="gsr-build-1",
            target_skill_ids={"skill:shared", "skill:new"},
            protocol=FORMAL_BUILD_PROTOCOL,
        )


def test_seeded_embedding_validation_rejects_shared_matrix_row_drift(tmp_path: Path) -> None:
    source = _source_workspace(tmp_path)
    snapshot_root = tmp_path / "snapshot"
    create_cache_snapshot(
        source,
        snapshot_root,
        source_graph=GraphKind.G_SR,
        expected_build_id="gsr-build-1",
        protocol=FORMAL_BUILD_PROTOCOL,
    )
    destination = tmp_path / "G_SB-work"
    seed_cache_snapshot(
        snapshot_root,
        destination,
        expected_source_build_id="gsr-build-1",
        protocol=FORMAL_BUILD_PROTOCOL,
    )
    matrix = np.load(destination / "graph" / "embeddings.npy", mmap_mode="r+")
    matrix[0, 0] = 0.5
    matrix.flush()

    with pytest.raises(CacheSnapshotError, match="embedding cache entry drift"):
        validate_seeded_cache_snapshot(
            snapshot_root,
            destination,
            expected_source_build_id="gsr-build-1",
            target_skill_ids={"skill:shared"},
            protocol=FORMAL_BUILD_PROTOCOL,
        )


def test_load_cache_snapshot_rejects_embedding_matrix_drift(tmp_path: Path) -> None:
    source = _source_workspace(tmp_path)
    snapshot_root = tmp_path / "snapshot"
    create_cache_snapshot(
        source,
        snapshot_root,
        source_graph=GraphKind.G_SR,
        expected_build_id="gsr-build-1",
        protocol=FORMAL_BUILD_PROTOCOL,
    )
    matrix = np.load(snapshot_root / "graph" / "embeddings.npy", mmap_mode="r+")
    matrix[0, 0] = 0.5
    matrix.flush()

    with pytest.raises(CacheSnapshotError, match="digest"):
        load_cache_snapshot(snapshot_root, protocol=FORMAL_BUILD_PROTOCOL)


def test_cache_snapshot_rejects_missing_embedding_matrix(tmp_path: Path) -> None:
    source = _source_workspace(tmp_path)
    (source / "graph" / "embeddings.npy").unlink()

    with pytest.raises(CacheSnapshotError, match=r"embeddings\.npy"):
        create_cache_snapshot(
            source,
            tmp_path / "snapshot",
            source_graph=GraphKind.G_SR,
            expected_build_id="gsr-build-1",
            protocol=FORMAL_BUILD_PROTOCOL,
        )


def test_cache_snapshot_rejects_uncompacted_checkpoint_directory(tmp_path: Path) -> None:
    source = _source_workspace(tmp_path)
    checkpoint = source / "cache" / "contracts.checkpoints"
    checkpoint.mkdir()
    _write_json(checkpoint / "00000001.json", {"pending": {"skill_id": "x"}})

    with pytest.raises(CacheSnapshotError, match="checkpoint"):
        create_cache_snapshot(
            source,
            tmp_path / "snapshot",
            source_graph=GraphKind.G_SR,
            expected_build_id="gsr-build-1",
            protocol=FORMAL_BUILD_PROTOCOL,
        )


def test_load_cache_snapshot_rejects_copied_file_drift(tmp_path: Path) -> None:
    source = _source_workspace(tmp_path)
    snapshot_root = tmp_path / "snapshot"
    create_cache_snapshot(
        source,
        snapshot_root,
        source_graph=GraphKind.G_SR,
        expected_build_id="gsr-build-1",
        protocol=FORMAL_BUILD_PROTOCOL,
    )
    (snapshot_root / "cache" / "contracts.json").write_text("{}\n", encoding="utf-8")

    with pytest.raises(CacheSnapshotError, match="digest"):
        load_cache_snapshot(snapshot_root, protocol=FORMAL_BUILD_PROTOCOL)


def test_seed_cache_snapshot_rejects_protocol_or_parent_mismatch(tmp_path: Path) -> None:
    source = _source_workspace(tmp_path)
    snapshot_root = tmp_path / "snapshot"
    create_cache_snapshot(
        source,
        snapshot_root,
        source_graph=GraphKind.G_SR,
        expected_build_id="gsr-build-1",
        protocol=FORMAL_BUILD_PROTOCOL,
    )

    with pytest.raises(CacheSnapshotError, match="source build"):
        seed_cache_snapshot(
            snapshot_root,
            tmp_path / "wrong-parent",
            expected_source_build_id="other-build",
            protocol=FORMAL_BUILD_PROTOCOL,
        )

    manifest_path = snapshot_root / "cache_snapshot.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["protocol"]["contract_prompt"]["fingerprint"] = "sha256:" + "0" * 64
    manifest_path.write_text(json.dumps(manifest) + "\n", encoding="utf-8")
    with pytest.raises(CacheSnapshotError, match="protocol"):
        load_cache_snapshot(snapshot_root, protocol=FORMAL_BUILD_PROTOCOL)


def test_seed_cache_snapshot_refuses_existing_target_file(tmp_path: Path) -> None:
    source = _source_workspace(tmp_path)
    snapshot_root = tmp_path / "snapshot"
    create_cache_snapshot(
        source,
        snapshot_root,
        source_graph=GraphKind.G_SR,
        expected_build_id="gsr-build-1",
        protocol=FORMAL_BUILD_PROTOCOL,
    )
    destination = tmp_path / "destination"
    _write_json(destination / "cache" / "contracts.json", {})

    with pytest.raises(CacheSnapshotError, match="already exists"):
        seed_cache_snapshot(
            snapshot_root,
            destination,
            expected_source_build_id="gsr-build-1",
            protocol=FORMAL_BUILD_PROTOCOL,
        )


def test_ensure_cache_snapshot_reuses_only_an_exact_source_snapshot(tmp_path: Path) -> None:
    source = _source_workspace(tmp_path)
    destination = tmp_path / "snapshot"
    first = ensure_cache_snapshot(
        source,
        destination,
        expected_build_id="gsr-build-1",
        protocol=FORMAL_BUILD_PROTOCOL,
    )
    second = ensure_cache_snapshot(
        source,
        destination,
        expected_build_id="gsr-build-1",
        protocol=FORMAL_BUILD_PROTOCOL,
    )

    assert first.reused is False
    assert second.reused is True
    assert second.snapshot.snapshot_sha256 == first.snapshot.snapshot_sha256

    (source / "wiki" / "index.md").write_text("drift\n", encoding="utf-8")
    with pytest.raises(CacheSnapshotError, match="source workspace"):
        ensure_cache_snapshot(
            source,
            destination,
            expected_build_id="gsr-build-1",
            protocol=FORMAL_BUILD_PROTOCOL,
        )


def test_ensure_cache_snapshot_rejects_source_cache_drift(tmp_path: Path) -> None:
    source = _source_workspace(tmp_path)
    destination = tmp_path / "snapshot"
    ensure_cache_snapshot(
        source,
        destination,
        expected_build_id="gsr-build-1",
        protocol=FORMAL_BUILD_PROTOCOL,
    )
    contracts_path = source / "cache" / "contracts.json"
    contracts = json.loads(contracts_path.read_text(encoding="utf-8"))
    contracts["new-cache-key"] = {"skill_id": "skill:new"}
    _write_json(contracts_path, contracts)

    with pytest.raises(CacheSnapshotError, match="source workspace"):
        ensure_cache_snapshot(
            source,
            destination,
            expected_build_id="gsr-build-1",
            protocol=FORMAL_BUILD_PROTOCOL,
        )

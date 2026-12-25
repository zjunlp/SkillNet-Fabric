from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections.abc import Callable
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from skillfabric.graph.semantic.models import EmbeddingRecord
from skillfabric.wiki.pages import slug

import skillfabric_experiments.skillrouter.graph as graph_module
from skillfabric_experiments.graph_build.large_scale.embedding_store import (
    write_binary_embedding_store,
)
from skillfabric_experiments.skillrouter.graph import (
    GraphExpectations,
    GraphValidationReport,
    validate_graph_workspace,
)
from skillfabric_experiments.skillrouter.identity import IdentityMap, IdentityReport

ALPHA_ID = "skill:alpha-1111111111111111"
BETA_ID = "skill:beta-2222222222222222"
ALPHA_HASH = "a" * 64
BETA_HASH = "b" * 64


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(payload, dict)
    return payload


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _identity_map() -> IdentityMap:
    report = IdentityReport(
        base_index_records=2,
        gold_index_records=0,
        index_records=2,
        unique_content_hashes=2,
        graph_ids=2,
        source_identities=2,
        hard_pool_ids=2,
        complete_hard_pool_closure=True,
        base_index_sha256="1" * 64,
        gold_index_sha256="2" * 64,
        manifests_sha256="3" * 64,
        mapping_sha256="4" * 64,
        snapshot_sha256="5" * 64,
    )
    return IdentityMap(
        graph_to_source={ALPHA_ID: "pool/alpha", BETA_ID: "gt/beta"},
        source_to_graph={"pool/alpha": ALPHA_ID, "gt/beta": BETA_ID},
        content_hash_by_graph_id={ALPHA_ID: ALPHA_HASH, BETA_ID: BETA_HASH},
        report=report,
    )


def _node(skill_id: str, content_hash: str, *, raw: bool) -> dict[str, Any]:
    name = skill_id.removeprefix("skill:").rsplit("-", 1)[0]
    result: dict[str, Any] = {
        "id": skill_id,
        "type": "skill",
        "name": name,
        "description": f"Description for {name}.",
        "content_hash": content_hash,
    }
    if raw:
        result["raw_text"] = f"# {name.title()}\n"
    return result


def _evidence(skill_id: str) -> dict[str, Any]:
    return {"skill": skill_id, "line": 1, "text": "source evidence"}


def _contract(skill_id: str, content_hash: str) -> dict[str, Any]:
    return {
        "skill_id": skill_id,
        "content_hash": content_hash,
        "capability": f"Route {skill_id}.",
        "when_to_use": "Use for the matching task.",
        "requires": [],
        "produces": [],
        "tools": [],
        "evidence": [_evidence(skill_id)],
    }


def _decision() -> dict[str, Any]:
    return {
        "candidate": {
            "skill_a": ALPHA_ID,
            "skill_b": BETA_ID,
            "hits": [
                {
                    "channel": "handoff",
                    "query_skill": ALPHA_ID,
                    "matched_skill": BETA_ID,
                    "rank": 1,
                    "query_field": "produces:file",
                    "matched_field": "requires:file",
                    "evidence": [_evidence(ALPHA_ID), _evidence(BETA_ID)],
                }
            ],
        },
        "relation": "depend_on",
        "source_skill": ALPHA_ID,
        "target_skill": BETA_ID,
        "confidence": 0.9,
        "reason": "Alpha hands its output to beta.",
        "evidence": [_evidence(ALPHA_ID), _evidence(BETA_ID)],
    }


def _embedding(skill_id: str, *, key: str) -> dict[str, Any]:
    return {
        "key": key,
        "skill_id": skill_id,
        "kind": "skill",
        "field_name": "",
        "text_hash": "c" * 64,
        "vector": [1.0, *([0.0] * 1023)],
    }


def _summary(build_id: str) -> dict[str, Any]:
    return {
        "build_id": build_id,
        "skill_count": 2,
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
            "embedded_record_count": 2,
            "candidate_pair_count": 1,
        },
    }


def _write_workspace(tmp_path: Path) -> tuple[Path, IdentityMap]:
    root = tmp_path / "workspace"
    build_id = "build-123"
    graph_nodes = [
        _node(ALPHA_ID, ALPHA_HASH, raw=False),
        _node(BETA_ID, BETA_HASH, raw=False),
    ]
    registry_nodes = [
        _node(ALPHA_ID, ALPHA_HASH, raw=True),
        _node(BETA_ID, BETA_HASH, raw=True),
    ]
    edge = {
        "source": ALPHA_ID,
        "target": BETA_ID,
        "type": "depend_on",
        "confidence": 0.9,
        "evidence": [_evidence(ALPHA_ID), _evidence(BETA_ID)],
        "reason": "Alpha hands its output to beta.",
    }
    _write_json(
        root / "status.json",
        {"state": "ready", "stage": "complete", "build_id": build_id},
    )
    _write_json(
        root / "graph" / "graph.json",
        {"build_id": build_id, "nodes": graph_nodes, "edges": [edge]},
    )
    _write_jsonl(root / "graph" / "registry.jsonl", registry_nodes)
    _write_jsonl(
        root / "graph" / "contracts.jsonl",
        [_contract(ALPHA_ID, ALPHA_HASH), _contract(BETA_ID, BETA_HASH)],
    )
    _write_jsonl(root / "graph" / "relation_decisions.jsonl", [_decision()])
    write_binary_embedding_store(
        root / "graph" / "embeddings.json",
        model_id="openai/bge-m3",
        dimension=1024,
        records=[
            EmbeddingRecord(
                key=f"skill:{skill_id}",
                skill_id=skill_id,
                kind="skill",
                field_name="",
                text_hash="c" * 64,
                vector=(1.0, *([0.0] * 1023)),
            )
            for skill_id in (ALPHA_ID, BETA_ID)
        ],
    )
    database = root / "graph" / "bm25.sqlite"
    with sqlite3.connect(database) as connection:
        connection.execute(
            "CREATE VIRTUAL TABLE skills_fts USING "
            "fts5(skill_id UNINDEXED, name, description, body)"
        )
        connection.executemany(
            "INSERT INTO skills_fts(skill_id, name, description, body) VALUES (?, ?, ?, ?)",
            [(ALPHA_ID, "alpha", "alpha", "alpha"), (BETA_ID, "beta", "beta", "beta")],
        )
    _write_json(root / "reports" / "build_summary.json", _summary(build_id))
    _write_json(root / "wiki" / "index.md", {"fixture": True})
    for skill_id in (ALPHA_ID, BETA_ID):
        filename = f"{slug(skill_id)}.md"
        (root / "wiki" / "skills" / "cards").mkdir(parents=True, exist_ok=True)
        (root / "wiki" / "skills" / "sources").mkdir(parents=True, exist_ok=True)
        (root / "wiki" / "skills" / "cards" / filename).write_text(
            f"# Card {skill_id}\n", encoding="utf-8"
        )
        (root / "wiki" / "skills" / "sources" / filename).write_text(
            f"# Source {skill_id}\n", encoding="utf-8"
        )
    return root, _identity_map()


def _validate(root: Path, identities: IdentityMap) -> GraphValidationReport:
    return validate_graph_workspace(
        root,
        identities,
        expectations=GraphExpectations(expected_skill_count=2),
    )


def _workspace_snapshot(root: Path) -> dict[str, tuple[int, int, bytes | None]]:
    paths = [root, *sorted(root.rglob("*"))]
    return {
        path.relative_to(root).as_posix() or ".": (
            path.lstat().st_mode,
            path.lstat().st_mtime_ns,
            path.read_bytes() if path.is_file() else None,
        )
        for path in paths
    }


def test_graph_expectations_are_optional_constraints() -> None:
    expectations = GraphExpectations(expected_skill_count=2)

    assert expectations.expected_skill_count == 2
    assert GraphExpectations().expected_skill_count is None
    with pytest.raises(FrozenInstanceError):
        expectations.expected_skill_count = 3  # type: ignore[misc]
    with pytest.raises(ValueError, match="expected_skill_count"):
        GraphExpectations(expected_skill_count=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="expected_skill_count"):
        GraphExpectations(expected_skill_count=-1)
    with pytest.raises(ValueError, match="embedding_model"):
        GraphExpectations(embedding_model="")
    with pytest.raises(ValueError, match="embedding_dimension"):
        GraphExpectations(embedding_dimension=0)


def test_valid_workspace_returns_json_safe_report_without_writes(tmp_path: Path) -> None:
    root, identities = _write_workspace(tmp_path)
    before = _workspace_snapshot(root)

    report = _validate(root, identities)

    assert _workspace_snapshot(root) == before
    assert report.build_id == "build-123"
    assert report.node_count == 2
    assert report.edge_count == 1
    assert report.contract_count == 2
    assert report.relation_decision_count == 1
    assert report.embedding_record_count == 2
    assert report.wiki_page_count == 5
    assert report.wiki_skill_card_count == 2
    assert report.wiki_source_page_count == 2
    assert report.builder_model == "gpt-5.6-luna"
    assert report.builder_provider_model == "openai/responses/gpt-5.6-luna"
    assert report.builder_reasoning_effort == "medium"
    assert report.embedding_model == "openai/bge-m3"
    assert report.embedding_dimension == 1024
    assert re.fullmatch(r"[0-9a-f]{64}", report.workspace_sha256)
    assert report.to_dict()["integrity"]["workspace_sha256"] == report.workspace_sha256
    json.dumps(report.to_dict(), allow_nan=False)
    with pytest.raises(FrozenInstanceError):
        report.node_count = 3  # type: ignore[misc]


def test_graph_validation_accepts_configured_builder_and_embedding(tmp_path: Path) -> None:
    root, identities = _write_workspace(tmp_path)
    summary_path = root / "reports" / "build_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["builder"] = {
        "model": "custom-builder",
        "provider_model": "openai/responses/custom-builder",
        "reasoning_effort": "high",
    }
    _write_json(summary_path, summary)

    report = validate_graph_workspace(
        root,
        identities,
        expectations=GraphExpectations(
            expected_skill_count=2,
            embedding_model="openai/bge-m3",
            embedding_dimension=1024,
        ),
    )

    assert report.builder_model == "custom-builder"


@pytest.mark.parametrize(
    "relative_path",
    [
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
    ],
)
def test_every_required_artifact_must_exist(tmp_path: Path, relative_path: str) -> None:
    root, identities = _write_workspace(tmp_path)
    (root / relative_path).unlink()

    with pytest.raises(FileNotFoundError, match=re.escape(Path(relative_path).name)):
        _validate(root, identities)


def test_missing_workspace_is_not_created(tmp_path: Path) -> None:
    root = tmp_path / "missing"

    with pytest.raises(FileNotFoundError, match="workspace"):
        _validate(root, _identity_map())

    assert not root.exists()


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda payload: payload.update(extra=True), "canonical fields"),
        (lambda payload: payload.update(state="building"), "ready"),
        (lambda payload: payload.update(stage="graph"), "ready"),
        (lambda payload: payload.update(build_id=""), "build_id"),
    ],
)
def test_status_is_exact_and_ready(
    tmp_path: Path,
    mutation: Callable[[dict[str, Any]], None],
    message: str,
) -> None:
    root, identities = _write_workspace(tmp_path)
    path = root / "status.json"
    payload = _read_json(path)
    mutation(payload)
    _write_json(path, payload)

    with pytest.raises(ValueError, match=message):
        _validate(root, identities)


def test_status_rejects_duplicate_json_keys(tmp_path: Path) -> None:
    root, identities = _write_workspace(tmp_path)
    (root / "status.json").write_text(
        '{"state":"ready","stage":"complete","build_id":"build-123","build_id":"build-other"}\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=r"duplicate JSON key.*build_id"):
        _validate(root, identities)


@pytest.mark.parametrize("artifact", ["graph/graph.json", "graph/embeddings.json"])
def test_json_artifacts_reject_nested_duplicate_keys(tmp_path: Path, artifact: str) -> None:
    root, identities = _write_workspace(tmp_path)
    path = root / artifact
    text = path.read_text(encoding="utf-8")
    if artifact.endswith("graph.json"):
        text = text.replace('"build_id": "build-123"', '"build_id":"first","build_id":"second"')
    else:
        text = text.replace('"model_id":"openai/bge-m3"', '"model_id":"a","model_id":"b"')
    path.write_text(text, encoding="utf-8")

    with pytest.raises(ValueError, match=r"duplicate.*key"):
        _validate(root, identities)


def test_graph_uses_product_schema_and_matches_status_and_identity(tmp_path: Path) -> None:
    root, identities = _write_workspace(tmp_path)
    path = root / "graph" / "graph.json"
    payload = _read_json(path)
    payload["build_id"] = "build-other"
    _write_json(path, payload)
    with pytest.raises(ValueError, match="build_id"):
        _validate(root, identities)

    payload["build_id"] = "build-123"
    payload["nodes"][0]["content_hash"] = "f" * 64
    _write_json(path, payload)
    with pytest.raises(ValueError, match="identity"):
        _validate(root, identities)

    payload["nodes"][0]["content_hash"] = ALPHA_HASH
    payload["nodes"][0]["unexpected"] = True
    _write_json(path, payload)
    with pytest.raises(ValueError, match="graph"):
        _validate(root, identities)


@pytest.mark.parametrize(
    "field_path",
    [("source",), ("target",), ("evidence", 0, "skill")],
)
def test_graph_edges_close_over_identity_ids(
    tmp_path: Path, field_path: tuple[object, ...]
) -> None:
    root, identities = _write_workspace(tmp_path)
    path = root / "graph" / "graph.json"
    payload = _read_json(path)
    target: Any = payload["edges"][0]
    for key in field_path[:-1]:
        target = target[key]
    target[field_path[-1]] = "skill:unknown"
    _write_json(path, payload)

    with pytest.raises(ValueError, match="edge"):
        _validate(root, identities)


def test_registry_uses_skillnode_schema_and_exact_identity_manifest(tmp_path: Path) -> None:
    root, identities = _write_workspace(tmp_path)
    path = root / "graph" / "registry.jsonl"
    records = _read_jsonl(path)
    records[0]["content_hash"] = "f" * 64
    _write_jsonl(path, records)
    with pytest.raises(ValueError, match=r"registry.*identity"):
        _validate(root, identities)

    records[0]["content_hash"] = ALPHA_HASH
    records[0]["unexpected"] = True
    _write_jsonl(path, records)
    with pytest.raises(ValueError, match="registry"):
        _validate(root, identities)


def test_registry_jsonl_rejects_duplicate_keys_and_ids(tmp_path: Path) -> None:
    root, identities = _write_workspace(tmp_path)
    path = root / "graph" / "registry.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    lines[0] = lines[0].replace(
        f'"id": "{ALPHA_ID}"',
        f'"id":"{ALPHA_ID}","id":"{BETA_ID}"',
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"duplicate JSON key.*id"):
        _validate(root, identities)

    _write_jsonl(path, [_node(ALPHA_ID, ALPHA_HASH, raw=True)] * 2)
    with pytest.raises(ValueError, match=r"duplicate.*registry"):
        _validate(root, identities)


@pytest.mark.parametrize("drift", ["missing", "duplicate", "hash"])
def test_contracts_use_product_schema_and_cover_each_identity_once(
    tmp_path: Path,
    drift: str,
) -> None:
    root, identities = _write_workspace(tmp_path)
    path = root / "graph" / "contracts.jsonl"
    records = _read_jsonl(path)
    if drift == "missing":
        records.pop()
    elif drift == "duplicate":
        records[1] = records[0]
    else:
        records[0]["content_hash"] = "f" * 64
    _write_jsonl(path, records)

    with pytest.raises(ValueError, match="contract"):
        _validate(root, identities)


def test_contract_jsonl_rejects_duplicate_keys(tmp_path: Path) -> None:
    root, identities = _write_workspace(tmp_path)
    path = root / "graph" / "contracts.jsonl"
    text = path.read_text(encoding="utf-8").replace(
        '"capability":', '"capability":"first","capability":', 1
    )
    path.write_text(text, encoding="utf-8")

    with pytest.raises(ValueError, match=r"duplicate JSON key.*capability"):
        _validate(root, identities)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda row: row.update(extra=True),
        lambda row: row["candidate"].update(extra=True),
        lambda row: row["candidate"]["hits"][0].update(extra=True),
        lambda row: row["candidate"].update(skill_a="skill:unknown"),
        lambda row: row["candidate"]["hits"][0].update(query_skill="skill:unknown"),
        lambda row: row.update(source_skill="skill:unknown"),
        lambda row: row["evidence"][0].update(skill="skill:unknown"),
    ],
)
def test_relation_decisions_are_canonical_and_closed(
    tmp_path: Path,
    mutation: Callable[[dict[str, Any]], None],
) -> None:
    root, identities = _write_workspace(tmp_path)
    path = root / "graph" / "relation_decisions.jsonl"
    records = _read_jsonl(path)
    mutation(records[0])
    _write_jsonl(path, records)

    with pytest.raises(ValueError, match="relation"):
        _validate(root, identities)


def test_relation_decisions_reject_duplicate_json_keys(tmp_path: Path) -> None:
    root, identities = _write_workspace(tmp_path)
    path = root / "graph" / "relation_decisions.jsonl"
    text = path.read_text(encoding="utf-8").replace(
        '"relation": "depend_on"',
        '"relation":"none","relation":"depend_on"',
        1,
    )
    path.write_text(text, encoding="utf-8")

    with pytest.raises(ValueError, match=r"duplicate JSON key.*relation"):
        _validate(root, identities)


@pytest.mark.parametrize("drift", ["missing-table", "count", "distinct"])
def test_bm25_is_opened_read_only_and_exactly_covers_identity_ids(
    tmp_path: Path,
    drift: str,
) -> None:
    root, identities = _write_workspace(tmp_path)
    path = root / "graph" / "bm25.sqlite"
    with sqlite3.connect(path) as connection:
        if drift == "missing-table":
            connection.execute("DROP TABLE skills_fts")
        elif drift == "count":
            connection.execute("DELETE FROM skills_fts WHERE skill_id = ?", (BETA_ID,))
        else:
            connection.execute("DELETE FROM skills_fts WHERE skill_id = ?", (BETA_ID,))
            connection.execute(
                "INSERT INTO skills_fts(skill_id, name, description, body) VALUES (?, ?, ?, ?)",
                (ALPHA_ID, "alpha2", "alpha2", "alpha2"),
            )

    with pytest.raises(ValueError, match="BM25"):
        _validate(root, identities)
    assert not Path(f"{path}-journal").exists()
    assert not Path(f"{path}-wal").exists()


@pytest.mark.parametrize(
    "mutation",
    [
        lambda payload: payload.update(extra=True),
        lambda payload: payload.update(model_id="other"),
        lambda payload: payload.update(dimension=3),
        lambda payload: payload["records"][0].update(extra=True),
        lambda payload: payload["records"][0].update(vector=[1.0]),
        lambda payload: payload["records"][0].update(vector=[float("nan")] * 1024),
        lambda payload: payload["records"][0].update(vector=[0.0] * 1024),
        lambda payload: payload["records"][1].update(key=payload["records"][0]["key"]),
        lambda payload: payload["records"].pop(),
        lambda payload: payload["records"].append(
            {
                **_embedding("skill:unknown", key="requires:unknown:x"),
                "kind": "requires",
                "field_name": "x",
            }
        ),
    ],
)
def test_embeddings_are_strict_finite_and_cover_graph_skills_once(
    tmp_path: Path,
    mutation: Callable[[dict[str, Any]], None],
) -> None:
    root, identities = _write_workspace(tmp_path)
    path = root / "graph" / "embeddings.json"
    payload = _read_json(path)
    mutation(payload)
    _write_json(path, payload)

    with pytest.raises(ValueError, match="embedding"):
        _validate(root, identities)


def test_binary_embedding_matrix_drift_is_rejected(tmp_path: Path) -> None:
    root, identities = _write_workspace(tmp_path)
    matrix = np.load(root / "graph" / "embeddings.npy", mmap_mode="r+")
    matrix[0, 0] = np.nan
    matrix.flush()

    with pytest.raises(ValueError, match="embedding"):
        _validate(root, identities)


def test_legacy_inline_vector_embedding_store_is_rejected(tmp_path: Path) -> None:
    root, identities = _write_workspace(tmp_path)
    _write_json(
        root / "graph" / "embeddings.json",
        {
            "model_id": "openai/bge-m3",
            "dimension": 1024,
            "records": [_embedding(ALPHA_ID, key=f"skill:{ALPHA_ID}")],
        },
    )

    with pytest.raises(ValueError, match="binary embedding"):
        _validate(root, identities)


def test_embeddings_use_binary_store_loader_instead_of_graph_json_loader(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, identities = _write_workspace(tmp_path)
    original = graph_module._load_json_object

    def reject_bulk_embedding_load(
        workspace: Path,
        relative: str,
        artifacts: dict[str, str],
    ) -> dict[str, Any]:
        if relative == "graph/embeddings.json":
            raise AssertionError("embedding store must not use the bulk JSON loader")
        return original(workspace, relative, artifacts)

    monkeypatch.setattr(graph_module, "_load_json_object", reject_bulk_embedding_load)

    report = _validate(root, identities)

    assert report.embedding_record_count == 2


@pytest.mark.parametrize(
    "duplicate",
    [
        '"model_id":"wrong","model_id":"openai/bge-m3"',
        '"key":"wrong","key":"skill:skill:alpha-1111111111111111"',
    ],
)
def test_binary_embedding_metadata_rejects_duplicate_json_keys(
    tmp_path: Path,
    duplicate: str,
) -> None:
    root, identities = _write_workspace(tmp_path)
    path = root / "graph" / "embeddings.json"
    text = path.read_text(encoding="utf-8")
    if duplicate.startswith('"model_id"'):
        text = text.replace('"model_id":"openai/bge-m3"', duplicate, 1)
    else:
        text = text.replace('"key":"skill:skill:alpha-1111111111111111"', duplicate, 1)
    path.write_text(text, encoding="utf-8")

    with pytest.raises(ValueError, match=r"duplicate.*key"):
        _validate(root, identities)


def test_binary_embedding_metadata_accepts_canonical_fields_in_any_json_order(
    tmp_path: Path,
) -> None:
    root, identities = _write_workspace(tmp_path)
    path = root / "graph" / "embeddings.json"
    payload = _read_json(path)
    records_first = {
        "records": payload["records"],
        "model_id": payload["model_id"],
        "dimension": payload["dimension"],
        "dtype": payload["dtype"],
        "matrix_file": payload["matrix_file"],
    }
    _write_json(path, records_first)

    report = _validate(root, identities)

    assert report.embedding_record_count == 2


def test_streamed_embedding_digest_covers_the_exact_file_bytes(tmp_path: Path) -> None:
    root, identities = _write_workspace(tmp_path)
    path = root / "graph" / "embeddings.json"

    report = _validate(root, identities)

    artifacts = dict(report.artifact_sha256)
    assert artifacts["graph/embeddings.json"] == hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("corruption", ["invalid-utf8", "truncated", "trailing"])
def test_streamed_embeddings_reject_invalid_file_boundaries(
    tmp_path: Path,
    corruption: str,
) -> None:
    root, identities = _write_workspace(tmp_path)
    path = root / "graph" / "embeddings.json"
    content = path.read_bytes()
    if corruption == "invalid-utf8":
        content += b"\xff"
    elif corruption == "truncated":
        content = content[:-8]
    else:
        content += b"true\n"
    path.write_bytes(content)

    with pytest.raises(ValueError, match=r"embedding|UTF-8|JSON"):
        _validate(root, identities)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda payload: payload.update(build_id="other"),
        lambda payload: payload.update(skill_count=3),
        lambda payload: payload["builder"].update(extra=True),
    ],
)
def test_build_summary_binds_build_count_and_canonical_fields(
    tmp_path: Path,
    mutation: Callable[[dict[str, Any]], None],
) -> None:
    root, identities = _write_workspace(tmp_path)
    path = root / "reports" / "build_summary.json"
    payload = _read_json(path)
    mutation(payload)
    _write_json(path, payload)

    with pytest.raises(ValueError, match=r"summary|builder|embedding"):
        _validate(root, identities)


def test_build_summary_allows_embedding_runtime_tuning_changes(tmp_path: Path) -> None:
    root, identities = _write_workspace(tmp_path)
    path = root / "reports" / "build_summary.json"
    payload = _read_json(path)
    payload["embedding"].update(
        batch_size=64,
        concurrency=16,
        timeout_seconds=60.0,
        max_retries=9,
    )
    _write_json(path, payload)

    assert _validate(root, identities).embedding_record_count == 2


@pytest.mark.parametrize("drift", ["missing-card", "missing-source", "extra-card"])
def test_wiki_has_exact_slugged_card_and_source_sets(
    tmp_path: Path,
    drift: str,
) -> None:
    root, identities = _write_workspace(tmp_path)
    if drift == "missing-card":
        (root / "wiki" / "skills" / "cards" / f"{slug(ALPHA_ID)}.md").unlink()
    elif drift == "missing-source":
        (root / "wiki" / "skills" / "sources" / f"{slug(ALPHA_ID)}.md").unlink()
    elif drift == "extra-card":
        (root / "wiki" / "skills" / "cards" / "extra.md").write_text("extra\n")
    with pytest.raises((FileNotFoundError, ValueError), match=r"wiki|Wiki"):
        _validate(root, identities)


@pytest.mark.parametrize("relative_path", ["status.json", "graph/graph.json", "wiki/skills/cards"])
def test_critical_artifacts_and_directories_may_not_be_symlinks(
    tmp_path: Path,
    relative_path: str,
) -> None:
    root, identities = _write_workspace(tmp_path)
    path = root / relative_path
    replacement = tmp_path / f"replacement-{path.name}"
    path.rename(replacement)
    path.symlink_to(replacement, target_is_directory=replacement.is_dir())

    with pytest.raises(ValueError, match="symlink"):
        _validate(root, identities)


def test_workspace_itself_may_not_be_a_symlink(tmp_path: Path) -> None:
    root, identities = _write_workspace(tmp_path)
    target = tmp_path / "real-workspace"
    root.rename(target)
    root.symlink_to(target, target_is_directory=True)

    with pytest.raises(ValueError, match="symlink"):
        _validate(root, identities)

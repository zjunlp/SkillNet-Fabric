from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from skillfabric_experiments.skillsbench.corpus import load_corpus_manifest

BASE_ID = "skill:base-a-1111111111111111"
OVERLAY_ID = "skill:overlay-b-2222222222222222"


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _nodes() -> dict[str, str]:
    return {BASE_ID: "a" * 64, OVERLAY_ID: "b" * 64}


def _manifest(nodes: object) -> dict[str, object]:
    return {
        "schema_version": 1,
        "corpus_id": "skillsbench@1.1",
        "skill_count": 2,
        "included_layers": ["registry-base", "skillsbench-v1.1-gold"],
        "excluded_layers": ["skillrouter-gold"],
        "nodes": nodes,
    }


def _canonical_sha256(value: object) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


def test_loads_inline_nodes() -> None:
    manifest = load_corpus_manifest(_manifest(_nodes()))

    assert dict(manifest.nodes) == _nodes()
    assert manifest.skill_count == 2
    assert manifest.nodes_sha256.startswith("sha256:")
    assert manifest.manifest_sha256.startswith("sha256:")


def test_corpus_identity_matches_graphbuild_canonical_node_records() -> None:
    manifest = load_corpus_manifest(_manifest(_nodes()))
    nodes_sha256 = _canonical_sha256(
        [
            {"id": node_id, "content_hash": content_hash}
            for node_id, content_hash in _nodes().items()
        ]
    )

    assert manifest.nodes_sha256 == nodes_sha256
    assert manifest.manifest_sha256 == _canonical_sha256(
        {
            "schema_version": 1,
            "corpus_id": "skillsbench@1.1",
            "skill_count": 2,
            "included_layers": ["registry-base", "skillsbench-v1.1-gold"],
            "excluded_layers": ["skillrouter-gold"],
            "nodes_sha256": nodes_sha256,
        }
    )


def test_loads_and_verifies_external_jsonl(tmp_path: Path) -> None:
    nodes_path = tmp_path / "nodes.jsonl"
    nodes_path.write_text(
        "".join(
            json.dumps({"id": node_id, "content_hash": digest}, sort_keys=True) + "\n"
            for node_id, digest in _nodes().items()
        ),
        encoding="utf-8",
    )
    manifest_path = tmp_path / "corpus.json"
    _write_json(
        manifest_path,
        _manifest(
            {
                "format": "jsonl",
                "path": nodes_path.name,
                "records": 2,
                "sha256": "sha256:" + hashlib.sha256(nodes_path.read_bytes()).hexdigest(),
            }
        ),
    )

    assert dict(load_corpus_manifest(manifest_path).nodes) == _nodes()


def test_external_jsonl_rejects_digest_mismatch(tmp_path: Path) -> None:
    nodes_path = tmp_path / "nodes.jsonl"
    nodes_path.write_text(
        json.dumps({"id": BASE_ID, "content_hash": "a" * 64}) + "\n",
        encoding="utf-8",
    )
    manifest_path = tmp_path / "corpus.json"
    _write_json(
        manifest_path,
        {
            **_manifest(
                {
                    "format": "jsonl",
                    "path": nodes_path.name,
                    "records": 1,
                    "sha256": "sha256:" + "0" * 64,
                }
            ),
            "skill_count": 1,
        },
    )

    with pytest.raises(ValueError, match="sha256 does not match"):
        load_corpus_manifest(manifest_path)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("corpus_id", "other@1", "corpus_id"),
        ("skill_count", 3, "contains 2 nodes"),
        ("included_layers", ["base", "base"], "duplicates"),
    ],
)
def test_rejects_inconsistent_manifest(
    field: str,
    value: object,
    message: str,
) -> None:
    payload = _manifest(_nodes())
    payload[field] = value

    with pytest.raises(ValueError, match=message):
        load_corpus_manifest(payload)

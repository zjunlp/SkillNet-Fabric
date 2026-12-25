from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from skillfabric_experiments.core.artifacts import (
    atomic_write_bytes,
    atomic_write_json,
    atomic_write_jsonl,
    atomic_write_text,
    canonical_json_bytes,
    canonical_json_sha256,
    is_sha256_digest,
    json_bytes,
    write_immutable_bytes,
)


def test_hex_file_and_tree_digests_are_stable_and_symlink_safe(tmp_path: Path) -> None:
    from skillfabric_experiments.core.artifacts import file_sha256_hex, tree_sha256_hex

    root = tmp_path / "tree"
    (root / "nested").mkdir(parents=True)
    (root / "a.txt").write_bytes(b"alpha")
    (root / "nested" / "b.txt").write_bytes(b"beta")

    assert file_sha256_hex(root / "a.txt") == hashlib.sha256(b"alpha").hexdigest()
    first = tree_sha256_hex(root)
    assert tree_sha256_hex(root) == first

    (root / "nested" / "b.txt").write_bytes(b"changed")
    assert tree_sha256_hex(root) != first


def test_canonical_json_is_stable_across_mapping_order() -> None:
    first = {"b": [2, 1], "a": {"value": True}}
    second = {"a": {"value": True}, "b": [2, 1]}

    encoded = canonical_json_bytes(first)

    assert encoded == canonical_json_bytes(second)
    assert encoded == b'{"a":{"value":true},"b":[2,1]}'
    assert canonical_json_sha256(first) == f"sha256:{hashlib.sha256(encoded).hexdigest()}"


def test_pretty_json_bytes_are_stable_and_newline_terminated() -> None:
    assert json_bytes({"b": 2, "a": 1}) == b'{\n  "a": 1,\n  "b": 2\n}\n'


def test_atomic_write_json_replaces_complete_document(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "result.json"
    atomic_write_json(target, {"state": "running"})

    atomic_write_json(target, {"state": "complete", "count": 3})

    assert json.loads(target.read_text(encoding="utf-8")) == {
        "state": "complete",
        "count": 3,
    }
    assert list(target.parent.glob(f".{target.name}.*.tmp")) == []


def test_atomic_write_json_preserves_existing_file_when_encoding_fails(
    tmp_path: Path,
) -> None:
    target = tmp_path / "result.json"
    atomic_write_json(target, {"state": "complete"})

    with pytest.raises(TypeError):
        atomic_write_json(target, {"invalid": object()})

    assert json.loads(target.read_text(encoding="utf-8")) == {"state": "complete"}
    assert list(tmp_path.glob(f".{target.name}.*.tmp")) == []


def test_atomic_write_jsonl_publishes_one_record_per_line(tmp_path: Path) -> None:
    target = tmp_path / "records.jsonl"

    atomic_write_jsonl(target, ({"id": 1}, {"id": 2}))

    assert target.read_text(encoding="utf-8").splitlines() == [
        '{"id":1}',
        '{"id":2}',
    ]


def test_atomic_byte_and_text_writers_replace_complete_artifacts(tmp_path: Path) -> None:
    binary = tmp_path / "nested" / "artifact.bin"
    text = tmp_path / "nested" / "artifact.txt"

    atomic_write_bytes(binary, b"first")
    atomic_write_bytes(binary, b"second")
    atomic_write_text(text, "one")
    atomic_write_text(text, "two")

    assert binary.read_bytes() == b"second"
    assert text.read_text(encoding="utf-8") == "two"


def test_immutable_writer_is_idempotent_and_rejects_drift(tmp_path: Path) -> None:
    target = tmp_path / "manifest.bin"

    assert write_immutable_bytes(target, b"stable") is True
    assert write_immutable_bytes(target, b"stable") is False

    with pytest.raises(FileExistsError, match="differs"):
        write_immutable_bytes(target, b"changed")
    assert target.read_bytes() == b"stable"


def test_manifest_digest_requires_a_lowercase_prefixed_sha256() -> None:
    raw = "ab" * 32
    assert is_sha256_digest(f"sha256:{raw}")
    for invalid in (raw, f"sha256:{raw.upper()}", f"sha256:{raw}\n", "sha256:", None):
        assert not is_sha256_digest(invalid)


@pytest.mark.parametrize("competing_data", [b"same", b"different"])
def test_immutable_writer_checks_concurrent_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, competing_data: bytes
) -> None:
    target = tmp_path / "manifest.bin"
    link = os.link

    def publish_first(*args, **kwargs):
        target.write_bytes(competing_data)
        link(*args, **kwargs)

    monkeypatch.setattr(os, "link", publish_first)
    if competing_data == b"same":
        assert not write_immutable_bytes(target, b"same")
    else:
        with pytest.raises(FileExistsError, match="differs"):
            write_immutable_bytes(target, b"same")
    assert target.read_bytes() == competing_data
    assert list(tmp_path.iterdir()) == [target]


def test_immutable_writer_rejects_links_even_with_matching_content(tmp_path: Path) -> None:
    original = tmp_path / "original"
    original.write_bytes(b"stable")
    target = tmp_path / "manifest.bin"
    target.symlink_to(original)
    with pytest.raises(ValueError, match="symlink"):
        write_immutable_bytes(target, b"stable")
    assert target.is_symlink()

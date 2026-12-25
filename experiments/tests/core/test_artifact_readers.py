from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from skillfabric_experiments.core.artifacts import (
    file_sha256,
    iter_jsonl,
    read_json_object,
    read_regular_bytes,
    strict_json_loads,
)


def test_file_sha256_streams_file_contents(tmp_path: Path) -> None:
    artifact = tmp_path / "artifact.bin"
    payload = (b"skillfabric\n" * 200_000) + b"tail"
    artifact.write_bytes(payload)

    assert file_sha256(artifact) == f"sha256:{hashlib.sha256(payload).hexdigest()}"


def test_read_regular_bytes_rejects_symlink_and_reads_file(tmp_path: Path) -> None:
    artifact = tmp_path / "artifact.bin"
    artifact.write_bytes(b"current result")

    assert read_regular_bytes(artifact, label="result") == b"current result"

    link = tmp_path / "link.bin"
    link.symlink_to(artifact)
    with pytest.raises(ValueError, match="symlink"):
        read_regular_bytes(link, label="result")


def test_strict_json_loads_rejects_duplicate_keys() -> None:
    with pytest.raises(ValueError, match="duplicate key 'skill_id'"):
        strict_json_loads(
            '{"skill_id":"first","skill_id":"second"}',
            label="manifest",
        )


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_strict_json_loads_rejects_non_finite_numbers(constant: str) -> None:
    with pytest.raises(ValueError, match="non-finite"):
        strict_json_loads(f'{{"score":{constant}}}', label="metric")


def test_read_json_object_requires_an_object(tmp_path: Path) -> None:
    artifact = tmp_path / "manifest.json"
    artifact.write_text("[1, 2, 3]\n", encoding="utf-8")

    with pytest.raises(ValueError, match="must be a JSON object"):
        read_json_object(artifact, label="manifest")


def test_read_json_object_rejects_symlink(tmp_path: Path) -> None:
    artifact = tmp_path / "manifest.json"
    artifact.write_text('{"status":"complete"}\n', encoding="utf-8")
    link = tmp_path / "link.json"
    link.symlink_to(artifact)

    with pytest.raises(ValueError, match="symlink"):
        read_json_object(link, label="manifest")


def test_iter_jsonl_reports_line_number_for_blank_lines(tmp_path: Path) -> None:
    artifact = tmp_path / "rows.jsonl"
    artifact.write_text('{"row":1}\n\n', encoding="utf-8")

    with pytest.raises(ValueError, match="blank line 2"):
        list(iter_jsonl(artifact, label="rows"))


def test_iter_jsonl_requires_objects(tmp_path: Path) -> None:
    artifact = tmp_path / "rows.jsonl"
    artifact.write_text('{"row":1}\n[2]\n', encoding="utf-8")

    with pytest.raises(ValueError, match="line 2 must be an object"):
        list(iter_jsonl(artifact, label="rows"))


def test_iter_jsonl_reads_valid_rows(tmp_path: Path) -> None:
    artifact = tmp_path / "rows.jsonl"
    artifact.write_text('{"row":1}\n{"row":2}\n', encoding="utf-8")

    assert list(iter_jsonl(artifact, label="rows")) == [{"row": 1}, {"row": 2}]

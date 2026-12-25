from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pytest

from skillfabric_experiments.skillrouter.config import IDENTITY_ROOT
from skillfabric_experiments.skillrouter.data import canonical_json_sha256
from skillfabric_experiments.skillrouter.identity import (
    load_identity_map,
    validate_identity,
)

BASE_A_ID = "skill:base-a-497a504e1c5ec2b0"
BASE_B_ID = "skill:base-b-2ebfe2ba921ee356"
GOLD_C_ID = "skill:gold-c-9ead3ad773445e00"


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _index_record(
    graph_id: str,
    content_hash: str,
    source_identity: str,
    *,
    source: str,
    source_line: int,
    description: str = "Description",
) -> dict[str, object]:
    folder_name = graph_id.removeprefix("skill:")
    name = folder_name.rsplit("-", 1)[0]
    return {
        "body_bytes": 100,
        "body_sha256": f"sha256:{content_hash}",
        "canonical_id": graph_id,
        "description": description,
        "folder_name": folder_name,
        "name": name,
        "name_repair": None,
        "skill_path": f"skills/{folder_name}/SKILL.md",
        "source": source,
        "source_line": source_line,
        "source_name": name,
        "source_shard": "Experiment/Data/SkillRouter/skills/part-00000.jsonl.gz",
        "source_skill_id": source_identity,
    }


def _write_layer(
    root: Path,
    layer_id: str,
    records: list[dict[str, object]],
) -> None:
    layer_root = root / ("skill_library" if layer_id == "registry-base" else "skillrouter/gold")
    index_path = layer_root / "index.jsonl"
    _write_jsonl(index_path, records)
    _write_json(
        layer_root / "manifest.json",
        {
            "index": {
                "bytes": index_path.stat().st_size,
                "path": "index.jsonl",
                "records": len(records),
                "sha256": f"sha256:{_sha256_file(index_path)}",
            },
            "layer_id": layer_id,
            "schema_version": 1,
        },
    )


def _read_layer(root: Path, layer_id: str) -> list[dict[str, object]]:
    path = (
        root
        / ("skill_library" if layer_id == "registry-base" else "skillrouter/gold")
        / "index.jsonl"
    )
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _write_fixture(tmp_path: Path) -> tuple[Path, set[str]]:
    root = tmp_path / "SkillCorpus"
    shared_hash = "a" * 64
    _write_layer(
        root,
        "registry-base",
        [
            _index_record(
                BASE_A_ID,
                shared_hash,
                "pool/a",
                source="pool",
                source_line=1,
            ),
            _index_record(
                BASE_B_ID,
                shared_hash,
                "pool/b",
                source="distractor",
                source_line=2,
                description="",
            ),
        ],
    )
    _write_layer(
        root,
        "skillrouter-gold",
        [
            _index_record(
                GOLD_C_ID,
                "b" * 64,
                "gt/c",
                source="gt",
                source_line=3,
            )
        ],
    )
    return root, {"pool/a", "pool/b", "gt/c"}


def _replace_first_index_field(
    root: Path,
    layer_id: str,
    field: str,
    value: object,
) -> None:
    records = _read_layer(root, layer_id)
    records[0][field] = value
    _write_layer(root, layer_id, records)


def _replace_first_graph_id(root: Path, layer_id: str, graph_id: str) -> None:
    records = _read_layer(root, layer_id)
    folder_name = graph_id.removeprefix("skill:")
    records[0]["canonical_id"] = graph_id
    records[0]["folder_name"] = folder_name
    records[0]["name"] = folder_name.rsplit("-", 1)[0]
    records[0]["skill_path"] = f"skills/{folder_name}/SKILL.md"
    _write_layer(root, layer_id, records)


def _replace_manifest_field(
    root: Path,
    layer_id: str,
    field: str,
    value: object,
) -> None:
    path = (
        root
        / ("skill_library" if layer_id == "registry-base" else "skillrouter/gold")
        / "manifest.json"
    )
    manifest: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if field.startswith("index."):
        manifest["index"][field.removeprefix("index.")] = value
    else:
        manifest[field] = value
    _write_json(path, manifest)


def _refresh_manifest_index(root: Path, layer_id: str) -> None:
    layer_root = root / ("skill_library" if layer_id == "registry-base" else "skillrouter/gold")
    index_path = layer_root / "index.jsonl"
    manifest_path = layer_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["index"].update(
        bytes=index_path.stat().st_size,
        sha256=f"sha256:{_sha256_file(index_path)}",
    )
    _write_json(manifest_path, manifest)


def test_load_identity_map_builds_strict_bidirectional_mapping(tmp_path: Path) -> None:
    root, hard_ids = _write_fixture(tmp_path)

    identities = load_identity_map(
        root,
        hard_pool_ids=hard_ids,
    )

    assert identities.resolve_source(BASE_A_ID) == "pool/a"
    assert identities.resolve_graph("pool/a") == BASE_A_ID
    assert identities.resolve_source(GOLD_C_ID) == "gt/c"
    assert len(identities.graph_to_source) == 3
    assert identities.content_hash_by_graph_id[BASE_A_ID] == "a" * 64
    assert identities.content_hash_by_graph_id[BASE_B_ID] == "a" * 64
    with pytest.raises(KeyError, match="unknown graph ID"):
        identities.resolve_source("skill:unknown-9999999999999999")
    with pytest.raises(KeyError, match="unknown source identity"):
        identities.resolve_graph("pool/unknown")


def test_same_content_hash_for_distinct_graph_ids_is_valid(tmp_path: Path) -> None:
    root, hard_ids = _write_fixture(tmp_path)

    report = validate_identity(
        root,
        hard_pool_ids=hard_ids,
    )

    assert report.index_records == 3
    assert report.unique_content_hashes == 2
    assert report.graph_ids == report.source_identities == report.hard_pool_ids == 3
    assert report.complete_hard_pool_closure is True
    assert re.fullmatch(r"[0-9a-f]{64}", report.base_index_sha256)
    assert re.fullmatch(r"[0-9a-f]{64}", report.gold_index_sha256)
    assert re.fullmatch(r"[0-9a-f]{64}", report.manifests_sha256)
    assert re.fullmatch(r"[0-9a-f]{64}", report.mapping_sha256)
    assert re.fullmatch(r"[0-9a-f]{64}", report.snapshot_sha256)


def test_duplicate_graph_id_binding_fails_closed(tmp_path: Path) -> None:
    root, hard_ids = _write_fixture(tmp_path)
    records = _read_layer(root, "registry-base")
    records.append(
        _index_record(
            BASE_A_ID,
            "c" * 64,
            "pool/a",
            source="pool",
            source_line=4,
        )
    )
    _write_layer(root, "registry-base", records)

    with pytest.raises(ValueError, match="duplicate graph ID"):
        load_identity_map(
            root,
            hard_pool_ids=hard_ids,
        )


def test_duplicate_source_identity_fails_closed(tmp_path: Path) -> None:
    root, hard_ids = _write_fixture(tmp_path)
    _replace_first_graph_id(
        root,
        "skillrouter-gold",
        "skill:gold-c-497a504e1c5ec2b0",
    )
    _replace_first_index_field(
        root,
        "skillrouter-gold",
        "source_skill_id",
        "pool/a",
    )

    with pytest.raises(ValueError, match="duplicate source_skill_id"):
        load_identity_map(root, hard_pool_ids=hard_ids)


def test_layer_indexes_and_hard_pool_must_close_exactly(tmp_path: Path) -> None:
    root, hard_ids = _write_fixture(tmp_path)
    index_path = root / "skill_library" / "index.jsonl"
    original_index_bytes = index_path.stat().st_size
    replacement_source = "pool/x"

    assert len(replacement_source) == len("pool/a")
    _replace_first_index_field(
        root,
        "registry-base",
        "source_skill_id",
        replacement_source,
    )
    replacement_suffix = hashlib.sha256(
        b"skillrouter-hard\0" + replacement_source.encode("utf-8")
    ).hexdigest()[:16]
    _replace_first_graph_id(
        root,
        "registry-base",
        f"skill:base-a-{replacement_suffix}",
    )
    assert index_path.stat().st_size == original_index_bytes

    with pytest.raises(ValueError, match="hard pool closure") as exc_info:
        load_identity_map(
            root,
            hard_pool_ids=hard_ids,
        )
    assert "unmapped=['pool/a']" in str(exc_info.value)
    assert "unknown=['pool/x']" in str(exc_info.value)


def test_canonical_id_suffix_must_match_source_skill_id(tmp_path: Path) -> None:
    root, hard_ids = _write_fixture(tmp_path)
    _replace_first_graph_id(
        root,
        "registry-base",
        "skill:base-a-0000000000000000",
    )

    with pytest.raises(ValueError, match="canonical_id suffix must match source_skill_id"):
        load_identity_map(root, hard_pool_ids=hard_ids)


@pytest.mark.parametrize("character", ["\x00", "\n", "\t", "\u200b"])
def test_canonical_id_rejects_unicode_control_and_format_characters(
    tmp_path: Path,
    character: str,
) -> None:
    root, hard_ids = _write_fixture(tmp_path)
    _replace_first_graph_id(
        root,
        "registry-base",
        f"skill:base{character}a-497a504e1c5ec2b0",
    )

    with pytest.raises(ValueError, match="control or format"):
        load_identity_map(root, hard_pool_ids=hard_ids)


def test_canonical_id_allows_normal_unicode_name(tmp_path: Path) -> None:
    root, hard_ids = _write_fixture(tmp_path)
    unicode_id = "skill:技能-497a504e1c5ec2b0"
    _replace_first_graph_id(root, "registry-base", unicode_id)

    identities = load_identity_map(root, hard_pool_ids=hard_ids)

    assert identities.resolve_source(unicode_id) == "pool/a"


@pytest.mark.parametrize(
    "graph_id",
    [
        "skill:base-a",
        "skill:../escape-1111111111111111",
        "skill:base-a-AAAAAAAAAAAAAAAA",
    ],
)
def test_noncanonical_graph_ids_fail_closed(tmp_path: Path, graph_id: str) -> None:
    root, hard_ids = _write_fixture(tmp_path)
    _replace_first_index_field(root, "registry-base", "canonical_id", graph_id)

    with pytest.raises(ValueError, match="canonical_id"):
        load_identity_map(root, hard_pool_ids=hard_ids)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("name", 7),
        ("name", ""),
        ("description", ["not", "a", "string"]),
        ("source_name", ["not", "a", "string"]),
        ("name_repair", 7),
        ("body_bytes", -1),
        ("body_bytes", True),
        ("body_sha256", "a" * 64),
        ("source_line", 0),
        ("source_line", 1.0),
        ("source_shard", ""),
    ],
)
def test_noncanonical_index_fields_fail_closed(
    tmp_path: Path,
    field: str,
    value: object,
) -> None:
    root, hard_ids = _write_fixture(tmp_path)
    _replace_first_index_field(root, "registry-base", field, value)

    with pytest.raises(ValueError, match=field):
        load_identity_map(root, hard_pool_ids=hard_ids)


@pytest.mark.parametrize(
    ("layer_id", "source"),
    [
        ("registry-base", "gt"),
        ("skillrouter-gold", "pool"),
    ],
)
def test_layer_source_roles_fail_closed(
    tmp_path: Path,
    layer_id: str,
    source: str,
) -> None:
    root, hard_ids = _write_fixture(tmp_path)
    _replace_first_index_field(root, layer_id, "source", source)

    with pytest.raises(ValueError, match="source"):
        load_identity_map(root, hard_pool_ids=hard_ids)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("folder_name", "wrong"),
        ("skill_path", "skills/wrong/SKILL.md"),
        ("name", "wrong"),
    ],
)
def test_index_identity_fields_must_agree(
    tmp_path: Path,
    field: str,
    value: str,
) -> None:
    root, hard_ids = _write_fixture(tmp_path)
    _replace_first_index_field(root, "registry-base", field, value)

    with pytest.raises(ValueError, match=field):
        load_identity_map(root, hard_pool_ids=hard_ids)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("schema_version", 1.0, "schema_version"),
        ("layer_id", "wrong", "layer_id"),
        ("index.path", "other.jsonl", "index.path"),
        ("index.records", 99, "index.records"),
        ("index.bytes", 99, "index.bytes"),
        ("index.sha256", "sha256:" + "f" * 64, "index.sha256"),
    ],
)
def test_manifest_must_bind_exact_index_file(
    tmp_path: Path,
    field: str,
    value: object,
    message: str,
) -> None:
    root, hard_ids = _write_fixture(tmp_path)
    _replace_manifest_field(root, "registry-base", field, value)

    with pytest.raises(ValueError, match=re.escape(message)):
        load_identity_map(root, hard_pool_ids=hard_ids)


def test_manifest_rejects_nested_duplicate_json_keys(tmp_path: Path) -> None:
    root, hard_ids = _write_fixture(tmp_path)
    path = root / "skill_library" / "manifest.json"
    text = path.read_text(encoding="utf-8")
    duplicate = '"path": "index.jsonl",\n      "path": "index.jsonl"'
    text = text.replace('"path": "index.jsonl"', duplicate, 1)
    assert duplicate in text
    path.write_text(text, encoding="utf-8")

    with pytest.raises(ValueError, match=r"duplicate JSON key.*path.*manifest\.json"):
        load_identity_map(root, hard_pool_ids=hard_ids)


def test_index_rejects_duplicate_json_keys(tmp_path: Path) -> None:
    root, hard_ids = _write_fixture(tmp_path)
    path = root / "skill_library" / "index.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    duplicate = '"description": "ignored", "description": "Description"'
    lines[0] = lines[0].replace('"description": "Description"', duplicate, 1)
    assert duplicate in lines[0]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _refresh_manifest_index(root, "registry-base")

    with pytest.raises(ValueError, match=r"duplicate JSON key.*description.*index\.jsonl:1"):
        load_identity_map(root, hard_pool_ids=hard_ids)


def test_each_index_is_opened_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, hard_ids = _write_fixture(tmp_path)
    opened_indexes: list[Path] = []
    original_open = Path.open

    def track_index_open(path: Path, *args: Any, **kwargs: Any) -> Any:
        if path.name == "index.jsonl":
            opened_indexes.append(path)
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", track_index_open)

    load_identity_map(root, hard_pool_ids=hard_ids)

    assert opened_indexes == [
        root / "skill_library" / "index.jsonl",
        root / "skillrouter/gold" / "index.jsonl",
    ]


@pytest.mark.parametrize("mutation", ["missing", "extra"])
def test_index_records_use_exact_canonical_fields(tmp_path: Path, mutation: str) -> None:
    root, hard_ids = _write_fixture(tmp_path)
    records = _read_layer(root, "registry-base")
    if mutation == "missing":
        del records[0]["description"]
    else:
        records[0]["unexpected"] = "value"
    _write_layer(root, "registry-base", records)

    with pytest.raises(ValueError, match="canonical fields"):
        load_identity_map(root, hard_pool_ids=hard_ids)


def test_identity_report_digest_is_deterministic(tmp_path: Path) -> None:
    root, hard_ids = _write_fixture(tmp_path)

    first = validate_identity(root, hard_pool_ids=hard_ids)
    second = validate_identity(root, hard_pool_ids=hard_ids)

    assert first == second
    assert first.snapshot_sha256 == canonical_json_sha256(first.digest_payload())


@pytest.mark.skipif(
    not (IDENTITY_ROOT / "skill_library/manifest.json").is_file(),
    reason="requires downloaded paper artifacts",
)
def test_real_identity_snapshot_matches_current_hard_pool() -> None:
    identities = load_identity_map(IDENTITY_ROOT)
    report = identities.report

    assert report.base_index_records == 78_945
    assert report.gold_index_records == 196
    assert report.index_records == 79_141
    assert report.graph_ids == 79_141
    assert report.source_identities == 79_141
    assert report.hard_pool_ids == 79_141
    assert report.complete_hard_pool_closure is True
    assert identities.resolve_source("skill:0-slip-box-161a0c47b1130070") == ("other/0-slip-box")
    assert identities.resolve_graph("other/0-slip-box") == ("skill:0-slip-box-161a0c47b1130070")

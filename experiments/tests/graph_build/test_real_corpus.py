from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from skillfabric_experiments.core.artifacts import file_sha256
from skillfabric_experiments.graph_build.corpus import SOURCE_LAYERS
from skillfabric_experiments.paths import DATA_ROOT

pytestmark = pytest.mark.skipif(
    not DATA_ROOT.is_dir(), reason="requires downloaded paper artifacts"
)


def _first_jsonl(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        payload = json.loads(stream.readline())
    assert isinstance(payload, dict)
    return payload


def test_real_layer_manifests_match_local_indexes() -> None:
    for layer_id, directory in SOURCE_LAYERS.items():
        root = DATA_ROOT / directory
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["layer_id"] == layer_id
        stats = manifest["statistics"]
        if layer_id == "skillsbench-v1.1-gold":
            indexes = {entry["path"]: entry for entry in manifest["files"]}
            assert set(indexes) == {"packages.jsonl", "placements.jsonl"}
            assert indexes["packages.jsonl"]["records"] == stats["materialized_packages"] == 209
            assert indexes["placements.jsonl"]["records"] == stats["placements"] == 232
            assert stats["tasks"] == 87
        else:
            indexes = {"index.jsonl": manifest["index"]}
            assert manifest["index"]["records"] == stats["records"]
        for name, entry in indexes.items():
            path = root / name
            assert entry["path"] == name
            assert entry["bytes"] == path.stat().st_size
            assert entry["sha256"] == file_sha256(path)
            with path.open("rb") as index:
                assert entry["records"] == sum(1 for _ in index)


@pytest.mark.parametrize("layer_id", ["registry-base", "skillrouter-gold"])
def test_real_index_sample_points_to_byte_exact_skill_md(layer_id: str) -> None:
    layer = DATA_ROOT / SOURCE_LAYERS[layer_id]
    row = _first_jsonl(layer / "index.jsonl")
    skill = layer / row["skill_path"]
    assert skill.stat().st_size == row["body_bytes"]
    assert file_sha256(skill) == row["body_sha256"]


def test_real_skillsbench_package_sample_preserves_skill_md_bytes() -> None:
    layer = DATA_ROOT / "skillsbench/gold"
    row = _first_jsonl(layer / "packages.jsonl")
    skill = layer / row["skill_path"]
    assert file_sha256(skill) == row["skill_md_sha256"]

from __future__ import annotations

from pathlib import Path

import pytest

from skillfabric_experiments.skillsbench.benchmark import (
    DEFAULT_RELEASE_ROOT,
    validate_benchmark_release,
)
from skillfabric_experiments.skillsbench.gold import (
    DEFAULT_GOLD_LAYER_ROOT,
    load_gold_layer,
    prepare_gold_package_store,
)
from skillfabric_experiments.skillsbench.packages import load_package_catalog, resolve_packages


@pytest.mark.skipif(
    not (DEFAULT_RELEASE_ROOT / "registry.json").is_file(),
    reason="requires downloaded paper artifacts",
)
def test_canonical_gold_layer_and_catalog_cover_the_complete_release(tmp_path: Path) -> None:
    benchmark = validate_benchmark_release(DEFAULT_RELEASE_ROOT)

    gold = load_gold_layer(
        DEFAULT_GOLD_LAYER_ROOT,
        expected_task_ids=benchmark.task_ids,
    )

    assert gold.task_count == 87
    assert gold.placement_count == 232
    assert gold.package_count == 209
    assert tuple(gold.task_to_canonical_ids) == benchmark.task_ids
    assert set(gold.skill_md_sha256) == {package.canonical_id for package in gold.packages}
    assert all(gold.task_to_canonical_ids[task_id] for task_id in benchmark.task_ids)
    assert gold.metadata == {
        "dataset": "skillsbench@1.1",
        "gold_layer_id": "skillsbench-v1.1-gold",
        "gold_layer_manifest_sha256": gold.manifest_sha256,
        "gold_packages_sha256": gold.packages_sha256,
        "gold_placements_sha256": gold.placements_sha256,
        "repository": "benchflow-ai/skillsbench",
        "commit": "55bfe693f2a19f6b2f29aca3f54fe98b9d994668",
        "query_source": "task.md",
        "selection": "official-task-gold-packages",
    }

    store = tmp_path / "packages"
    report = prepare_gold_package_store(
        gold,
        release_root=DEFAULT_RELEASE_ROOT,
        output_root=store,
    )

    assert report == {
        "catalog_path": str((store / "catalog.jsonl").resolve()),
        "package_count": 209,
        "placement_count": 232,
        "task_count": 87,
    }
    catalog = load_package_catalog(store)
    resolved = resolve_packages(
        catalog,
        tuple(gold.skill_md_sha256),
        gold.skill_md_sha256,
    )
    assert len(resolved) == 209
    assert all(package.repository == "benchflow-ai/skillsbench" for package in resolved)
    assert all(package.commit == "55bfe693f2a19f6b2f29aca3f54fe98b9d994668" for package in resolved)
    assert all(package.source_path.startswith("tasks/") for package in resolved)

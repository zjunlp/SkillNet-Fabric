from __future__ import annotations

import json
import os
from pathlib import Path
from types import MappingProxyType
from unittest.mock import patch

import pytest

from skillfabric_experiments.core.runs import (
    RunManifestError,
    create_run_manifest,
    read_run_manifest,
    update_run_status,
)


def _base_config() -> dict[str, object]:
    return {
        "benchmark": "skillrouter",
        "method": "skillfabric",
        "model": "gpt-5.6-terra",
        "routing": {"budget": 5, "seed_limit": 100, "expanded_limit": 1000},
    }


def test_create_run_manifest_records_resolved_current_run(tmp_path: Path) -> None:
    manifest_path = create_run_manifest(
        tmp_path,
        run_id="paper-b5-r1",
        benchmark="skillrouter",
        method="skillfabric",
        condition="B5",
        config=_base_config(),
        dataset={"id": "skillrouter", "path": "/data/SkillRouter"},
        graph={"build_id": "current-gsr", "path": "/graphs/current-gsr"},
        expected_tasks=150,
    )

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert payload["schema_version"] == 1
    assert payload["run"] == {
        "id": "paper-b5-r1",
        "benchmark": "skillrouter",
        "method": "skillfabric",
        "condition": "B5",
    }
    assert payload["status"]["state"] == "created"
    assert payload["status"]["expected_tasks"] == 150
    assert payload["status"]["completed_tasks"] == 0
    assert payload["config"] == _base_config()
    assert "source" not in payload
    assert "created_at" in payload
    assert "updated_at" in payload


def test_create_run_manifest_materializes_nested_read_only_mappings(tmp_path: Path) -> None:
    graph = MappingProxyType(
        {
            "build_id": "current-gsr",
            "embedding": MappingProxyType({"model": "openai/bge-m3", "dimension": 1024}),
        }
    )

    manifest_path = create_run_manifest(
        tmp_path,
        run_id="paper-b5-r1",
        benchmark="skillrouter",
        method="skillfabric",
        condition="B5",
        config=_base_config(),
        dataset={"id": "skillrouter"},
        graph=graph,
        expected_tasks=1,
    )

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert payload["graph"] == {
        "build_id": "current-gsr",
        "embedding": {"model": "openai/bge-m3", "dimension": 1024},
    }


def test_create_run_manifest_rejects_secret_config(tmp_path: Path) -> None:
    config = _base_config()
    config["provider"] = {"openai_api_key": "secret"}

    with pytest.raises(RunManifestError, match="secret"):
        create_run_manifest(
            tmp_path,
            run_id="unsafe",
            benchmark="skillrouter",
            method="skillfabric",
            condition="B5",
            config=config,
            dataset={"id": "skillrouter", "path": "/data/SkillRouter"},
            graph=None,
            expected_tasks=1,
        )

    assert not (tmp_path / "run_manifest.json").exists()


def test_create_run_manifest_rejects_invalid_supplied_git_commit(tmp_path: Path) -> None:
    with (
        patch.dict(os.environ, {"SKILLFABRIC_GIT_COMMIT": "main"}),
        pytest.raises(RunManifestError, match="40-character lowercase SHA"),
    ):
        create_run_manifest(
            tmp_path,
            run_id="unsafe-provenance",
            benchmark="skillrouter",
            method="skillfabric",
            condition="B5",
            config=_base_config(),
            dataset={"id": "skillrouter"},
            graph=None,
            expected_tasks=1,
        )

    assert not (tmp_path / "run_manifest.json").exists()


def test_create_run_manifest_refuses_incompatible_resume(tmp_path: Path) -> None:
    arguments = {
        "run_id": "paper-b5-r1",
        "benchmark": "skillrouter",
        "method": "skillfabric",
        "condition": "B5",
        "config": _base_config(),
        "dataset": {"id": "skillrouter", "path": "/data/SkillRouter"},
        "graph": {"build_id": "current-gsr", "path": "/graphs/current-gsr"},
        "expected_tasks": 150,
    }
    create_run_manifest(tmp_path, **arguments)
    changed = _base_config()
    changed["routing"] = {"budget": 10, "seed_limit": 100, "expanded_limit": 1000}

    with pytest.raises(RunManifestError, match="configuration"):
        create_run_manifest(tmp_path, **{**arguments, "config": changed})


def test_create_run_manifest_removes_legacy_source_on_resume(tmp_path: Path) -> None:
    arguments = {
        "run_id": "paper-b5-r1",
        "benchmark": "skillrouter",
        "method": "skillfabric",
        "condition": "B5",
        "config": _base_config(),
        "dataset": {"id": "skillrouter"},
        "graph": None,
        "expected_tasks": 1,
    }
    create_run_manifest(tmp_path, **arguments)
    manifest_path = tmp_path / "run_manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["source"] = {"legacy": True}
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")

    create_run_manifest(tmp_path, **arguments)

    assert "source" not in json.loads(manifest_path.read_text(encoding="utf-8"))


def test_update_run_status_preserves_manifest_and_counts(tmp_path: Path) -> None:
    create_run_manifest(
        tmp_path,
        run_id="paper-b5-r1",
        benchmark="skillrouter",
        method="skillfabric",
        condition="B5",
        config=_base_config(),
        dataset={"id": "skillrouter", "path": "/data/SkillRouter"},
        graph=None,
        expected_tasks=2,
    )

    update_run_status(tmp_path, state="running", completed_tasks=1)
    update_run_status(
        tmp_path,
        state="complete",
        completed_tasks=2,
        artifacts={"results": "results.json", "summary": "summary.json"},
    )

    manifest = read_run_manifest(tmp_path)
    assert manifest["status"] == {
        "state": "complete",
        "expected_tasks": 2,
        "completed_tasks": 2,
    }
    assert manifest["artifacts"] == {
        "results": "results.json",
        "summary": "summary.json",
    }


def test_update_run_status_rejects_invalid_transition(tmp_path: Path) -> None:
    create_run_manifest(
        tmp_path,
        run_id="paper-b5-r1",
        benchmark="skillrouter",
        method="skillfabric",
        condition="B5",
        config=_base_config(),
        dataset={"id": "skillrouter", "path": "/data/SkillRouter"},
        graph=None,
        expected_tasks=1,
    )
    update_run_status(tmp_path, state="complete", completed_tasks=1)

    with pytest.raises(RunManifestError, match="transition"):
        update_run_status(tmp_path, state="running", completed_tasks=0)


def test_read_run_manifest_rejects_duplicate_keys(tmp_path: Path) -> None:
    (tmp_path / "run_manifest.json").write_text(
        '{"schema_version":1,"schema_version":1}\n',
        encoding="utf-8",
    )

    with pytest.raises(RunManifestError, match="duplicate key"):
        read_run_manifest(tmp_path)


def test_read_run_manifest_rejects_symlinked_run_root(tmp_path: Path) -> None:
    real_root = tmp_path / "real"
    create_run_manifest(
        real_root,
        run_id="paper-b5-r1",
        benchmark="skillrouter",
        method="skillfabric",
        condition="B5",
        config=_base_config(),
        dataset={"id": "skillrouter"},
        graph=None,
        expected_tasks=1,
    )
    linked_root = tmp_path / "linked"
    linked_root.symlink_to(real_root, target_is_directory=True)

    with pytest.raises(RunManifestError, match="symlink"):
        read_run_manifest(linked_root)

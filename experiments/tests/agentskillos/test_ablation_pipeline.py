from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from skillfabric.router.models import RouterBundle, RouterSkillCandidate

from skillfabric_experiments.agentskillos.ablation.bundles import (
    build_bundles,
    load_bundle_manifest,
    load_bundle_snapshots,
)
from skillfabric_experiments.agentskillos.ablation.failure_policy import failure_disposition
from skillfabric_experiments.agentskillos.ablation.judging import validate_ranking_manifests
from skillfabric_experiments.agentskillos.ablation.protocol import AblationVariant
from skillfabric_experiments.agentskillos.ablation.runner import (
    load_analysis_terminal_result,
    validate_analysis_task_resume,
)


def _bundle(query: str) -> RouterBundle:
    return RouterBundle(
        query=query,
        selected_skills=(
            RouterSkillCandidate(
                skill_id="skill:alpha",
                name="alpha",
                score=1.0,
                is_seed=True,
            ),
        ),
        graph_edges=(),
        alternatives=(),
    )


def _config() -> SimpleNamespace:
    return SimpleNamespace(
        tier="500",
        graph_workspace=Path("/graph"),
        env_file=Path("/env"),
        seed_limit=8,
        expanded_limit=100,
        max_depth=2,
        validate=lambda: {
            "build_id": "graph-500",
            "graph": {"build_id": "graph-500"},
        },
    )


def _tasks() -> list[SimpleNamespace]:
    return [
        SimpleNamespace(task_id="task-a", prompt="Do A."),
        SimpleNamespace(task_id="task-b", prompt="Do B."),
    ]


def test_ablation_records_progress_without_rewriting_its_analysis_manifest(tmp_path, monkeypatch):
    from skillfabric_experiments.agentskillos.ablation.runner import run_ablation_experiment
    from skillfabric_experiments.agentskillos.experiment import configuration
    from skillfabric_experiments.agentskillos.runner import TaskResult
    from skillfabric_experiments.batch import Batch
    from skillfabric_experiments.core.artifacts import atomic_write_json

    batch = Batch(tmp_path / "hf", tmp_path / "work", tmp_path / "env")
    config = configuration(batch, "500", 0, ablation=True)
    monkeypatch.setattr(type(config), "validate", lambda _: _config().validate())
    tasks = _tasks()
    bundles = tmp_path / "bundles"
    build_bundles(config, tasks, root=bundles, bundle_builder=lambda _, t: _bundle(t.prompt))
    calls = []

    def simulate(options, task, *, fabric, executor):
        del executor
        assert ":" not in options.run_id
        calls.append(task.task_id)
        root = options.run_root / task.task_id
        if task.task_id == "task-b" and calls.count("task-b") == 1:
            result = TaskResult(task.task_id, "failed", 0.1, error="connection reset")
        else:
            result = TaskResult(task.task_id, "completed", 0.1)
            atomic_write_json(
                root / "route_artifacts/analysis.json",
                {
                    "protocol_version": "agentskillos-core-wiki-v5",
                    "variant": "full",
                    "bundle_sha256": fabric.bundle_snapshot.bundle_sha256,
                },
            )
        atomic_write_json(root / "result.json", result.to_dict())
        return result

    def run(retry):
        return run_ablation_experiment(
            config,
            tasks,
            variant="full",
            bundle_root=bundles,
            analysis_root=tmp_path,
            run_id="demo",
            task_runner=simulate,
            rerun_failed=retry,
        )

    assert run(False)[1].status == "failed"
    assert run(False)[1].status == "failed"
    assert len(calls) == 2
    assert run(True)[1].status == "completed"
    assert (tmp_path / "failures/demo/full/task-b/attempt-01/result.json").exists()
    assert calls.count("task-b") == 2
    assert (tmp_path / "runs/demo/full/summary.json").is_file()


def test_build_bundles_is_idempotent_and_configuration_driven(tmp_path: Path) -> None:
    calls: list[str] = []

    def builder(_config, task):
        calls.append(task.task_id)
        return _bundle(task.prompt)

    first = build_bundles(_config(), _tasks(), root=tmp_path, bundle_builder=builder)
    second = build_bundles(_config(), _tasks(), root=tmp_path, bundle_builder=builder)

    assert first == second
    assert calls == ["task-a", "task-b"]
    assert load_bundle_manifest(tmp_path)["routing"] == {
        "seed_limit": 8,
        "expanded_limit": 100,
        "max_depth": 2,
    }
    assert set(load_bundle_snapshots(tmp_path)) == {"task-a", "task-b"}


def test_build_bundles_rejects_configuration_drift(tmp_path: Path) -> None:
    build_bundles(
        _config(),
        _tasks(),
        root=tmp_path,
        bundle_builder=lambda _config, task: _bundle(task.prompt),
    )
    changed = _config()
    changed.expanded_limit = 200

    with pytest.raises(ValueError, match="different configuration"):
        build_bundles(
            changed,
            _tasks(),
            root=tmp_path,
            bundle_builder=lambda _config, task: _bundle(task.prompt),
        )


def test_bundle_manifest_tampering_is_rejected(tmp_path: Path) -> None:
    build_bundles(
        _config(),
        _tasks(),
        root=tmp_path,
        bundle_builder=lambda _config, task: _bundle(task.prompt),
    )
    path = tmp_path / "bundle_manifest.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["bundles"]["task-a"] = "not-a-digest"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="digest"):
        load_bundle_manifest(tmp_path)


def _analysis_manifest(variant: AblationVariant) -> dict:
    task_ids = ["task-a"]
    candidates = {"task-a": "candidate-a"}
    if variant is AblationVariant.NO_GRAPH_EXPANSION:
        candidates = {"task-a": "candidate-seeds"}
    return {
        "schema_version": 1,
        "benchmark": "AgentSkillOS",
        "method": "SkillFabric Core Wiki Ablation",
        "tier": "500",
        "executor": {"model": "model", "reasoning_effort": "medium"},
        "task_ids": task_ids,
        "graph": {"build_id": "graph-500"},
        "method_config": {"run_id": f"run-{variant.value}", "routing": {"seed_limit": 8}},
        "analysis": {
            "variant": variant.value,
            "bundle_manifest_sha256": "same",
            "bundle_digests": {"task-a": "bundle"},
            "candidate_digests": candidates,
        },
    }


def test_ranking_manifest_allows_candidate_change_only_for_localization_variant() -> None:
    manifests = {variant: _analysis_manifest(variant) for variant in AblationVariant}

    validate_ranking_manifests(manifests, task_ids=["task-a"])

    manifests[AblationVariant.NO_CARDS]["analysis"]["candidate_digests"] = {"task-a": "changed"}
    with pytest.raises(ValueError, match="candidate order"):
        validate_ranking_manifests(manifests, task_ids=["task-a"])


def _write_result(root: Path, *, status: str, error: str | None) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "result.json").write_text(
        json.dumps(
            {
                "task_id": "task-a",
                "status": status,
                "duration_seconds": 1.0,
                "selected_skills": [],
                "error": error,
                "executor_retry_count": 0,
                "usage": {"route": {}, "planner": {}, "executor": {}},
            }
        ),
        encoding="utf-8",
    )


def test_analysis_resume_requires_matching_variant_and_bundle(tmp_path: Path) -> None:
    _write_result(tmp_path, status="completed", error=None)
    audit = tmp_path / "route_artifacts" / "analysis.json"
    audit.parent.mkdir()
    audit.write_text(
        json.dumps(
            {
                "protocol_version": "agentskillos-core-wiki-v5",
                "variant": "full",
                "bundle_sha256": "bundle",
            }
        ),
        encoding="utf-8",
    )

    assert validate_analysis_task_resume(
        tmp_path,
        task_id="task-a",
        variant="full",
        bundle_sha256="bundle",
    )
    with pytest.raises(ValueError, match="variant"):
        validate_analysis_task_resume(
            tmp_path,
            task_id="task-a",
            variant="no_cards",
            bundle_sha256="bundle",
        )


def test_terminal_loader_preserves_failed_outcome(tmp_path: Path) -> None:
    _write_result(tmp_path, status="failed", error="RuntimeError: provider unavailable")

    result = load_analysis_terminal_result(tmp_path, expected_task_id="task-a")

    assert result is not None
    assert result.status == "failed"
    assert result.error == "RuntimeError: provider unavailable"


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        ("ValueError: configuration error", "protocol_stop"),
        ("RuntimeError: service unavailable", "infrastructure"),
        ("ValueError: selected skills invalid", "method"),
    ],
)
def test_failure_disposition(error: str, expected: str) -> None:
    assert failure_disposition(error) == expected

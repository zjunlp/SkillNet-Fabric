from __future__ import annotations

import json
from pathlib import Path

import pytest

from skillfabric_experiments.agentskillos.ablation import aggregate as aggregate_module
from skillfabric_experiments.agentskillos.ablation import judging as judging_module
from skillfabric_experiments.agentskillos.ablation.protocol import AblationVariant


def _manifest(variant: AblationVariant) -> dict:
    task_ids = ["task1", "task2"]
    return {
        "task_ids": task_ids,
        "executor": {"model": "gpt-5.4-mini"},
        "graph": {"build_id": "graph-500"},
        "method_config": {"run_id": variant.value, "routing": {}},
        "analysis": {
            "variant": variant.value,
            "bundle_manifest_sha256": "d" * 64,
            "bundle_digests": dict.fromkeys(task_ids, "e" * 64),
            "candidate_digests": (
                dict.fromkeys(task_ids, "f" * 64)
                if variant is AblationVariant.NO_GRAPH_EXPANSION
                else dict.fromkeys(task_ids, "9" * 64)
            ),
        },
    }


def test_bt_protocol_uses_complete_five_variant_round_robin() -> None:
    assert tuple(AblationVariant) == judging_module.ABLATION_BT_VARIANTS
    assert judging_module.ABLATION_BT_PAIR_COUNT == 10
    assert judging_module.ABLATION_BT_JUDGE_CALLS == 600


def test_bt_manifest_validation_accepts_shared_configuration() -> None:
    manifests = {variant: _manifest(variant) for variant in AblationVariant}

    judging_module.validate_ranking_manifests(
        manifests,
        task_ids=["task1", "task2"],
    )


def test_ranking_checkpoint_is_bound_to_all_five_runs(tmp_path: Path) -> None:
    identity = {
        "run_id": "formal",
        "methods": [
            {"variant": variant.value, "manifest_sha256": str(index) * 64}
            for index, variant in enumerate(AblationVariant)
        ],
    }

    first = judging_module.ensure_ranking_checkpoint(tmp_path, identity)
    second = judging_module.ensure_ranking_checkpoint(tmp_path, identity)

    assert first == second
    changed = json.loads(json.dumps(identity))
    changed["methods"][4]["manifest_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="ranking checkpoint configuration"):
        judging_module.ensure_ranking_checkpoint(tmp_path, changed)


def test_ranking_input_digest_changes_with_any_result(tmp_path: Path) -> None:
    runs = {}
    for variant in AblationVariant:
        run = tmp_path / variant.value
        task_root = run / "task1"
        workspace = task_root / "workspace"
        workspace.mkdir(parents=True)
        (workspace / "artifact.txt").write_text(variant.value, encoding="utf-8")
        (task_root / "result.json").write_text(
            json.dumps(
                {
                    "task_id": "task1",
                    "status": "completed",
                    "duration_seconds": 1.0,
                    "selected_skills": [],
                    "error": None,
                    "executor_retry_count": 0,
                    "usage": {"route": {}, "planner": {}, "executor": {}},
                }
            ),
            encoding="utf-8",
        )
        runs[variant] = run

    original = judging_module.ranking_task_inputs_sha256(runs, ["task1"])
    artifact = runs[AblationVariant.NO_CARDS] / "task1/workspace/artifact.txt"
    artifact.write_text("different output")
    changed = judging_module.ranking_task_inputs_sha256(runs, ["task1"])
    assert changed != original
    result_path = runs[AblationVariant.NO_SOURCES] / "task1" / "result.json"
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    payload["duration_seconds"] = 2.0
    result_path.write_text(json.dumps(payload), encoding="utf-8")

    assert judging_module.ranking_task_inputs_sha256(runs, ["task1"]) != changed


def test_bt_output_validation_requires_five_per_task_scores() -> None:
    labels = [variant.value for variant in AblationVariant]
    details = [
        {
            "i": i,
            "j": j,
            "task_id": task_id,
            "direction": direction,
            "raw_preference": "tie",
        }
        for i in range(len(labels))
        for j in range(i + 1, len(labels))
        for task_id in ("task1", "task2")
        for direction in ("fwd", "rev")
    ]
    payload = {
        "protocol_version": "agentskillos-core-wiki-v5",
        "run_id": "formal",
        "judge": {"model": "custom-judge", "reasoning_effort": "high"},
        "bt_params": {"alpha": 0.25},
        "filters": {"task_id": None, "category": None},
        "methods": [{"label": label} for label in labels],
        "task_coverage": {
            "expected_task_count": 2,
            "task_ids": ["task1", "task2"],
        },
        "pairwise_details": details,
        "per_task_bt": {
            "ranking": [
                {"rank": index + 1, "method": label, "score": 100.0 - index}
                for index, label in enumerate(labels)
            ],
            "overall_scores": dict.fromkeys(labels, 50.0),
            "by_category": {"document_creation": dict.fromkeys(labels, 50.0)},
            "per_task_scores": {
                task_id: dict.fromkeys(labels, 50.0) for task_id in ("task1", "task2")
            },
        },
    }

    aggregate_module.validate_ranking_output(
        payload,
        run_id="formal",
        task_ids=["task1", "task2"],
        judge_model="custom-judge",
        reasoning_effort="high",
        alpha=0.25,
    )

    del payload["per_task_bt"]["overall_scores"]["no_sources"]
    with pytest.raises(ValueError, match="Bradley-Terry"):
        aggregate_module.validate_ranking_output(
            payload,
            run_id="formal",
            task_ids=["task1", "task2"],
            judge_model="custom-judge",
            reasoning_effort="high",
            alpha=0.25,
        )


def test_bt_output_validation_rejects_unresolved_judge_result() -> None:
    labels = [variant.value for variant in AblationVariant]
    details = [
        {
            "i": i,
            "j": j,
            "task_id": task_id,
            "direction": direction,
            "raw_preference": "tie",
        }
        for i in range(len(labels))
        for j in range(i + 1, len(labels))
        for task_id in ("task1", "task2")
        for direction in ("fwd", "rev")
    ]
    details[0]["raw_preference"] = "error"
    payload = {
        "protocol_version": "agentskillos-core-wiki-v5",
        "run_id": "formal",
        "judge": {"model": "gpt-5.6-terra", "reasoning_effort": "medium"},
        "bt_params": {"alpha": 0.1},
        "filters": {"task_id": None, "category": None},
        "methods": [{"label": label} for label in labels],
        "task_coverage": {
            "expected_task_count": 2,
            "task_ids": ["task1", "task2"],
        },
        "pairwise_details": details,
        "per_task_bt": {
            "ranking": [
                {"rank": index + 1, "method": label, "score": 100.0 - index}
                for index, label in enumerate(labels)
            ],
            "overall_scores": dict.fromkeys(labels, 50.0),
            "by_category": {"document_creation": dict.fromkeys(labels, 50.0)},
            "per_task_scores": {
                task_id: dict.fromkeys(labels, 50.0) for task_id in ("task1", "task2")
            },
        },
    }

    with pytest.raises(ValueError, match="unresolved"):
        aggregate_module.validate_ranking_output(
            payload,
            run_id="formal",
            task_ids=["task1", "task2"],
        )

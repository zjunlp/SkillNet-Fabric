"""Bradley-Terry ranking for the Core Wiki ablation."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from itertools import combinations
from pathlib import Path
from typing import Any

from skillfabric.runtime.sdk_env import build_claude_code_sdk_env
from skillfabric.storage import atomic_write_text

from skillfabric_experiments.agentskillos.ablation.protocol import (
    ABLATION_PROTOCOL_VERSION,
    AblationVariant,
    require_analysis_run_id,
)
from skillfabric_experiments.agentskillos.ablation.runner import (
    load_analysis_terminal_result,
    read_analysis_manifest,
)
from skillfabric_experiments.agentskillos.config import (
    DEFAULT_JUDGE_MODEL,
    DEFAULT_JUDGE_REASONING_EFFORT,
)
from skillfabric_experiments.agentskillos.evaluation.agentskillos_official import (
    CheckpointStore,
    compare_artifacts,
    run_ranking,
)
from skillfabric_experiments.agentskillos.ranking import (
    ARTIFACT_PATH_POLICY,
    _patched_environment,
    _query_with_model,
    _RankingStatusCheckpointStore,
    ensure_ranking_checkpoint,
)
from skillfabric_experiments.agentskillos.sdk import query_judge
from skillfabric_experiments.core.artifacts import (
    canonical_json_sha256,
    file_sha256,
    tree_sha256_hex,
)

ABLATION_BT_VARIANTS = tuple(AblationVariant)
ABLATION_BT_PAIR_COUNT = len(tuple(combinations(ABLATION_BT_VARIANTS, 2)))
ABLATION_BT_TASK_COUNT = 30
ABLATION_BT_JUDGE_CALLS = ABLATION_BT_PAIR_COUNT * ABLATION_BT_TASK_COUNT * 2
ABLATION_BT_ALPHA = 0.1


def run_ablation_bradley_terry(
    analysis_root: str | Path,
    *,
    run_id: str,
    tasks_dir: str | Path,
    env_file: str | Path,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    reasoning_effort: str = DEFAULT_JUDGE_REASONING_EFFORT,
    concurrency: int = 10,
    alpha: float = ABLATION_BT_ALPHA,
) -> dict[str, Any]:
    """Compare each pair of Wiki variants in both orders for every task."""

    if concurrency < 1:
        raise ValueError("Judge concurrency must be positive")
    if not isinstance(judge_model, str) or not judge_model.strip():
        raise ValueError("Judge model must be a non-empty string")
    if not isinstance(reasoning_effort, str) or not reasoning_effort.strip():
        raise ValueError("Judge reasoning effort must be a non-empty string")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or alpha < 0:
        raise ValueError("Bradley-Terry alpha must be a non-negative number")
    alpha = float(alpha)
    run_id = require_analysis_run_id(run_id)
    root = Path(analysis_root).expanduser().resolve()
    definitions = Path(tasks_dir).expanduser().resolve()
    task_ids = sorted(path.stem for path in definitions.glob("*.json"))
    if len(task_ids) != ABLATION_BT_TASK_COUNT:
        raise ValueError(
            f"official AgentSkillOS BT requires {ABLATION_BT_TASK_COUNT} tasks; "
            f"found {len(task_ids)}"
        )

    runs = {variant: root / "runs" / run_id / variant.value for variant in ABLATION_BT_VARIANTS}
    manifests = {variant: read_analysis_manifest(run_root) for variant, run_root in runs.items()}
    validate_ranking_manifests(
        manifests,
        task_ids=task_ids,
    )
    for variant, run_root in runs.items():
        for task_id in task_ids:
            result = load_analysis_terminal_result(
                run_root / task_id,
                expected_task_id=task_id,
            )
            if result is None or result.status != "completed":
                raise ValueError(
                    f"Bradley-Terry requires a completed terminal result: {variant.value}/{task_id}"
                )
            if not (run_root / task_id / "workspace").is_dir():
                raise FileNotFoundError(
                    f"Bradley-Terry found no workspace: {variant.value}/{task_id}"
                )

    ranking_root = root / "rankings" / run_id
    checkpoint_dir = ranking_root / "checkpoints"
    labels = [variant.value for variant in ABLATION_BT_VARIANTS]
    identity = {
        "schema_version": 1,
        "protocol_version": ABLATION_PROTOCOL_VERSION,
        "run_id": run_id,
        "methods": [
            {
                "variant": variant.value,
                "manifest_sha256": file_sha256(runs[variant] / "run_manifest.json"),
            }
            for variant in ABLATION_BT_VARIANTS
        ],
        "task_ids": task_ids,
        "artifact_path_policy": ARTIFACT_PATH_POLICY,
        "task_definitions_sha256": tree_sha256_hex(definitions),
        "task_inputs_sha256": ranking_task_inputs_sha256(runs, task_ids),
        "judge": {
            "model": judge_model,
            "reasoning_effort": reasoning_effort,
        },
        "bt_alpha": alpha,
        "pair_count": ABLATION_BT_PAIR_COUNT,
        "judge_call_count": ABLATION_BT_JUDGE_CALLS,
    }
    identity_sha256 = ensure_ranking_checkpoint(checkpoint_dir, identity)

    checkpoint_store = _RankingStatusCheckpointStore(CheckpointStore(checkpoint_dir), {})
    env = build_claude_code_sdk_env(
        env_file,
        model=judge_model,
        reasoning_effort=reasoning_effort,
    )

    async def forced_query(*args: Any, **kwargs: Any) -> str:
        return await _query_with_model(query_judge, judge_model, *args, **kwargs)

    async def official_comparison(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return await compare_artifacts(*args, query=forced_query, **kwargs)

    with _patched_environment(env):
        result = asyncio.run(
            run_ranking(
                runs=[runs[variant] for variant in ABLATION_BT_VARIANTS],
                labels=labels,
                tasks_dir=definitions,
                comparison_runner=official_comparison,
                task_id=None,
                category=None,
                concurrency=concurrency,
                alpha=alpha,
                checkpoint_store=checkpoint_store,
            )
        )

    result = _publish_ranking_result(
        result,
        run_id=run_id,
        identity_sha256=identity_sha256,
        task_ids=task_ids,
        judge_model=judge_model,
        reasoning_effort=reasoning_effort,
        alpha=alpha,
    )
    ranking_root.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        ranking_root / "ranking.json",
        json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n",
    )
    return result


def validate_ranking_manifests(
    manifests: Mapping[AblationVariant, dict[str, Any]],
    *,
    task_ids: list[str],
) -> None:
    """Validate the controlled inputs shared by the five variants."""

    if set(manifests) != set(ABLATION_BT_VARIANTS):
        raise ValueError("Bradley-Terry requires exactly the five ablation manifests")
    reference = manifests[AblationVariant.FULL]
    reference_method = dict(reference["method_config"])
    reference_method.pop("run_id", None)
    bundle_manifest_sha256 = reference["analysis"].get("bundle_manifest_sha256")
    preserved_candidates = reference["analysis"].get("candidate_digests")
    for variant in ABLATION_BT_VARIANTS:
        manifest = manifests[variant]
        analysis = manifest["analysis"]
        if analysis.get("variant") != variant.value or manifest.get("task_ids") != task_ids:
            raise ValueError(f"analysis run manifest identity does not match: {variant.value}")
        candidate_digests = analysis.get("candidate_digests")
        bundle_digests = analysis.get("bundle_digests")
        if (
            not isinstance(candidate_digests, dict)
            or set(candidate_digests) != set(task_ids)
            or not isinstance(bundle_digests, dict)
            or set(bundle_digests) != set(task_ids)
        ):
            raise ValueError(f"analysis candidate or bundle coverage is invalid: {variant.value}")
        if analysis.get("bundle_manifest_sha256") != bundle_manifest_sha256:
            raise ValueError(f"analysis runs do not share bundle snapshots: {variant.value}")
        for field in ("executor", "graph"):
            if manifest.get(field) != reference.get(field):
                raise ValueError(f"analysis runs differ in controlled configuration: {field}")
        method = dict(manifest["method_config"])
        method.pop("run_id", None)
        if method != reference_method:
            raise ValueError("analysis runs differ in controlled method configuration")
        if (
            variant is not AblationVariant.NO_GRAPH_EXPANSION
            and candidate_digests != preserved_candidates
        ):
            raise ValueError(f"non-localization variant changed candidate order: {variant.value}")


def ranking_task_inputs_sha256(
    runs: Mapping[AblationVariant, Path],
    task_ids: list[str],
) -> str:
    """Hash every terminal result and workspace consumed by the BT ranking."""

    return canonical_json_sha256(
        {
            variant.value: {
                task_id: _task_input_identity(runs[variant] / task_id, task_id)
                for task_id in task_ids
            }
            for variant in ABLATION_BT_VARIANTS
        }
    )


def _task_input_identity(task_root: Path, task_id: str) -> dict[str, str]:
    result = load_analysis_terminal_result(task_root, expected_task_id=task_id)
    if result is None:
        raise FileNotFoundError(f"Bradley-Terry found no terminal result: {task_id}")
    workspace = task_root / "workspace"
    if not workspace.is_dir():
        raise FileNotFoundError(f"Bradley-Terry found no workspace: {task_id}")
    return {
        "workspace_sha256": tree_sha256_hex(workspace),
        "task_result_sha256": file_sha256(task_root / "result.json"),
    }


def _publish_ranking_result(
    result: dict[str, Any],
    *,
    run_id: str,
    identity_sha256: str,
    task_ids: list[str],
    judge_model: str,
    reasoning_effort: str,
    alpha: float,
) -> dict[str, Any]:
    payload = dict(result)
    payload["schema_version"] = 1
    payload["protocol_version"] = ABLATION_PROTOCOL_VERSION
    payload["run_id"] = run_id
    payload["artifact_path_policy"] = ARTIFACT_PATH_POLICY
    payload["ranking_identity_sha256"] = identity_sha256
    payload["methods"] = [
        {key: value for key, value in method.items() if key != "path"}
        for method in result.get("methods", [])
    ]
    payload["ranking"] = [
        {key: value for key, value in row.items() if key != "path"}
        for row in result.get("ranking", [])
    ]
    payload["judge"] = {
        "model": judge_model,
        "reasoning_effort": reasoning_effort,
    }
    payload["bt_params"] = {"alpha": alpha}
    payload["task_coverage"] = {
        "expected_task_count": len(task_ids),
        "task_ids": task_ids,
    }
    return payload


__all__ = [
    "ABLATION_BT_ALPHA",
    "ABLATION_BT_JUDGE_CALLS",
    "ABLATION_BT_PAIR_COUNT",
    "ABLATION_BT_VARIANTS",
    "ensure_ranking_checkpoint",
    "ranking_task_inputs_sha256",
    "run_ablation_bradley_terry",
    "validate_ranking_manifests",
]

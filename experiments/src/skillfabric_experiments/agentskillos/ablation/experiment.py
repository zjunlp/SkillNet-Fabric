"""Replay the five interventions on the same 30 released candidate bundles."""

import shutil
from pathlib import Path

from skillfabric_experiments.agentskillos.ablation.aggregate import validate_ranking_output
from skillfabric_experiments.agentskillos.ablation.bundles import build_bundles
from skillfabric_experiments.agentskillos.ablation.judging import run_ablation_bradley_terry
from skillfabric_experiments.agentskillos.ablation.protocol import (
    AblationVariant,
    require_analysis_run_id,
)
from skillfabric_experiments.agentskillos.ablation.runner import run_ablation_experiment
from skillfabric_experiments.agentskillos.ablation.snapshots import published_bundles
from skillfabric_experiments.agentskillos.experiment import configuration, export_tasks, pool_inputs
from skillfabric_experiments.agentskillos.tasks import load_tasks
from skillfabric_experiments.batch import Batch
from skillfabric_experiments.core.artifacts import atomic_write_json
from skillfabric_experiments.paper import PROFILES

INPUTS = "runs/agentskillos/ablation/inputs"


def plan(batch: Batch) -> dict:
    require_analysis_run_id(batch.root.name)
    tasks = pool_inputs(batch, ("500",))
    config = configuration(batch, "500", 0, ablation=True)
    profile = PROFILES.load("agentskillos/ablation")
    if profile["run"]["variants"] != [v.value for v in AblationVariant]:
        raise ValueError("Ablation variants differ from the paper protocol")
    snapshots = published_bundles(batch.artifacts / INPUTS, tasks)
    return {
        "graphs": ["agentskillos/500"],
        "inputs": ["data/agentskillos", INPUTS],
        "run": profile["run"],
        "tasks": len(snapshots),
        "executor": config.model,
        "reasoning_effort": config.reasoning_effort,
        "method_config": config.method_config(),
        "judge": profile["judge"],
        "comparison_directions": len(tasks) * len(AblationVariant) * (len(AblationVariant) - 1),
    }


def run(batch: Batch, root: Path):
    config = configuration(batch, "500", 0, ablation=True)
    tasks = load_tasks(config.tasks_dir)
    inputs = batch.artifacts / INPUTS
    published = published_bundles(inputs, tasks)
    work = batch.work / "agentskillos/ablation"
    bundles = work / "bundles"
    snapshots = build_bundles(
        config, tasks, root=bundles, bundle_builder=lambda _, task: published[task.task_id].bundle
    )
    if snapshots != published:
        raise ValueError("Resumed candidates differ from the released task bundles")
    run_id = batch.root.name
    for variant in AblationVariant:
        results = run_ablation_experiment(
            config,
            tasks,
            variant=variant,
            bundle_root=bundles,
            analysis_root=work,
            run_id=run_id,
            rerun_failed=batch.retry_infrastructure,
        )
        failed = [r.task_id for r in results if r.status == "failed"]
        if failed:
            raise ValueError(
                f"BT requires all completed tasks. Failed {variant}: {failed}. See {work / 'runs' / run_id}."
            )
        export_tasks(
            batch,
            work / "runs" / run_id / variant.value,
            root / "variants" / variant.value,
            "500",
            sorted(published),
            ablation=True,
        )
    judge = PROFILES.load("agentskillos/ablation")["judge"]
    scores = run_ablation_bradley_terry(
        work,
        run_id=run_id,
        tasks_dir=config.tasks_dir,
        env_file=batch.env,
        judge_model=judge["model"],
        reasoning_effort=judge["reasoning_effort"],
        concurrency=judge["concurrency"],
        alpha=judge["alpha"],
    )
    validate_ranking_output(
        scores,
        run_id=run_id,
        task_ids=sorted(published),
        judge_model=judge["model"],
        reasoning_effort=judge["reasoning_effort"],
        alpha=judge["alpha"],
    )
    atomic_write_json(root / "scores/results.json", scores)
    shutil.copytree(inputs, root / "inputs")

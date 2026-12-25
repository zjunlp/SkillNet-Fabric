"""AgentSkillOS execution and pairwise comparisons with the released baselines."""

import logging
import shutil
from contextlib import contextmanager
from pathlib import Path

from skillfabric_experiments.agentskillos.config import (
    TIER_SKILL_DIRECTORIES,
    validate_graph_workspace,
)
from skillfabric_experiments.agentskillos.ranking import run_bradley_terry
from skillfabric_experiments.agentskillos.report import (
    BASELINES,
    METHODS,
    baseline,
    verify_baseline,
)
from skillfabric_experiments.agentskillos.runner import LOGGER, run_experiment
from skillfabric_experiments.agentskillos.settings import AgentSkillOSSettings
from skillfabric_experiments.agentskillos.tasks import load_tasks
from skillfabric_experiments.batch import Batch
from skillfabric_experiments.paper import POOLS, PROFILES, executors
from skillfabric_experiments.paths import EXPERIMENT_ROOT

BASELINE_ROOT = "runs/agentskillos/main/baselines"


def pool_inputs(batch: Batch, tiers: tuple[str, ...]):
    data = batch.artifacts / "data/agentskillos"
    tasks = load_tasks(data / "bench/tasks")
    if len(tasks) != 30 or len({task.task_id for task in tasks}) != 30:
        raise ValueError("Expected 30 unique AgentSkillOS tasks")
    for tier in tiers:
        validate_graph_workspace(
            tier,
            batch.artifacts / "graphs/agentskillos" / tier,
            skill_root=data / TIER_SKILL_DIRECTORIES[tier],
        )
    return tasks


def plan(batch: Batch) -> dict:
    tasks = pool_inputs(batch, POOLS)
    tasks_dir = batch.artifacts / "data/agentskillos/bench/tasks"
    base = batch.artifacts / BASELINE_ROOT
    roster = sorted(task.task_id for task in tasks)
    for executor in executors("agentskillos"):
        for method, label in zip(BASELINES, METHODS[:-1], strict=True):
            shared = method == "without_skills"
            for tier in POOLS[:1] if shared else POOLS:
                path = baseline(base, method, executor["model"], tier)
                verify_baseline(
                    path, label, executor, list(POOLS) if shared else [tier], roster, tasks_dir
                )
    profile = PROFILES.load("agentskillos/base")
    return {
        "inputs": ["data/agentskillos", BASELINE_ROOT],
        "graphs": [f"agentskillos/{t}" for t in POOLS],
        "tasks": len(tasks),
        "executions": len(tasks) * len(POOLS) * len(profile["run"]["executors"]),
        "comparison_directions": len(tasks)
        * len(POOLS)
        * len(profile["run"]["executors"])
        * len(METHODS)
        * (len(METHODS) - 1),
        "pool_parallel": profile["pool_parallel"],
        "run": profile["run"],
        "routing": profile["routing"],
        "execution": profile["execution"],
        "planning": profile["planning"],
        "judge": PROFILES.load("agentskillos/ranking")["judge"],
        "baseline_methods": METHODS[:-1],
        "automatic_loss": "native status failed",
    }


def configuration(batch: Batch, tier: str, index: int, *, ablation: bool = False):
    layers = ["agentskillos/base", f"agentskillos/{tier}"]
    if ablation:
        layers.append("agentskillos/ablation")
    profile = PROFILES.load(*layers)
    if not ablation:
        run = profile["run"]
        executor = run["executors"][index]
        run["parallel"] = (
            profile["pool_parallel"].get(executor["model"], {}).get(tier, run["parallel"])
        )
    data = batch.artifacts / "data/agentskillos"
    profile["dataset"]["tasks"] = str(data / "bench/tasks")
    profile["tier"]["skill_root"] = str(data / TIER_SKILL_DIRECTORIES[tier])
    profile["paths"].update(
        env_file=str(batch.env), runs_root=str(batch.work / "agentskillos/main")
    )
    settings = AgentSkillOSSettings.from_profile(
        profile,
        experiment_root=EXPERIMENT_ROOT,
        graph_workspace=batch.graph(f"agentskillos/{tier}"),
        executor_index=index,
        run_id=batch.root.name,
    )
    return settings.to_run_config()


@contextmanager
def execution_log(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(directory / "run.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    level = LOGGER.level
    LOGGER.addHandler(handler)
    LOGGER.setLevel(logging.INFO)
    try:
        yield
    finally:
        LOGGER.setLevel(level)
        LOGGER.removeHandler(handler)
        handler.close()


def export_tasks(
    batch: Batch,
    source: Path,
    target: Path,
    tier: str,
    task_ids: list[str],
    *,
    ablation: bool = False,
):
    inputs = {
        "benchmark": "data/agentskillos/bench",
        "pool_index": f"data/agentskillos/{TIER_SKILL_DIRECTORIES[tier]}/skills.json",
        "graph_manifest": f"graphs/agentskillos/{tier}/reports/artifact_manifest.json",
    }
    if ablation:
        inputs["bundle_manifest"] = "runs/agentskillos/ablation/inputs/manifest.json"
    files = {"tasks": "tasks"}
    for task in task_ids:
        if not (source / task / "result.json").is_file():
            raise ValueError(f"Missing terminal record for {task}")
        if (source / task).is_symlink() or any(p.is_symlink() for p in (source / task).rglob("*")):
            raise ValueError(f"Task output contains a symlink: {source / task}")
        shutil.copytree(
            source / task, target / "tasks" / task, ignore=shutil.ignore_patterns("_eval_renders")
        )
    for file in ("summary.json", "run.log"):
        if (source / file).exists():
            files["log" if file == "run.log" else "summary"] = file
            shutil.copyfile(source / file, target / file)
    batch.manifest(source, target, inputs, files)


def run(batch: Batch, root: Path):
    # Rendering can create files in an evaluated workspace. Rank only private copies.
    base = batch.work / "agentskillos/baselines"
    originals = batch.artifacts / BASELINE_ROOT
    shutil.copytree(originals, base, dirs_exist_ok=True)
    judge = PROFILES.load("agentskillos/ranking")["judge"]
    for index, executor in enumerate(executors("agentskillos")):
        model = executor["model"]
        for tier in POOLS:
            config = configuration(batch, tier, index)
            tasks = load_tasks(config.tasks_dir)
            with execution_log(config.run_root):
                run_experiment(config, tasks)
            export_tasks(
                batch,
                config.run_root,
                root / "skillfabric" / model / tier,
                tier,
                [t.task_id for t in tasks],
            )
            paths = [baseline(base, m, model, tier) / "tasks" for m in BASELINES]
            for directory in [*paths, config.run_root]:
                for task in tasks:
                    (directory / task.task_id / "workspace").mkdir(exist_ok=True)
            runs = [
                f"{path}:{label}"
                for path, label in zip([*paths, config.run_root], METHODS, strict=True)
            ]
            run_bradley_terry(
                runs,
                env_file=batch.env,
                tier=tier,
                executor_model=model,
                executor_reasoning_effort=executor["reasoning_effort"],
                judge_model=judge["model"],
                reasoning_effort=judge["reasoning_effort"],
                tasks_dir=config.tasks_dir,
                checkpoint_dir=batch.work / "agentskillos/judgments" / model / tier,
                explicit_failures_only=True,
                output_path=root / "scores" / model / tier / "results.json",
            )
    shutil.copytree(originals, root / "baselines")

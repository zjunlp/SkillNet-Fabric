"""Run the fixed-budget matrix with independent per-repetition checkpoints."""

import shutil
from dataclasses import replace
from pathlib import Path

from skillfabric_experiments.batch import Batch
from skillfabric_experiments.core.artifacts import atomic_write_json
from skillfabric_experiments.paper import PROFILES
from skillfabric_experiments.paths import EXPERIMENT_ROOT
from skillfabric_experiments.report import read
from skillfabric_experiments.skillrouter.artifacts import load_terminal_result
from skillfabric_experiments.skillrouter.capabilities import preflight
from skillfabric_experiments.skillrouter.data import validate_route_data
from skillfabric_experiments.skillrouter.identity import load_identity_map
from skillfabric_experiments.skillrouter.runner import (
    _build_artifact_manifest,
    prepare_run,
    run_prepared,
)
from skillfabric_experiments.skillrouter.scoring import score_run
from skillfabric_experiments.skillrouter.settings import SkillRouterRunSettings
from skillfabric_experiments.skillrouter.usage import attempt_usage


def plan(batch: Batch) -> dict:
    profile = PROFILES.load("skillrouter/main")
    validation = validate_route_data(
        batch.artifacts / "data/skillrouter",
        scored_tasks_path=EXPERIMENT_ROOT / profile["dataset"]["scored_tasks"],
    )
    load_identity_map(batch.artifacts / "data", data_root=batch.artifacts / "data/skillrouter")
    return {
        "graphs": ["skillrouter"],
        "inputs": ["data/skillrouter", "data/skill_library"],
        "tasks": validation.to_dict()["scored_tasks"],
        "routes": validation.to_dict()["scored_tasks"]
        * len(profile["run"]["budgets"])
        * len(profile["run"]["repetitions"]),
        "model": profile["model"],
        "run": profile["run"],
        "routing": profile["routing"],
    }


def configurations(batch: Batch):
    profile = PROFILES.load("skillrouter/main")
    profile["dataset"].update(
        root=str(batch.artifacts / "data/skillrouter"), identity_root=str(batch.artifacts / "data")
    )
    profile["paths"].update(runs_root=str(batch.work / "skillrouter/main"), env_file=str(batch.env))
    for budget in profile["run"]["budgets"]:
        for repetition in profile["run"]["repetitions"]:
            settings = SkillRouterRunSettings.from_profile(
                profile,
                experiment_root=EXPERIMENT_ROOT,
                graph_workspace=batch.graph("skillrouter"),
                budget=budget,
                repetition=repetition,
                run_id=f"run-{repetition:02d}",
            )
            yield settings.to_run_config()


def execute_matrix(configs, destination, *, method_factory=None):
    """Reuse the same read-only graph validation within a single matrix."""
    first = configs[0]
    identities = load_identity_map(first.identity_root, data_root=first.data_root)
    data = validate_route_data(first.data_root, scored_tasks_path=first.scored_tasks)
    checks = preflight(first, identity_loader=lambda: identities, data_validator=lambda: data)
    if not checks.ready:
        raise ValueError(f"SkillRouter preflight blocked: {checks.capability.blockers}")
    for config in configs:
        options = {} if method_factory is None else {"method_factory": method_factory}
        prepared = prepare_run(
            config, preflight_runner=lambda _: checks, identity_loader=lambda: identities, **options
        )
        run_prepared(prepared)
        score_run(config.run_root, data_root=config.data_root, identity_loader=lambda: identities)
        destination(config)


def export_task(source: Path, target: Path):
    """Project private routing traces into the public task layout."""
    terminal = load_terminal_result(source / "result.json", expected_task_id=source.name)
    target.mkdir(parents=True)
    shutil.copyfile(source / "request.json", target / "request.json")
    trace = source / "attempts/attempt-01/route_trace"
    method_files = []
    reference = trace / "localization_reference.json"
    if reference.is_file():
        data = read(reference)
        ranking = data["ranking"]
        if ranking:
            ranking["relative_path"] = f"../../../../../inputs/candidates/{source.name}.json"
        metadata = terminal.method_metadata.details
        atomic_write_json(
            target / "localization.json",
            {
                "task_id": source.name,
                "condition": data["condition"],
                "localization_budget": metadata["localization_budget"],
                "candidate_count": data["wiki"]["candidate_count"],
                "query": read(trace / "query.json")["query"],
                "ranking": ranking,
            },
        )
        method_files.append("localization.json")
    paths = [trace / "route.json", trace / "explorer/closure.json"]
    if not reference.is_file():
        paths.insert(0, trace / "query.json")
    for path in paths:
        if path.is_file():
            relative = path.relative_to(trace)
            (target / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target / relative)
            method_files.append(relative.as_posix())
    attempts = []
    for attempt in terminal.attempts:
        prefix = Path(f"explorer/attempts/attempt-{attempt.attempt:02d}")
        files = []
        for path in sorted((trace / prefix).glob("*")):
            if path.is_file() and not path.name.startswith("."):
                relative = path.relative_to(trace)
                (target / prefix).mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target / relative)
                files.append(relative.as_posix())
        attempts.append(replace(attempt, artifact_paths=tuple(files)))
    manifest = _build_artifact_manifest(
        target, method_artifacts=tuple(method_files), attempts=tuple(attempts)
    )
    public = replace(
        terminal,
        method_artifacts=tuple(method_files),
        attempts=tuple(attempts),
        artifact_manifest=manifest,
    )
    atomic_write_json(target / "result.json", public.to_dict())


def export(batch: Batch, source: Path, target: Path, *, analysis: bool = False):
    for task in read(source / "run_manifest.json")["dataset"]["task_ids"]:
        export_task(source / "tasks" / task, target / "tasks" / task)
    for name in (
        "summary.json",
        "diagnostics.jsonl",
        "per_task_metrics.jsonl",
        "schedule.json",
        "run.log",
    ):
        shutil.copyfile(source / name, target / name)
    inputs = {
        "benchmark": "data/skillrouter/bench/manifest.json",
        "library_manifest": "data/skill_library/manifest.json",
        "gold_manifest": "data/skillrouter/gold/manifest.json",
        "graph_manifest": "graphs/skillrouter/reports/artifact_manifest.json",
    }
    files = {
        "tasks": "tasks",
        "summary": "summary.json",
        "diagnostics": "diagnostics.jsonl",
        "schedule": "schedule.json",
        "per_task_metrics": "per_task_metrics.jsonl",
        "log": "run.log",
    }
    if analysis:
        inputs["localization_manifest"] = "runs/skillrouter/localization/inputs/manifest.json"
    else:
        files["attempt_usage"] = "attempt_usage.json"
        atomic_write_json(target / files["attempt_usage"], attempt_usage(target))
    batch.manifest(source, target, inputs, files)


def run(batch: Batch, root: Path):
    def publish(config):
        target = root / "skillfabric" / config.model / f"K{config.budget}" / config.run_id
        export(batch, config.run_root, target)

    execute_matrix(list(configurations(batch)), publish)

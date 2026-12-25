"""Run all five SkillsBench conditions with per-task preparation and three trials."""

import json
import shutil
from pathlib import Path

from skillfabric.planner.package import _render_execution_prompt, validate_planner_output

from skillfabric_experiments.batch import Batch
from skillfabric_experiments.core.artifacts import atomic_write_json, atomic_write_text
from skillfabric_experiments.paper import BENCH_METHODS, PROFILES, bench_path, executors
from skillfabric_experiments.report import read, verify_selection
from skillfabric_experiments.skillsbench.benchmark import validate_benchmark_release
from skillfabric_experiments.skillsbench.config import TRIAL_SLOTS
from skillfabric_experiments.skillsbench.corpus import release_corpus
from skillfabric_experiments.skillsbench.gold import load_gold_layer
from skillfabric_experiments.skillsbench.history import execution_history
from skillfabric_experiments.skillsbench.models import TaskPreparation, TrialRecord
from skillfabric_experiments.skillsbench.packages import load_package_catalog, resolve_package_batch


def plan(batch: Batch) -> dict:
    data = batch.artifacts / "data/skillsbench"
    bench = validate_benchmark_release(data / "bench")
    load_gold_layer(data / "gold", expected_task_ids=bench.task_ids)
    corpus = release_corpus(batch.artifacts)
    catalog = load_package_catalog(data / "runtime")
    resolved = resolve_package_batch(catalog, sorted(catalog), {})
    if resolved.unresolved_canonical_ids:
        raise ValueError("Incomplete runtime package store")
    profile = PROFILES.load("skillsbench/base", "skillsbench/skillfabric")
    return {
        "graphs": ["skillsbench"],
        "inputs": ["data/skill_library", "data/skillsbench"],
        "tasks": bench.task_count,
        "runtime_packages": len(catalog),
        "skillfabric_preparations": bench.task_count * len(profile["run"]["executors"]),
        "trials": bench.task_count
        * len(profile["run"]["executors"])
        * len(BENCH_METHODS)
        * len(TRIAL_SLOTS),
        "pool_size": corpus["skill_count"],
        "methods": {
            method: PROFILES.load("skillsbench/base", f"skillsbench/{method}")["run"]
            for method in BENCH_METHODS
        },
        "routing": profile["routing"],
        "planning": profile["planning"],
        "aggregation": profile["aggregation"],
    }


def preparation_evidence(source: Path) -> dict:
    """Bind the sealed task selections to the actual route and Planner output."""
    evidence = {}
    for item in read(source / "selection_manifest.json")["task_preparations"]:
        task = item["task_id"]
        path = source / "preparations" / task
        ids = item["selected_canonical_ids"]
        status = item["status"]
        row = {"selected_canonical_ids": ids, "status": status}
        if status != "route_failed":
            verify_selection(path / "route/route.json", ids)
        if status == "prepared":
            prepared = TaskPreparation.from_dict(read(path / "prepared.json"))
            package = path / "execution_package"
            verify_selection(package / "route.json", ids)
            query = read(package / "planner_request.json")["task"]
            output = read(package / "planner_output.json")
            if validate_planner_output(output):
                raise ValueError(f"Invalid Planner output: {package}")
            prompt = _render_execution_prompt(query, output["execution_prompt"])
            if (
                prepared.method_prompt != prompt
                or prepared.prompt_sha256 != item["method_prompt_sha256"]
                or tuple(ids) != prepared.selected_canonical_ids
                or (package / "execution_prompt.md").read_text(encoding="utf-8") != prompt
            ):
                raise ValueError(
                    f"Prepared prompt or selection differs from Planner evidence: {path}"
                )
            row["planner_output"] = output
        if task in evidence:
            raise ValueError(f"Duplicate task preparation: {path}")
        evidence[task] = row
    return evidence


def export(batch: Batch, source: Path, root: Path):
    manifest = read(source / "run_manifest.json")
    history = execution_history(source, manifest)
    for task in manifest["tasks"]:
        task_id = task["task_id"]
        for trial in TRIAL_SLOTS:
            relative = Path(f"trial-{trial:02d}") / task_id
            slot = source / relative
            dest = root / relative
            record = TrialRecord.from_dict(read(slot / "result.json"))
            result = {
                **record.key.to_dict(),
                "model": record.model,
                "difficulty": task["difficulty"],
                "reward": record.reward,
                "attempts": len(record.attempts),
                "execution_events": history.get(relative.as_posix(), []),
                "status": record.status,
                "score": record.reward if record.status == "completed" else 0.0,
                "selected_canonical_ids": list(record.selected_canonical_ids),
            }
            atomic_write_json(dest / "result.json", result)
            if (slot / "final_prompt.md").is_file():
                shutil.copyfile(slot / "final_prompt.md", dest / "final_prompt.md")
            if record.status == "completed":
                atomic_write_text(dest / "reward.txt", f"{record.reward}\n")
    atomic_write_json(root / "usage.json", read(source / "summary.json")["usage"])
    missing = source / "missing_packages.json"
    if missing.is_file():
        shutil.copyfile(missing, root / missing.name)
    artifacts = {"aggregate": "aggregate.json", "trials": [f"trial-{n:02d}" for n in TRIAL_SLOTS]}
    if manifest["identity"]["method_id"] == "skillfabric":
        artifacts["preparations"] = "preparations.json"
        atomic_write_json(root / "preparations.json", preparation_evidence(source))
    batch.manifest(
        source,
        root,
        {
            "benchmark": "data/skillsbench/bench/registry.json",
            "library_manifest": "data/skill_library/manifest.json",
            "gold_manifest": "data/skillsbench/gold/manifest.json",
            "runtime_catalog": "data/skillsbench/runtime/catalog.jsonl",
            "graph_manifest": "graphs/skillsbench/reports/artifact_manifest.json",
        },
        artifacts,
    )


def stages(batch: Batch, source: Path, method: str, index: int):
    from skillfabric_experiments.skillsbench.cli import build_parser

    parser = build_parser()
    data = batch.artifacts / "data/skillsbench"
    paths = {
        "paths.env_file": batch.env,
        "paths.package_store": data / "runtime",
        "dataset.release_root": data / "bench",
        "paths.corpus_manifest": batch.work / "skillsbench/corpus.json",
    }
    if method == "golden_skills":
        paths["paths.gold_layer"] = data / "gold"
    options = ["--executor-index", str(index), "--run-root", str(source)]
    if method == "skillfabric":
        options += ["--graph-workspace", str(batch.graph("skillsbench"))]
    for key, value in paths.items():
        options += ["--set", f"{key}={json.dumps(str(value))}"]
    commands = []
    if not (source / "selection_manifest.json").exists():
        commands.append(
            ["prepare", "--profile", f"skillsbench/{method}", "--run-id", batch.root.name]
        )
    if not (source / "terminal_results.json").exists():
        commands.append(["package-check", "--freeze-missing"])
    commands.append(["execute"])
    for command in commands:
        if command == ["execute"]:
            execution_history(source, read(source / "run_manifest.json"))
            if method == "skillfabric":
                preparation_evidence(source)
        args = parser.parse_args([*command, *options])
        args.handler(args)


def run(batch: Batch, root: Path):
    atomic_write_json(batch.work / "skillsbench/corpus.json", release_corpus(batch.artifacts))
    for index, executor in enumerate(executors("skillsbench")):
        model = executor["model"]
        for method in BENCH_METHODS:
            source = batch.work / "skillsbench" / method / model / batch.root.name
            stages(batch, source, method, index)
            export(batch, source, bench_path(root, method, model))

"""Share one prepared Wiki per task and localization budget across Explorers."""

import shutil
from pathlib import Path

from skillfabric.storage import Workspace
from skillfabric.wiki.loader import load_wiki_source

from skillfabric_experiments.batch import Batch
from skillfabric_experiments.core.artifacts import atomic_write_json
from skillfabric_experiments.paper import PROFILES, scope_path
from skillfabric_experiments.paths import EXPERIMENT_ROOT
from skillfabric_experiments.report import read
from skillfabric_experiments.skillrouter.data import load_scored_tasks
from skillfabric_experiments.skillrouter.experiment import execute_matrix, export
from skillfabric_experiments.skillrouter.localization_analysis.method import (
    LocalizationAnalysisMethod,
)
from skillfabric_experiments.skillrouter.localization_analysis.preparation import (
    prepare_localization_store,
)
from skillfabric_experiments.skillrouter.localization_analysis.settings import (
    LocalizationAnalysisSettings,
)
from skillfabric_experiments.skillrouter.localization_analysis.store import (
    LocalizationStore,
    LocalizationStoreManifest,
)
from skillfabric_experiments.skillrouter.report import PROTOCOL, rankings

INPUTS = "runs/skillrouter/localization/inputs"


def settings(batch: Batch) -> LocalizationAnalysisSettings:
    profile = PROFILES.load("skillrouter/localization")
    data = batch.artifacts / "data"
    work = batch.work / "skillrouter/localization"
    profile["dataset"].update(root=str(data / "skillrouter"), identity_root=str(data))
    profile["paths"].update(
        store_root=str(work / "store"), runs_root=str(work / "runs"), env_file=str(batch.env)
    )
    config = LocalizationAnalysisSettings.from_profile(
        profile, experiment_root=EXPERIMENT_ROOT, graph_workspace=batch.graph("skillrouter")
    )
    if config.protocol != PROTOCOL:
        raise ValueError("Localization profile differs from the paper protocol")
    return config


def configurations(config: LocalizationAnalysisSettings):
    return [
        config.run_config(model=model, localization_budget=n, repetition=rep)
        for model in config.models
        for n in config.localization_budgets
        for rep in config.repetitions
    ]


def plan(batch: Batch) -> dict:
    config = settings(batch)
    tasks = load_scored_tasks(config.data_root, scored_tasks_path=config.scored_tasks)
    inputs = batch.artifacts / INPUTS
    manifest = LocalizationStoreManifest.from_public(read(inputs / "manifest.json"))
    count = sum(1 for _ in rankings(inputs, tasks, manifest))
    return {
        "graphs": ["skillrouter"],
        "inputs": ["data/skillrouter", "data/skill_library", INPUTS],
        "tasks": count,
        "protocol": config.protocol.to_dict(),
        "cells": len(configurations(config)),
        "routes": count * len(configurations(config)),
        "execution": PROFILES.load("skillrouter/localization")["execution"],
    }


def run(batch: Batch, root: Path):
    config = settings(batch)
    tasks = load_scored_tasks(config.data_root, scored_tasks_path=config.scored_tasks)
    inputs = batch.artifacts / INPUTS
    manifest = prepare_localization_store(
        store_root=config.store_root,
        graph_workspace=config.graph_workspace,
        data_root=config.data_root,
        identity_root=config.identity_root,
        scored_tasks=config.scored_tasks,
        env_file=config.env_file,
        protocol=config.protocol,
        published_inputs=inputs,
    )
    store = LocalizationStore(config.store_root, manifest, config.protocol)
    source = load_wiki_source(Workspace(config.graph_workspace))
    released = read(inputs / "manifest.json")
    public = manifest.public_manifest()
    if public["rankings"] != released["rankings"]:
        raise ValueError("Localization rankings differ from the release")
    # Source redactions change Wiki file hashes but leave candidate manifests intact.
    for task in tasks:
        for label, rows in manifest.finite_wikis.items():
            reference = released["finite_wikis"][label][task.task_id]
            if rows[task.task_id].manifest_sha256 != reference["manifest_sha256"]:
                raise ValueError(f"Changed Wiki candidates: {label}/{task.task_id}")
    if manifest.full_pool_wiki.manifest_sha256 != released["full_pool_wiki"]["manifest_sha256"]:
        raise ValueError("Changed full-pool Wiki candidates")
    atomic_write_json(root / "inputs/manifest.json", public)
    shutil.copytree(inputs / "candidates", root / "inputs/candidates")

    def method_factory(_name, run_config):
        return LocalizationAnalysisMethod(run_config, store=store, tasks=tasks, source=source)

    def publish(run_config):
        target = scope_path(root, run_config.model, run_config.condition)
        export(batch, run_config.run_root, target, analysis=True)

    execute_matrix(configurations(config), publish, method_factory=method_factory)

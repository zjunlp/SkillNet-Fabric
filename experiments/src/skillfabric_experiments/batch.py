"""Bind each invocation to one input snapshot, protocol and resumable workspace."""

from __future__ import annotations

import platform
import sys
from contextlib import redirect_stdout, suppress
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory

import skillfabric

from skillfabric_experiments.core.artifacts import (
    atomic_write_json,
    canonical_json_sha256,
    file_sha256_hex,
    tree_sha256_hex,
)
from skillfabric_experiments.core.graph import inspect_graph_workspace
from skillfabric_experiments.core.locking import FileLock
from skillfabric_experiments.core.runs import build_run_provenance
from skillfabric_experiments.core.values import reject_symlink_components, require_safe_component
from skillfabric_experiments.core.workspace import graph_inputs, prepare_graph, separate_paths
from skillfabric_experiments.paper import EXPERIMENTS
from skillfabric_experiments.paths import CONFIG_ROOT
from skillfabric_experiments.report import Report, read


@dataclass(frozen=True)
class Batch:
    artifacts: Path
    root: Path
    env: Path
    retry_infrastructure: bool = False

    @property
    def work(self) -> Path:
        return self.root / "work"

    @property
    def runs(self) -> Path:
        return self.root / "runs"

    def graph(self, name: str) -> Path:
        return self.work / "graphs" / name

    def manifest(self, source: Path, dest: Path, inputs: dict, artifacts: dict) -> None:
        record = read(source / "run_manifest.json")
        if "identity" in record and record["identity"].get("graph_workspace"):
            record["identity"]["graph_workspace"] = "graphs/skillsbench"
        record.update(
            package_inputs=inputs,
            artifacts=artifacts,
            batch_id=self.root.name,
        )
        atomic_write_json(dest / "run_manifest.json", record)


def adapters():
    from skillfabric_experiments.agentskillos import experiment as agents
    from skillfabric_experiments.agentskillos.ablation import experiment as ablation
    from skillfabric_experiments.skillrouter import experiment as router
    from skillfabric_experiments.skillrouter.localization_analysis import experiment as localization
    from skillfabric_experiments.skillsbench import experiment as bench

    return {
        "skillrouter": router,
        "skillsbench": bench,
        "agentskillos": agents,
        "ablation": ablation,
        "localization": localization,
    }


def batch_provenance(identity: dict) -> dict:
    """Bind a resume to the actual installed code, including local source changes."""
    record = build_run_provenance(identity)
    sources = {}
    for package in (Path(skillfabric.__file__).parent, Path(__file__).parent):
        for path in package.rglob("*.py"):
            sources[path.relative_to(package.parent).as_posix()] = file_sha256_hex(path)
    record["source_sha256"] = canonical_json_sha256(sources)
    versions = record["software_versions"]
    versions["python"] = platform.python_version()
    for name in (
        "benchflow",
        "claude-agent-sdk",
        "faiss-cpu",
        "litellm",
        "numpy",
        "openai",
        "openai-codex",
        "playwright",
    ):
        with suppress(PackageNotFoundError):
            versions[name] = version(name)
    return record


def launch(batch: Batch, selected: list[str], *, dry_run: bool, resume: bool) -> dict:
    require_safe_component(batch.root.name, "run-id")
    separate_paths(batch.artifacts, batch.root)
    reject_symlink_components(batch.root, "batch")
    if not batch.artifacts.is_dir():
        raise FileNotFoundError(
            f"Missing {batch.artifacts}. Run skillfabric-repro download --artifact-root {batch.artifacts}"
        )
    modules = adapters()
    plans = {name: modules[name].plan(batch) for name in selected}
    graph_names = {graph for plan in plans.values() for graph in plan["graphs"]}
    graphs = {
        name: inspect_graph_workspace(batch.artifacts / "graphs" / name)
        for name in sorted(graph_names)
    }
    identity = {
        "run_id": batch.root.name,
        "experiments": plans,
        "config_sha256": tree_sha256_hex(CONFIG_ROOT),
        "graphs": {name: graph.to_manifest() for name, graph in graphs.items()},
    }
    if dry_run:
        return {"dry_run": True, "runs_root": str(batch.runs), **identity}
    if not batch.env.is_file():
        raise FileNotFoundError(f"Missing --env-file: {batch.env}")
    with FileLock(batch.root.parent / f".{batch.root.name}.lock"):
        manifest = batch.root / "batch.json"
        if resume:
            if not manifest.exists():
                raise FileNotFoundError(f"Missing batch manifest: {manifest}")
            saved = read(manifest)
            if saved["identity"] != identity:
                raise ValueError("Batch protocol or inputs changed")
            if saved["provenance"] != batch_provenance(identity):
                raise ValueError("Batch code or software versions changed")
        else:
            if manifest.exists():
                raise FileExistsError(f"Batch exists. Use --resume --run-id {batch.root.name}")
            if batch.root.exists() and any(batch.root.iterdir()):
                raise FileExistsError(f"Nonempty batch without a manifest: {batch.root}")
            saved = {
                "identity": identity,
                "provenance": batch_provenance(identity),
                "input_checksums": {},
                "completed": [],
            }
        inputs: dict[str, Path | dict[str, Path]] = {
            path: batch.artifacts / path for plan in plans.values() for path in plan["inputs"]
        }
        for name, graph in graphs.items():
            inputs[f"graphs/{name}"] = graph_inputs(graph.root)
        checks = saved["input_checksums"]
        for path, source in inputs.items():
            digest = tree_sha256_hex(source)
            if resume and checks.get(path) != digest:
                raise ValueError(f"Batch input changed: {batch.artifacts / path}")
            checks[path] = digest
        if not resume:
            atomic_write_json(manifest, saved)
        prepared_graphs = set()
        for name in selected:
            destination = batch.runs / EXPERIMENTS[name]
            reject_symlink_components(destination, "published experiment")
            if not destination.exists():
                if name in saved["completed"]:
                    raise ValueError(f"Missing published experiment: {name}")
                for key in plans[name]["graphs"]:
                    if key not in prepared_graphs:
                        prepare_graph(graphs[key], batch.graph(key), checks[f"graphs/{key}"])
                        prepared_graphs.add(key)
                with TemporaryDirectory(dir=batch.root) as tmp, redirect_stdout(sys.stderr):
                    staged = Path(tmp) / "runs"
                    target = staged / EXPERIMENTS[name]
                    target.mkdir(parents=True)
                    modules[name].run(batch, target)
                    Report(batch.artifacts, staged, publish=True).compute([name])
                    Report(batch.artifacts, staged, verify=True).compute([name])
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    target.replace(destination)
            else:
                Report(batch.artifacts, batch.runs, verify=True).compute([name])
            if name not in saved["completed"]:
                saved["completed"].append(name)
                atomic_write_json(manifest, saved)
        return {
            "run_id": batch.root.name,
            "completed": saved["completed"],
            "runs_root": str(batch.runs),
        }

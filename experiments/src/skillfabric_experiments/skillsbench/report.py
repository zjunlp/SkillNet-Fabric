"""Recompute SkillsBench task scores from compact trial records."""

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from skillfabric.planner.package import _render_execution_prompt, validate_planner_output

from skillfabric_experiments.core.artifacts import read_regular_bytes
from skillfabric_experiments.paper import BENCH_METHODS, PROFILES, bench_path, executors
from skillfabric_experiments.paths import EXPERIMENT_ROOT
from skillfabric_experiments.report import Report, compare, read
from skillfabric_experiments.skillsbench.aggregate import summarize_tasks
from skillfabric_experiments.skillsbench.benchmark import TaskDefinition, load_benchmark_tasks
from skillfabric_experiments.skillsbench.config import TRIAL_SLOTS, condition_spec
from skillfabric_experiments.skillsbench.corpus import load_corpus_manifest, release_corpus
from skillfabric_experiments.skillsbench.gold import load_gold_layer
from skillfabric_experiments.skillsbench.history import verify_history
from skillfabric_experiments.skillsbench.identity import canonical_runtime_folder
from skillfabric_experiments.skillsbench.models import TERMINAL_STATUSES
from skillfabric_experiments.skillsbench.prompts import build_final_prompt
from skillfabric_experiments.skillsbench.skillrouter_selection import load_skillrouter_selection
from skillfabric_experiments.skillsbench.skillsvote_selection import (
    SkillsVoteSelection,
    load_skillsvote_selection,
)


def trial_score(record: dict, path: Path) -> float:
    status = record["status"]
    reward = record["reward"]
    if status not in TERMINAL_STATUSES:
        raise ValueError(f"Nonterminal trial: {path}")
    if status == "completed":
        if type(reward) not in (float, int) or not 0 <= reward <= 1:
            raise ValueError(f"Invalid reward: {path}")
        value = float(reward)
    else:
        if reward not in (None, 0):
            raise ValueError(f"Failed trial has reward: {path}")
        value = 0.0
    compare(value, record["score"], str(path))
    return value


@dataclass(frozen=True)
class ControlSelections:
    candidates: frozenset[str]
    fixed: dict[str, Mapping[str, tuple[str, ...]]]
    votes: SkillsVoteSelection
    graph: dict

    def verify_trial(
        self,
        path: Path,
        task: TaskDefinition,
        executor: dict,
        record: dict,
        preparation: dict | None = None,
    ) -> str | None:
        ids = record["selected_canonical_ids"]
        method = record["method_id"]
        if not self.candidates.issuperset(ids):
            raise ValueError(f"Unknown selected skill: {path}")
        if method in self.fixed:
            compare(list(self.fixed[method][task.task_id]), ids, str(path))
        if method == "skillsvote":
            slot = self.votes.slot_for(
                **executor, task_id=task.task_id, trial=record["trial"], task_digest=task.digest
            )
            compare(list(slot.selected_canonical_ids), ids, str(path))
        body = task.route_query
        if preparation is not None:
            stage = record["status"]
            status = stage if stage in ("route_failed", "planning_failed") else "prepared"
            compare({"status": status, "selected_canonical_ids": ids}, preparation, str(path))
            if status == "prepared":
                output = preparation["planner_output"]
                if validate_planner_output(output):
                    raise ValueError(f"Invalid recorded Planner output: {path}")
                body = _render_execution_prompt(body, output["execution_prompt"])
        if record["status"] == "completed":
            reward_path = path.with_name("reward.txt")
            compare(record["reward"], float(reward_path.read_text()), str(reward_path))
        prompt = path.with_name("final_prompt.md")
        if record["status"] == "completed" or prompt.exists():
            content = read_regular_bytes(prompt).decode("utf-8")
            if method == "skillfabric" and preparation is None:
                # Compact records store the plan only in the final prompt.
                plan = content.partition("<execution_plan>")[2].removesuffix("</execution_plan>\n")
                if not plan.strip():
                    raise ValueError(f"Missing execution plan: {prompt}")
                body = _render_execution_prompt(body, plan)
            names = [canonical_runtime_folder(skill) for skill in ids]
            if content != build_final_prompt(body, names).prompt:
                raise ValueError(f"Final prompt differs from task or selected skills: {prompt}")
            return content
        return None


def load_controls(artifacts: Path, tasks: tuple[TaskDefinition, ...]) -> ControlSelections:
    """Load baseline selections and candidate IDs for both executors."""
    nodes = load_corpus_manifest(release_corpus(artifacts)).nodes
    task_ids = [task.task_id for task in tasks]
    fixed = {
        "golden_skills": load_gold_layer(
            artifacts / "data/skillsbench/gold", expected_task_ids=task_ids
        ).task_to_canonical_ids,
        "without_skills": dict.fromkeys(task_ids, ()),
    }
    router = PROFILES.load("skillsbench/skillrouter")["paths"]["selection"]
    vote = PROFILES.load("skillsbench/skillsvote")["paths"]["selection"]
    fixed["skillrouter"] = load_skillrouter_selection(
        EXPERIMENT_ROOT / router, expected_task_ids=task_ids, candidate_ids=nodes
    ).task_to_canonical_ids
    slots = load_skillsvote_selection(
        EXPERIMENT_ROOT / vote, expected_task_ids=task_ids, candidate_ids=nodes
    )
    graph = read(artifacts / "graphs/skillsbench/reports/build_summary.json")
    return ControlSelections(frozenset(nodes), fixed, slots, graph)


def verify_manifest(
    root: Path,
    tasks: tuple[TaskDefinition, ...],
    method: str,
    executor: dict,
    controls: ControlSelections,
) -> tuple[bool, dict | None]:
    graph = controls.graph
    profile = PROFILES.load("skillsbench/base", f"skillsbench/{method}")
    condition = condition_spec(method)
    identity = {
        **executor,
        "method_id": method,
        "condition": condition.to_dict(),
        "trials": list(TRIAL_SLOTS),
        "candidate_corpus_sha256": graph["corpus"]["manifest_sha256"]
        if condition.requires_corpus
        else None,
        "graph_build_id": graph["build_id"] if condition.requires_graph else None,
        "embedding": {key: graph["embedding"][key] for key in ("model_id", "dimension")}
        if condition.requires_graph
        else None,
    }
    routing = profile["routing"]
    identity["routing"] = {
        key: routing[key] for key in ("seed_limit", "max_depth", "expanded_limit")
    }
    identity["max_selected_skills"] = routing["max_selected_skills"]
    run = profile["run"]
    identity["parallelism"] = {
        "route": run["route_parallel"],
        "execute": run["execute_parallel"],
        "server_rpm": run["server_rpm"],
    }
    path = root / "run_manifest.json"
    manifest = read(path)
    compare(identity, manifest["identity"], str(root))
    if method == "skillsvote":
        controls.votes.verify_metadata(manifest["identity"].get("method_metadata"), path=path)
    compare(
        [
            {"task_id": task.task_id, "digest": task.digest, "difficulty": task.difficulty}
            for task in tasks
        ],
        manifest["tasks"],
        str(root),
    )

    fresh = "batch_id" in manifest
    if method == "skillfabric" and (fresh or "preparations" in manifest["artifacts"]):
        compare({"preparations": "preparations.json"}, manifest["artifacts"], str(root))
        preparations = read(root / "preparations.json")
        if sorted(preparations) != sorted(t.task_id for t in tasks) or any(
            not isinstance(item, dict) for item in preparations.values()
        ):
            raise ValueError(f"Invalid task preparation roster: {root}")
        return fresh, preparations
    return fresh, None


def calculate(
    root: Path,
    tasks: tuple[TaskDefinition, ...],
    method: str,
    executor: dict,
    controls: ControlSelections | None,
) -> dict:
    model = executor["model"]
    if controls is not None:
        fresh, preparations = verify_manifest(root, tasks, method, executor, controls)
    rows = []
    counts = Counter()
    expected = set()
    for task in sorted(tasks, key=lambda t: t.task_id):
        scores = []
        statuses = []
        selections = []
        shared_prompt = None
        identity = {"task_id": task.task_id, "difficulty": task.difficulty}
        for trial in TRIAL_SLOTS:
            path = root / f"trial-{trial:02d}" / task.task_id / "result.json"
            expected.add(path)
            record = read(path)
            compare(dict(identity, trial=trial, method_id=method, model=model), record, str(path))
            scores.append(trial_score(record, path))
            statuses.append(record["status"])
            ids = record["selected_canonical_ids"]
            if not isinstance(ids, list) or len(set(ids)) != len(ids) or len(ids) > 10:
                raise ValueError(f"Invalid selected skills: {path}")
            selections.append(ids)
            if controls is not None:
                if fresh or "execution_events" in record:
                    verify_history(record, path)
                preparation = preparations[task.task_id] if preparations is not None else None
                prompt = controls.verify_trial(path, task, executor, record, preparation)
                if method != "skillsvote" and prompt is not None:
                    if shared_prompt is not None and prompt != shared_prompt:
                        raise ValueError(f"Final prompt changed across trials: {path}")
                    shared_prompt = prompt
        if method == "skillfabric" and any(value != selections[0] for value in selections):
            raise ValueError(f"Selection changed across trials: {task.task_id}")
        counts.update(statuses)
        rows.append(dict(identity, trial_scores=scores, trial_statuses=statuses, mean=mean(scores)))
    if expected != set(root.glob("*/*/result.json")):
        raise ValueError(f"Unexpected trial roster: {root}")
    return {
        "method_id": method,
        "model": model,
        "task_count": len(tasks),
        "trial_slots": list(TRIAL_SLOTS),
        "status_counts": dict(counts),
        "aggregates": summarize_tasks(rows),
        "tasks": rows,
    }


def skillsbench(report: Report, root: Path) -> dict:
    tasks = load_benchmark_tasks(report.artifacts / "data/skillsbench/bench")
    controls = load_controls(report.artifacts, tasks) if report.verify else None
    rows = {}
    for executor in executors("skillsbench"):
        model = executor["model"]
        rows[model] = {}
        for method in BENCH_METHODS:
            path = bench_path(root, method, model)
            aggregate = calculate(path, tasks, method, executor, controls)
            if (path / "usage.json").is_file():
                aggregate["usage"] = read(path / "usage.json")
            report.summary(path / "aggregate.json", aggregate)
            rows[model][method] = {
                key: 100 * item["mean"] for key, item in aggregate["aggregates"].items()
            }
            rows[model][method]["status_counts"] = aggregate["status_counts"]
    return {"table_2_percent": rows}

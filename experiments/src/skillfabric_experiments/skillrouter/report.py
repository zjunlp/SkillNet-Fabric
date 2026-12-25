"""Recompute SkillRouter scores, candidate coverage, and usage from saved runs."""

from pathlib import Path

from skillfabric_experiments.core.artifacts import iter_jsonl
from skillfabric_experiments.paper import PROFILES, scope_path
from skillfabric_experiments.report import Report, compare, read, verify_selection
from skillfabric_experiments.skillrouter.aggregation import summarize_runs
from skillfabric_experiments.skillrouter.artifacts import load_terminal_result, sanitize_text
from skillfabric_experiments.skillrouter.data import (
    canonical_json_sha256,
    load_scored_tasks,
    load_scoring_labels,
)
from skillfabric_experiments.skillrouter.identity import IdentityMap, load_identity_map
from skillfabric_experiments.skillrouter.localization_analysis.aggregation import (
    AnalysisRunScores,
    AnalysisTaskScore,
    build_analysis_report,
)
from skillfabric_experiments.skillrouter.localization_analysis.protocol import (
    PAPER_ANALYSIS_PROTOCOL as PROTOCOL,
)
from skillfabric_experiments.skillrouter.localization_analysis.ranking import load_task_ranking
from skillfabric_experiments.skillrouter.localization_analysis.store import (
    LocalizationStoreManifest,
)
from skillfabric_experiments.skillrouter.models import (
    AttemptRecord,
    BenchmarkTask,
    RouteRequest,
    TerminalResult,
)
from skillfabric_experiments.skillrouter.runner import _validate_result_artifacts
from skillfabric_experiments.skillrouter.scoring import score_terminals
from skillfabric_experiments.skillrouter.skillfabric_prompt import (
    SKILLROUTER_PROMPT_ID,
    build_skillrouter_prompt_spec,
)
from skillfabric_experiments.skillrouter.usage import attempt_usage


def routing_inputs(root: Path):
    data = root / "data/skillrouter"
    labels = {
        x.task_id: x for x in load_scoring_labels(data).records if x.task_type != "generic_only"
    }
    if len(labels) != 75 or any(not x.core_gt_ids for x in labels.values()):
        raise ValueError("Expected 75 scored tasks with nonempty core labels")
    identities = load_identity_map(root / "data", data_root=data)
    tasks = {task.task_id: task for task in load_scored_tasks(data)}
    if tasks.keys() != labels.keys():
        raise ValueError("Routing roster differs from the scored tasks")
    return labels, identities, tasks


def verify_scores(root: Path, metrics, diagnostics, summary: dict, *, main: bool) -> None:
    """Compare recomputed metrics with the fields shared by both report schemas."""
    for name, rows in (("per_task_metrics", metrics), ("diagnostics", diagnostics)):
        path = root / f"{name}.jsonl"
        recorded = sorted(iter_jsonl(path, label=str(path)), key=lambda row: row["task_id"])
        expected = [row.to_dict() for row in rows]
        if len(recorded) != len(expected):
            raise ValueError(f"Unexpected number of {name} rows: {path}")
        for row, saved in zip(expected, recorded, strict=True):
            del row["schema_version"]
            if name == "diagnostics" and not main and saved["schema_version"] == 2:
                # The v2 localization summary reports costs only at run level.
                del row["cost"]
        compare(expected, recorded, str(path))
    path = root / "summary.json"
    fields = {k: v for k, v in summary.items() if k not in ("schema_version", "method")}
    compare(fields, read(path), str(path))
    path = root / "schedule.json"
    scheduled = sorted(read(path)["tasks"], key=lambda row: row["task_id"])
    compare(
        [{"task_id": row.task_id, "terminal_status": row.status} for row in metrics],
        scheduled,
        str(path),
    )
    if main:
        path = root / "attempt_usage.json"
        usage = attempt_usage(root)
        del usage["usage"]["scope"]  # Some scope labels include an unused selector stage.
        compare(usage, read(path), str(path))


def verify_attempt(
    folder: Path, task: BenchmarkTask, result: TerminalResult, attempt: AttemptRecord
) -> None:
    path = folder / "attempt.json"
    record = read(path)
    compare({"attempt": attempt.attempt, "status": attempt.status}, record, str(path))
    if (record["usage"] or {}) != attempt.to_dict()["usage"]:
        raise ValueError(f"Attempt usage differs from terminal record: {path}")
    if attempt.status == "completed":
        compare({"valid": True, "errors": []}, record["validation"], str(path))
    spec = folder / "prompt_spec.json"
    if not spec.exists():
        spec = folder / "prompt.json"
    if attempt.status == "failed" and not spec.exists() and not (folder / "backend.json").exists():
        return
    prompt = read(spec)
    expected = build_skillrouter_prompt_spec(
        query=task.instruction_text,
        task_wiki_root=prompt["query_wiki_root"],
        max_selected_skills=result.budget,
        required_selected_skills=result.budget,
    )
    fields = (
        "prompt_id",
        "max_selected_skills",
        "required_selected_skills",
        "tool_budget",
        "allowed_tools",
    )
    compare({key: expected[key] for key in fields}, prompt, str(spec))
    compare(sanitize_text(expected["user_prompt"]), prompt["user_prompt"], str(spec))
    system = expected["system_prompt"]
    contract = expected["execution_contract"]
    if spec.name == "prompt.json" and prompt.get("permission_profile") == "skillfabric-query-wiki":
        # The query-wiki template repeats the final citation sentence.
        line = "  citation manifest, not an exploration metric."
        system = system.replace(line, f"{line} It is a\n{line}")
        contract = dict(contract, filesystem_scope="query-wiki-root")
    compare(contract, prompt["execution_contract"], str(spec))
    compare(sanitize_text(system), prompt["system_prompt"], str(spec))
    backend = folder / "backend.json"
    compare(
        {
            "model": result.method_metadata.model,
            "reasoning_effort": result.method_metadata.reasoning_effort,
            "prompt_id": SKILLROUTER_PROMPT_ID,
            "execution_contract": contract,
        },
        read(backend),
        str(backend),
    )


def verify_route(
    directory: Path, task: BenchmarkTask, result: TerminalResult, *, main: bool
) -> None:
    request = RouteRequest.from_dict(read(directory / "request.json"))
    if request != RouteRequest(result.run_id, result.trace_id, task, result.budget):
        raise ValueError(f"Route request differs from task or terminal identity: {directory}")
    if main:
        compare(
            {"query": sanitize_text(task.instruction_text)},
            read(directory / "query.json"),
            str(directory),
        )
    _validate_result_artifacts(directory, result)
    explorer = directory / "explorer"
    succeeded = result.status == "completed_nonempty"
    winner = result.attempts[-1].attempt if succeeded else None
    closure = explorer / "closure.json"
    # A backend may fail before starting the Explorer or writing a prompt.
    if not succeeded and not closure.exists():
        if (directory / "route.json").exists() or explorer.exists():
            raise ValueError(f"Incomplete failed route trace: {directory}")
        return
    compare(
        {
            "outcome": result.status,
            "winning_attempt": winner,
            "attempts": [{"attempt": a.attempt, "status": a.status} for a in result.attempts],
        },
        read(closure),
        str(closure),
    )
    for attempt in result.attempts:
        folder = explorer / "attempts" / f"attempt-{attempt.attempt:02d}"
        verify_attempt(folder, task, result, attempt)
    if succeeded:
        verify_selection(directory / "route.json", result.graph_skill_ids)
        verify_selection(
            explorer / "attempts" / f"attempt-{winner:02d}" / "skill_package.json",
            result.graph_skill_ids,
        )
    elif (directory / "route.json").exists():
        raise ValueError(f"Failed task has a published route: {directory}")


def score(
    report: Report,
    root: Path,
    labels: dict,
    identities: IdentityMap,
    tasks: dict[str, BenchmarkTask],
    model: str,
    budget: int,
    repetition: int,
    condition: str,
    candidates: dict | None = None,
    store: LocalizationStoreManifest | None = None,
):
    manifest = read(root / "run_manifest.json")
    run_id = f"run-{repetition:02d}"
    method = manifest["run"]["method"]
    if method not in {"skillfabric", "skillnet-fabric"}:
        raise ValueError(f"Unexpected method: {method}")
    if (candidates is None) != (store is None):
        raise ValueError("Localization requires both candidate sets and the shared Wiki store")
    if candidates is None:
        profile = PROFILES.load("skillrouter/main")
        routing = profile["routing"]
        effort = profile["model"]["reasoning_effort"]
    else:
        limit = PROTOCOL.full_pool_size if condition == "FULL" else int(condition[1:])
        routing = {
            "expanded_limit": limit,
            "seed_limit": min(limit, PROTOCOL.retrieval_anchor_limit),
            "max_depth": PROTOCOL.max_depth,
        }
        effort = PROTOCOL.reasoning_effort
    compare(
        {
            "run": {"id": run_id, "method": method, "condition": condition},
            "config": {
                "budget": budget,
                "model": model,
                "repetition": repetition,
                "routing": routing,
                "reasoning_effort": effort,
            },
            "status": {"state": "complete", "completed_tasks": len(labels)},
            "dataset": {"task_ids": sorted(labels)},
        },
        manifest,
        str(root),
    )
    if sorted(p.name for p in (root / "tasks").iterdir() if p.is_dir()) != sorted(labels):
        raise ValueError(f"Unexpected task roster: {root}")
    results = []
    for task in sorted(labels):
        path = root / "tasks" / task / "result.json"
        result = load_terminal_result(
            path,
            expected_task_id=task,
            expected_method=method,
            expected_budget=budget,
            expected_run_id=run_id,
        )
        ids = tuple(identities.resolve_source(s) for s in result.graph_skill_ids)
        if ids != result.prediction_ids or len(set(ids)) != len(ids) or len(ids) > budget:
            raise ValueError(f"Inconsistent prediction: {path}")
        if result.status != "route_failed" and len(ids) != budget:
            raise ValueError(f"Successful route must select exactly {budget} skills: {path}")
        if report.verify:
            compare(
                {
                    "model": model,
                    "reasoning_effort": effort,
                    "details": {
                        **routing,
                        "explorer_model": model,
                        "max_selected_skills": budget,
                        "prompt_id": SKILLROUTER_PROMPT_ID,
                    },
                },
                result.method_metadata.to_dict(),
                str(path),
            )
            verify_route(path.parent, tasks[task], result, main=candidates is None)
        if candidates is not None and not set(ids) <= candidates[task]:
            raise ValueError(f"Selection outside the shared Wiki: {path}")
        if store is not None and candidates is not None:
            compare(
                {
                    "localization_store_sha256": store.store_sha256,
                    "localization_condition": condition,
                },
                dict(result.method_metadata.details),
                str(path),
            )
            if report.verify:
                verify_projection(
                    path.parent, store, condition, routing["expanded_limit"], len(candidates[task])
                )
        results.append(result)
    scores = score_terminals(tuple(results), labels, "skillfabric", budget, repetition)
    if report.verify:
        verify_scores(root, *scores, main=candidates is None)
        report.checked.append((root / "summary.json").relative_to(report.runs).as_posix())
    return scores


def skillrouter(
    report: Report,
    root: Path,
    labels: dict,
    identities: IdentityMap,
    tasks: dict[str, BenchmarkTask],
) -> dict:
    profile = PROFILES.load("skillrouter/main")
    model = profile["model"]["id"]
    rows = {}
    for k in profile["run"]["budgets"]:
        directory = root / "skillfabric" / model / f"K{k}"
        runs = [f"run-{i:02d}" for i in profile["run"]["repetitions"]]
        if sorted(p.name for p in directory.glob("run-*")) != runs:
            raise ValueError(f"Expected repetitions {runs} in {directory}")
        summaries = []
        for i, run in zip(profile["run"]["repetitions"], runs, strict=True):
            _, _, summary = score(
                report, directory / run, labels, identities, tasks, model, k, i, f"B{k}"
            )
            summaries.append(summary)
        aggregate = summarize_runs(summaries, runs)
        report.summary(directory / "aggregate.json", aggregate)
        rows[f"K{k}"] = {
            **aggregate["main_table"],
            "failures": sum(s["status_counts"]["route_failed"] for s in summaries),
        }
    return {"table_1": rows}


def verify_projection(
    directory: Path, store: LocalizationStoreManifest, condition: str, limit: int, count: int
):
    task_id = directory.name
    task = read(directory / "request.json")["task"]
    ranking = None
    if condition != "FULL":
        ranking = {
            "relative_path": f"../../../../../inputs/candidates/{task_id}.json",
            "ranking_sha256": store.rankings[task_id]["ranking_sha256"],
        }
    path = directory / "localization.json"
    compare(
        {
            "task_id": task_id,
            "condition": condition,
            "localization_budget": limit,
            "candidate_count": count,
            "query": sanitize_text(task["instruction_text"], roots=()),
            "ranking": ranking,
        },
        read(path),
        str(path),
    )


def rankings(inputs: Path, tasks: list, manifest: LocalizationStoreManifest):
    if manifest.task_set_sha256 != canonical_json_sha256([t.to_dict() for t in tasks]):
        raise ValueError(f"Unexpected localization task set: {inputs}")
    for task in tasks:
        entry = manifest.rankings[task.task_id]
        path = inputs / "candidates" / f"{task.task_id}.json"
        ranking = load_task_ranking(
            path,
            task=task,
            graph_build_id=manifest.graph_build_id,
            graph_fingerprint=manifest.graph_fingerprint,
        )
        if ranking.ranking_sha256 != entry["ranking_sha256"]:
            raise ValueError(f"Ranking digest mismatch: {path}")
        yield ranking


def localization(
    report: Report,
    root: Path,
    labels: dict,
    identities: IdentityMap,
    tasks: dict[str, BenchmarkTask],
) -> dict:
    inputs = root / "inputs"
    budgets = {PROTOCOL.condition_label(n): n for n in PROTOCOL.localization_budgets}
    candidates = {key: {} for key in budgets}
    full = frozenset(identities.source_to_graph)
    store = LocalizationStoreManifest.from_public(read(inputs / "manifest.json"))
    for ranking in rankings(inputs, list(tasks.values()), store):
        for condition, count in budgets.items():
            candidates[condition][ranking.task_id] = (
                full
                if condition == "FULL"
                else frozenset(identities.resolve_source(c.skill_id) for c in ranking.prefix(count))
            )
            if condition != "FULL":
                wiki = store.finite_wikis[condition][ranking.task_id]
                if wiki.candidate_count != len(candidates[condition][ranking.task_id]):
                    raise ValueError(f"Candidate count differs from ranking: {wiki.relative_path}")
    runs = []
    for model in PROTOCOL.routing_models:
        for condition in budgets:
            directory = scope_path(root, model, condition)
            metrics, diagnostics, _ = score(
                report,
                directory,
                labels,
                identities,
                tasks,
                model,
                PROTOCOL.selection_budget,
                1,
                condition,
                candidates[condition],
                store,
            )
            scores = tuple(
                AnalysisTaskScore(
                    m.task_id,
                    m.status,
                    m.recall,
                    m.full_coverage,
                    m.selected_count,
                    d.usage,
                    d.latency_seconds,
                )
                for m, d in zip(metrics, diagnostics, strict=True)
            )
            costs = [d.cost for d in diagnostics if d.cost is not None]
            runs.append(
                AnalysisRunScores(
                    model,
                    condition,
                    1,
                    scores,
                    len(costs),
                    sum(costs) if costs else None,
                    {"run_id": "run-01"},
                )
            )
    result = build_analysis_report(
        task_ids=sorted(labels),
        gold_by_task={k: frozenset(v.core_gt_ids) for k, v in labels.items()},
        candidate_sources_by_condition=candidates,
        runs=runs,
        models=PROTOCOL.routing_models,
        conditions=list(budgets),
        candidate_counts=budgets,
        repetitions=[1],
        protocol_id=PROTOCOL.protocol_id,
        selection_budget=PROTOCOL.selection_budget,
    )
    report.summary(root / "summary.json", result)
    return {"figure_4": result["panels"]}

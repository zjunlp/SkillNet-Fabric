"""Refit task-wise BT models from the two directions of each published comparison."""

from itertools import combinations
from pathlib import Path
from statistics import mean

from skillfabric_experiments.agentskillos.ablation.aggregate import (
    _summarize_variant,
    _variant_task_row,
)
from skillfabric_experiments.agentskillos.ablation.protocol import (
    ABLATION_PROTOCOL_VERSION,
    AblationVariant,
    candidate_ids,
    channel_policy,
    project_bundle,
)
from skillfabric_experiments.agentskillos.ablation.snapshots import published_bundles
from skillfabric_experiments.agentskillos.config import TIER_SKILL_DIRECTORIES
from skillfabric_experiments.agentskillos.evaluation.agentskillos_official.rank import (
    aggregate_per_task_scores,
    build_per_task_win_matrices,
    fit_per_task_bt,
)
from skillfabric_experiments.agentskillos.outcomes import inspect_run_outcomes
from skillfabric_experiments.agentskillos.ranking import (
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_BOOTSTRAP_SEED,
    DEFAULT_CONFIDENCE_LEVEL,
    _pool_uncertainty,
)
from skillfabric_experiments.agentskillos.tasks import load_tasks
from skillfabric_experiments.core.artifacts import canonical_json_sha256
from skillfabric_experiments.paper import POOLS, PROFILES, executors
from skillfabric_experiments.report import Report, compare, read, verify_selection

METHODS = PROFILES.load("agentskillos/ranking")["ranking"]["method_labels"]


BASELINES = ("without_skills", "full_pool", "agentskillos")


def baseline(base: Path, method: str, model: str, tier: str) -> Path:
    path = base / method / model
    return path if method == "without_skills" else path / tier


def validate_pairs(details: list, tasks: list[str], n: int) -> None:
    expected = {
        (task, i, j, d)
        for task in tasks
        for i, j in combinations(range(n), 2)
        for d in ("fwd", "rev")
    }
    for row in details:
        key = row["task_id"], row["i"], row["j"], row["direction"]
        if key not in expected:
            raise ValueError(f"Duplicate or unexpected comparison: {key}")
        expected.remove(key)
        pref = row["raw_preference"]
        if pref not in {"A", "B", "tie", "error"}:
            raise ValueError(f"Invalid preference for {key}")
        a, b = (row["i"], row["j"]) if row["direction"] == "fwd" else (row["j"], row["i"])
        if row["winner_idx"] != {"A": a, "B": b}.get(pref):
            raise ValueError(f"Inconsistent winner: {key}")
    if expected:
        raise ValueError(f"Missing comparisons: {sorted(expected)[:3]}")


def verify_baseline(
    path: Path, label: str, executor: dict, pools: list[str], roster: list[str], tasks_dir: Path
) -> dict:
    manifest = read(path / "run_manifest.json")
    compare(
        {
            "method": label,
            "executor": executor,
            "pools": pools,
        },
        manifest,
        str(path),
    )
    if sorted(manifest["task_outcomes"]) != roster:
        raise ValueError(f"Unexpected baseline task IDs: {path}")
    records = inspect_run_outcomes(path / "tasks", roster, tasks_dir, label=label)
    for task, (_, outcome) in records.items():
        compare(
            {
                "native_execution_status": outcome.native_execution_status,
                "artifact_status": "available"
                if outcome.ranking_status == "evaluable"
                else "missing",
            },
            manifest["task_outcomes"][task],
            str(path / task),
        )
    return manifest["task_outcomes"]


def verify_route(path: Path, record: dict, candidates: set[str], budget: int) -> None:
    selected = record["selected_skills"]
    if (
        not isinstance(selected, list)
        or len(selected) > budget
        or len(set(selected)) != len(selected)
        or not candidates.issuperset(selected)
    ):
        raise ValueError(f"Invalid selection: {path}")
    route = path / "route.json"
    if record["status"] == "failed" and not selected and not route.exists():
        return
    verify_selection(route, selected)
    verify_selection(path / "route_artifacts/skill_package.json", selected)
    validation = path / "route_artifacts/validation.json"
    compare({"valid": True, "errors": []}, read(validation), str(validation))


def verify_failures(root: Path, experiment: dict, tasks: list[str], raw: dict, data: Path):
    model = experiment["executor"]["model"]
    tier = experiment["tier"]
    failed = []
    for method, label in zip((*BASELINES, "skillfabric"), METHODS, strict=True):
        base = root if method == "skillfabric" else root / "baselines"
        path = baseline(base, method, model, tier)
        if method == "skillfabric":
            manifest = read(path / "run_manifest.json")
            profile = PROFILES.load("agentskillos/base")
            compare(
                {
                    "run": {"benchmark": "AgentSkillOS", "condition": tier},
                    "config": {
                        "execution": experiment["executor"],
                        "routing": profile["routing"],
                        "planning": profile["planning"],
                    },
                    "dataset": {"task_ids": tasks},
                    "status": {"expected_tasks": len(tasks), "completed_tasks": len(tasks)},
                },
                manifest,
                str(path),
            )
            if sorted(p.name for p in (path / "tasks").iterdir() if p.is_dir()) != tasks:
                raise ValueError(f"Unexpected task roster: {path}")
            index = data / TIER_SKILL_DIRECTORIES[tier] / "skills.json"
            skills = read(index)["skills"]
            pool = {f"skill:{skill['id']}" for skill in skills}
            if len(pool) != len(skills) or len(pool) != manifest["graph"]["skill_count"]:
                raise ValueError(f"Pool differs from graph size: {index}")
            outcomes = {task: read(path / "tasks" / task / "result.json") for task in tasks}
            for task, record in outcomes.items():
                verify_route(
                    path / "tasks" / task, record, pool, profile["routing"]["max_selected_skills"]
                )
                if record["task_id"] != task or record["status"] not in ("completed", "failed"):
                    raise ValueError(f"Invalid task outcome: {path}/{task}")
            losses = sorted(
                task for task, record in outcomes.items() if record["status"] == "failed"
            )
        else:
            pools = list(POOLS) if method == "without_skills" else [tier]
            outcomes = verify_baseline(
                path, label, experiment["executor"], pools, tasks, data / "bench/tasks"
            )
            losses = sorted(
                task
                for task, record in outcomes.items()
                if record["native_execution_status"] == "failed"
            )
        compare(
            {"failed_tasks": losses, "failed": len(losses), "completed": len(tasks) - len(losses)},
            raw["task_coverage"]["methods"][label],
            str(path),
        )
        failed.append(set(losses))
    for row in raw["pairwise_details"]:
        task = row["task_id"]
        i, j = row["i"], row["j"]
        if task in failed[i] or task in failed[j]:
            winner = (
                None if task in failed[i] and task in failed[j] else (j if task in failed[i] else i)
            )
            if row["winner_idx"] != winner:
                raise ValueError(f"Automatic loss mismatch: {task}")


def refit(report: Report, path: Path, labels: list[str], experiment: dict | None = None) -> dict:
    tasks_dir = report.artifacts / "data/agentskillos/bench/tasks"
    tasks = sorted(p.stem for p in tasks_dir.glob("*.json"))
    raw = read(path)
    judge = PROFILES.load("agentskillos/ranking" if experiment else "agentskillos/ablation")[
        "judge"
    ]
    compare(
        {
            "judge": {key: judge[key] for key in ("model", "reasoning_effort")},
            "bt_params": {"alpha": 0.1},
            "methods": [{"label": m} for m in labels],
            "task_coverage": {"task_ids": tasks, "expected_task_count": 30},
        },
        raw,
        str(path),
    )
    if experiment:
        compare(experiment, raw["experiment"], str(path))
    details = raw["pairwise_details"]
    validate_pairs(details, tasks, len(labels))
    if experiment:
        verify_failures(
            path.parents[3], experiment, tasks, raw, report.artifacts / "data/agentskillos"
        )
    matrices = build_per_task_win_matrices(details, len(labels))
    scores = fit_per_task_bt(matrices, alpha=raw["bt_params"]["alpha"])
    overall, categories = aggregate_per_task_scores(scores, labels, tasks_dir)
    bt = {
        "overall_scores": overall,
        "by_category": categories,
        "per_task_scores": {
            task: {label: round(float(row[i]), 2) for i, label in enumerate(labels)}
            for task, row in scores.items()
        },
        "per_task_win_matrices": {key: matrix.tolist() for key, matrix in matrices.items()},
    }
    if report.verify:
        compare(bt, raw["per_task_bt"], str(path))
        report.checked.append(path.relative_to(report.runs).as_posix())
    return bt


def agentskillos(report: Report, root: Path) -> dict:
    results = {}
    for executor in executors("agentskillos"):
        model = executor["model"]
        base = root / "scores" / model
        fits = {
            tier: refit(
                report, base / tier / "results.json", METHODS, {"executor": executor, "tier": tier}
            )
            for tier in POOLS
        }
        pools = {tier: bt["overall_scores"] for tier, bt in fits.items()}
        task_scores = {tier: bt["per_task_scores"] for tier, bt in fits.items()}
        uncertainty = _pool_uncertainty(
            POOLS,
            pools,
            task_scores,
            sorted(task_scores["seeds"]),
            METHODS,
            bootstrap_resamples=DEFAULT_BOOTSTRAP_RESAMPLES,
            bootstrap_seed=DEFAULT_BOOTSTRAP_SEED,
            confidence_level=DEFAULT_CONFIDENCE_LEVEL,
        )
        rows = []
        for method in METHODS:
            values = {tier: scores[method] for tier, scores in pools.items()}
            rows.append({"method": method, **values, "overall": round(mean(values.values()), 2)})
        report.summary(
            base / "summary.json",
            {
                "benchmark": "AgentSkillOS",
                "methods": rows,
                "metric": "mean of per-task Bradley-Terry scores",
                "uncertainty": uncertainty,
                "protocol": {
                    "bt_alpha": 0.1,
                    "executor": executor,
                    "pool_weighting": "equal",
                    "expected_task_count_per_pool": 30,
                    "judge": {
                        k: PROFILES.load("agentskillos/ranking")["judge"][k]
                        for k in ("model", "reasoning_effort")
                    },
                },
            },
        )
        results[model] = rows
    return {"table_3": results}


def ablation(report: Report, root: Path) -> dict:
    labels = [v.value for v in AblationVariant]
    scores = refit(report, root / "scores/results.json", labels)
    tasks = load_tasks(report.artifacts / "data/agentskillos/bench/tasks")
    snapshots = published_bundles(root / "inputs", tasks)
    judging = read(root / "scores/results.json")
    executor = executors("agentskillos")[0]
    variants = {}
    count = len(tasks)
    for variant in AblationVariant:
        label = variant.value
        folder = root / "variants" / label
        manifest = read(folder / "run_manifest.json")
        compare(
            {
                "tier": "500",
                "executor": executor,
                "task_ids": sorted(snapshots),
                "analysis": {
                    "variant": label,
                    "run_id": judging["run_id"],
                    "protocol_version": ABLATION_PROTOCOL_VERSION,
                    "channels": channel_policy(variant).to_dict(),
                    "selection_budget": 8,
                },
            },
            manifest,
            str(folder),
        )
        records = folder / "tasks"
        if sorted(p.name for p in records.iterdir() if p.is_dir()) != sorted(snapshots):
            raise ValueError(f"Unexpected task roster: {records}")
        rows = []
        for task, snapshot in snapshots.items():
            path = records / task
            record = read(path / "result.json")
            compare({"task_id": task, "status": "completed"}, record, str(path))
            candidates = candidate_ids(project_bundle(snapshot.bundle, variant))
            selected = record["selected_skills"]
            verify_route(path, record, set(candidates), manifest["analysis"]["selection_budget"])
            row = _variant_task_row(
                records,
                task_id=task,
                category=task.rsplit("_task", 1)[0],
                variant=variant,
                bt_score=scores["per_task_scores"][task][label],
                expected_bundle_sha256=snapshot.bundle_sha256,
                expected_candidate_sha256=canonical_json_sha256(list(candidates)),
            )
            usage = record["usage"]["route"]
            compare(
                {
                    "wiki_skill_count": len(candidates),
                    "selected_skill_count": len(selected),
                    "explorer_input_tokens": usage["input_tokens"],
                    "explorer_output_tokens": usage["output_tokens"],
                },
                row,
                str(path),
            )
            rows.append(row)
        variants[label] = {
            **_summarize_variant(rows),
            "bt_score": scores["overall_scores"][label],
            "bt_by_category": {k: v[label] for k, v in scores["by_category"].items()},
        }
    primary = {
        "metric": "official_per_task_bradley_terry",
        "alpha": judging["bt_params"]["alpha"],
        "pair_count": len(labels) * (len(labels) - 1) // 2,
        "judge_call_count": len(judging["pairwise_details"]),
        "overall_scores": scores["overall_scores"],
        "by_category": scores["by_category"],
        "ranking": [
            {"rank": rank, "method": name, "score": score}
            for rank, (name, score) in enumerate(
                sorted(scores["overall_scores"].items(), key=lambda x: -x[1]), 1
            )
        ],
    }
    report.summary(
        root / "scores/summary.json",
        {
            "schema_version": 1,
            "protocol_version": ABLATION_PROTOCOL_VERSION,
            "run_id": judging["run_id"],
            "primary": primary,
            "task_count": count,
            "variants": variants,
        },
    )
    return {
        "table_4": variants,
        "figure_3_tokens_per_task": {
            k: v["total_explorer_tokens"] / count for k, v in variants.items()
        },
    }

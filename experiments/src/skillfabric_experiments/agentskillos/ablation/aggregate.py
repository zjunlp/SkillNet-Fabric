"""Artifact aggregation for the AgentSkillOS Core Wiki ablation."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

from skillfabric.storage import atomic_write_text

from skillfabric_experiments.agentskillos.ablation.judging import (
    ABLATION_BT_ALPHA,
    ABLATION_BT_PAIR_COUNT,
    ABLATION_BT_VARIANTS,
    validate_ranking_manifests,
)
from skillfabric_experiments.agentskillos.ablation.protocol import (
    ABLATION_PROTOCOL_VERSION,
    AblationVariant,
    require_analysis_run_id,
)
from skillfabric_experiments.agentskillos.ablation.runner import read_analysis_manifest
from skillfabric_experiments.agentskillos.config import (
    DEFAULT_JUDGE_MODEL,
    DEFAULT_JUDGE_REASONING_EFFORT,
)


def aggregate_ablation(
    analysis_root: str | Path,
    *,
    run_id: str,
    tasks_dir: str | Path,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    reasoning_effort: str = DEFAULT_JUDGE_REASONING_EFFORT,
    alpha: float = ABLATION_BT_ALPHA,
) -> dict[str, Any]:
    """Summarize Bradley-Terry scores, token usage, and costs by Wiki variant."""

    run_id = require_analysis_run_id(run_id)
    root = Path(analysis_root).expanduser().resolve()
    definitions = Path(tasks_dir).expanduser().resolve()
    task_categories = {
        path.stem: _task_category(path) for path in sorted(definitions.glob("*.json"))
    }
    if len(task_categories) != 30:
        raise ValueError(
            "formal AgentSkillOS aggregation requires 30 task definitions; "
            f"found {len(task_categories)}"
        )
    task_ids = sorted(task_categories)
    manifests = {
        variant: read_analysis_manifest(root / "runs" / run_id / variant.value)
        for variant in ABLATION_BT_VARIANTS
    }
    validate_ranking_manifests(
        manifests,
        task_ids=task_ids,
    )

    ranking = _read_object(
        root / "rankings" / run_id / "ranking.json",
        "Bradley-Terry ranking",
    )
    validate_ranking_output(
        ranking,
        run_id=run_id,
        task_ids=task_ids,
        judge_model=judge_model,
        reasoning_effort=reasoning_effort,
        alpha=alpha,
    )
    per_task_bt = ranking["per_task_bt"]
    per_task_scores = per_task_bt["per_task_scores"]
    overall_scores = per_task_bt["overall_scores"]
    category_scores = per_task_bt["by_category"]
    expected_categories = set(task_categories.values())
    if set(category_scores) != expected_categories:
        raise ValueError("Bradley-Terry category coverage does not match the task definitions")

    task_rows: list[dict[str, Any]] = []
    variants: dict[str, dict[str, Any]] = {}
    for variant in ABLATION_BT_VARIANTS:
        run_root = root / "runs" / run_id / variant.value
        manifest = manifests[variant]
        variant_rows: list[dict[str, Any]] = []
        for task_id, category in task_categories.items():
            row = _variant_task_row(
                run_root,
                task_id=task_id,
                category=category,
                variant=variant,
                bt_score=per_task_scores[task_id][variant.value],
                expected_bundle_sha256=manifest["analysis"]["bundle_digests"][task_id],
                expected_candidate_sha256=manifest["analysis"]["candidate_digests"][task_id],
            )
            task_rows.append(row)
            variant_rows.append(row)
        summary = _summarize_variant(variant_rows)
        summary["bt_score"] = float(overall_scores[variant.value])
        summary["bt_by_category"] = {
            category: float(scores[variant.value]) for category, scores in category_scores.items()
        }
        variants[variant.value] = summary

    primary = {
        "metric": "official_per_task_bradley_terry",
        "alpha": alpha,
        "pair_count": ABLATION_BT_PAIR_COUNT,
        "judge_call_count": len(ranking["pairwise_details"]),
        "ranking": per_task_bt["ranking"],
        "overall_scores": overall_scores,
        "by_category": category_scores,
    }
    summary = {
        "schema_version": 1,
        "protocol_version": ABLATION_PROTOCOL_VERSION,
        "run_id": run_id,
        "task_count": len(task_categories),
        "primary": primary,
        "variants": variants,
    }
    report_root = root / "reports" / run_id
    atomic_write_text(
        report_root / "ablation_summary.json",
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
    )
    _write_task_csv(report_root / "ablation_task_results.csv", task_rows)
    usage_report = {
        "schema_version": 1,
        "run_id": run_id,
        "variants": {
            variant: {
                key: value for key, value in row.items() if key.startswith(("total_", "mean_"))
            }
            for variant, row in variants.items()
        },
    }
    atomic_write_text(
        report_root / "usage_cost_report.json",
        json.dumps(usage_report, ensure_ascii=False, indent=2) + "\n",
    )
    atomic_write_text(report_root / "ablation_audit.md", _audit_markdown(summary))
    return summary


def validate_ranking_output(
    payload: dict[str, Any],
    *,
    run_id: str,
    task_ids: list[str],
    judge_model: str = DEFAULT_JUDGE_MODEL,
    reasoning_effort: str = DEFAULT_JUDGE_REASONING_EFFORT,
    alpha: float = ABLATION_BT_ALPHA,
) -> None:
    """Check judge settings, pairwise verdicts, and scores for every task and variant."""

    labels = [variant.value for variant in ABLATION_BT_VARIANTS]
    methods = payload.get("methods")
    method_labels = (
        [method.get("label") for method in methods if isinstance(method, dict)]
        if isinstance(methods, list)
        else []
    )
    coverage = payload.get("task_coverage")
    details = payload.get("pairwise_details")
    per_task_bt = payload.get("per_task_bt")
    if (
        payload.get("protocol_version") != ABLATION_PROTOCOL_VERSION
        or payload.get("run_id") != run_id
        or payload.get("judge")
        != {
            "model": judge_model,
            "reasoning_effort": reasoning_effort,
        }
        or payload.get("bt_params") != {"alpha": alpha}
        or payload.get("filters") != {"task_id": None, "category": None}
        or method_labels != labels
        or not isinstance(coverage, dict)
        or coverage.get("expected_task_count") != len(task_ids)
        or coverage.get("task_ids") != task_ids
        or not isinstance(details, list)
        or len(details) != ABLATION_BT_PAIR_COUNT * len(task_ids) * 2
        or not isinstance(per_task_bt, dict)
    ):
        raise ValueError("Bradley-Terry ranking identity or coverage does not match")
    expected_units = {
        (i, j, task_id, direction)
        for i in range(len(labels))
        for j in range(i + 1, len(labels))
        for task_id in task_ids
        for direction in ("fwd", "rev")
    }
    observed_units = {
        (
            detail.get("i"),
            detail.get("j"),
            detail.get("task_id"),
            detail.get("direction"),
        )
        for detail in details
        if isinstance(detail, dict) and detail.get("raw_preference") in {"A", "B", "tie"}
    }
    if observed_units != expected_units:
        raise ValueError("Bradley-Terry pairwise verdicts are incomplete or unresolved")

    ranking = per_task_bt.get("ranking")
    overall = per_task_bt.get("overall_scores")
    by_category = per_task_bt.get("by_category")
    per_task = per_task_bt.get("per_task_scores")
    ranking_labels = (
        [row.get("method") for row in ranking if isinstance(row, dict)]
        if isinstance(ranking, list)
        else []
    )
    if (
        set(ranking_labels) != set(labels)
        or len(ranking_labels) != len(labels)
        or not _score_map(overall, labels)
        or not isinstance(by_category, dict)
        or not by_category
        or any(not _score_map(scores, labels) for scores in by_category.values())
        or not isinstance(per_task, dict)
        or set(per_task) != set(task_ids)
        or any(not _score_map(scores, labels) for scores in per_task.values())
    ):
        raise ValueError("Bradley-Terry scores do not cover all five variants and tasks")


def _score_map(value: Any, labels: list[str]) -> bool:
    return (
        isinstance(value, dict)
        and set(value) == set(labels)
        and all(_is_number(value[label]) for label in labels)
    )


def _variant_task_row(
    run_root: Path,
    *,
    task_id: str,
    category: str,
    variant: AblationVariant,
    bt_score: Any,
    expected_bundle_sha256: str,
    expected_candidate_sha256: str,
) -> dict[str, Any]:
    task_root = run_root / task_id
    result = _read_object(task_root / "result.json", f"task result {variant.value}/{task_id}")
    route_path = task_root / "route.json"
    route = (
        _read_object(route_path, f"route {variant.value}/{task_id}") if route_path.is_file() else {}
    )
    audit_path = task_root / "route_artifacts" / "analysis.json"
    audit = (
        _read_object(audit_path, f"route audit {variant.value}/{task_id}")
        if audit_path.is_file()
        else {}
    )
    explorer_path = task_root / "route_artifacts" / "usage.json"
    explorer = (
        _read_object(explorer_path, f"Explorer usage {variant.value}/{task_id}")
        if explorer_path.is_file()
        else {}
    )
    selected = [
        str(row.get("skill_id"))
        for row in route.get("selected_skills", [])
        if isinstance(row, dict) and row.get("skill_id")
    ]
    pages = [str(path) for path in route.get("wiki_pages_read", []) if isinstance(path, str)]
    page_counts = {"cards": 0, "sources": 0, "relations": 0}
    for page in pages:
        if page.startswith("skills/cards/"):
            page_counts["cards"] += 1
        elif page.startswith("skills/sources/"):
            page_counts["sources"] += 1
        elif page.startswith("relations/"):
            page_counts["relations"] += 1
    usage = result.get("usage") if isinstance(result.get("usage"), dict) else {}
    route_usage = usage.get("route") if isinstance(usage.get("route"), dict) else {}
    planner_usage = usage.get("planner") if isinstance(usage.get("planner"), dict) else {}
    executor_usage = usage.get("executor") if isinstance(usage.get("executor"), dict) else {}
    if not _is_number(bt_score):
        raise ValueError(f"Bradley-Terry task score is not numeric: {variant.value}/{task_id}")
    if result.get("status") == "completed" and not audit:
        raise ValueError(f"completed analysis task has no route audit: {variant.value}/{task_id}")
    if audit and (
        audit.get("protocol_version") != ABLATION_PROTOCOL_VERSION
        or audit.get("variant") != variant.value
        or str(audit.get("bundle_sha256")).removeprefix("sha256:")
        != expected_bundle_sha256.removeprefix("sha256:")
        or str(audit.get("candidate_ids_sha256")).removeprefix("sha256:")
        != expected_candidate_sha256.removeprefix("sha256:")
    ):
        raise ValueError(f"route audit differs from the run: {variant.value}/{task_id}")
    return {
        "variant": variant.value,
        "task_id": task_id,
        "category": category,
        "status": result.get("status"),
        "bt_score": float(bt_score),
        "selected_skill_count": len(selected),
        "primary_count": audit.get("primary_count"),
        "alternative_count": audit.get("alternative_count"),
        "wiki_skill_count": audit.get("wiki_skill_count"),
        "wiki_pages_read": len(pages),
        "card_reads": page_counts["cards"],
        "source_reads": page_counts["sources"],
        "relation_reads": page_counts["relations"],
        "explorer_input_tokens": _numeric(
            explorer.get("input_tokens", route_usage.get("input_tokens"))
        ),
        "explorer_output_tokens": _numeric(
            explorer.get("output_tokens", route_usage.get("output_tokens"))
        ),
        "explorer_turns": _numeric(explorer.get("num_turns", route_usage.get("num_turns"))),
        "explorer_tool_calls": _numeric(explorer.get("tool_calls", audit.get("tool_calls"))),
        "planner_input_tokens": _numeric(planner_usage.get("input_tokens")),
        "planner_output_tokens": _numeric(planner_usage.get("output_tokens")),
        "executor_input_tokens": _numeric(executor_usage.get("input_tokens")),
        "executor_output_tokens": _numeric(executor_usage.get("output_tokens")),
        "route_cost_usd": _numeric(route_usage.get("total_cost_usd")),
        "planner_cost_usd": _numeric(planner_usage.get("total_cost_usd")),
        "executor_cost_usd": _numeric(executor_usage.get("total_cost_usd")),
        "duration_seconds": _numeric(result.get("duration_seconds")),
    }


def _summarize_variant(rows: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(rows)
    total_cost = sum(
        row[field]
        for row in rows
        for field in ("route_cost_usd", "planner_cost_usd", "executor_cost_usd")
    )
    return {
        "completed": sum(row["status"] == "completed" for row in rows),
        "failed": sum(row["status"] == "failed" for row in rows),
        "mean_selected_skill_count": round(
            sum(row["selected_skill_count"] for row in rows) / count, 6
        ),
        "mean_wiki_skill_count": round(
            sum(_numeric(row["wiki_skill_count"]) for row in rows) / count, 6
        ),
        "mean_wiki_pages_read": round(sum(row["wiki_pages_read"] for row in rows) / count, 6),
        "total_explorer_tokens": sum(
            row["explorer_input_tokens"] + row["explorer_output_tokens"] for row in rows
        ),
        "total_planner_tokens": sum(
            row["planner_input_tokens"] + row["planner_output_tokens"] for row in rows
        ),
        "total_executor_tokens": sum(
            row["executor_input_tokens"] + row["executor_output_tokens"] for row in rows
        ),
        "total_cost_usd": round(total_cost, 6),
        "total_duration_seconds": round(sum(row["duration_seconds"] for row in rows), 6),
        "mean_duration_seconds": round(sum(row["duration_seconds"] for row in rows) / count, 6),
    }


def _write_task_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic_write_text(path, buffer.getvalue())


def _audit_markdown(summary: dict[str, Any]) -> str:
    primary = summary["primary"]
    lines = [
        "# AgentSkillOS Core Wiki Ablation Audit",
        "",
        f"- Protocol: `{summary['protocol_version']}`",
        f"- Run: `{summary['run_id']}`",
        f"- Tasks: {summary['task_count']}",
        f"- Judge calls: {primary['judge_call_count']}",
        f"- Bradley--Terry smoothing: {primary['alpha']}",
        "",
        "## Official Per-Task Bradley--Terry Scores",
        "",
        "| Rank | Variant | Overall |",
        "|---:|---|---:|",
    ]
    lines.extend(
        f"| {row['rank']} | {row['method']} | {row['score']:.2f} |" for row in primary["ranking"]
    )
    categories = sorted(primary["by_category"])
    lines.extend(
        [
            "",
            "## Scores by Category",
            "",
            "| Variant | " + " | ".join(categories) + " |",
            "|---|" + "|".join("---:" for _ in categories) + "|",
        ]
    )
    for variant in ABLATION_BT_VARIANTS:
        values = [
            f"{primary['by_category'][category][variant.value]:.2f}" for category in categories
        ]
        lines.append(f"| {variant.value} | " + " | ".join(values) + " |")
    lines.extend(["", "Scores use the vendored official per-task Bradley--Terry protocol.", ""])
    return "\n".join(lines)


def _task_category(path: Path) -> str:
    payload = _read_object(path, f"task definition {path.stem}")
    category = payload.get("category")
    if isinstance(category, str) and category:
        return category
    return path.stem.rsplit("_task", 1)[0]


def _read_object(path: Path, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read {label}: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must contain a JSON object")
    return payload


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _numeric(value: Any) -> float:
    return float(value) if _is_number(value) else 0.0


__all__ = ["aggregate_ablation", "validate_ranking_output"]

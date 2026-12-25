"""Command-line entry point for SkillFabric AgentSkillOS experiments."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from skillfabric_experiments.agentskillos.ablation.aggregate import aggregate_ablation
from skillfabric_experiments.agentskillos.ablation.bundles import build_bundles
from skillfabric_experiments.agentskillos.ablation.judging import run_ablation_bradley_terry
from skillfabric_experiments.agentskillos.ablation.protocol import (
    AblationVariant,
    require_analysis_run_id,
)
from skillfabric_experiments.agentskillos.ablation.runner import run_ablation_experiment
from skillfabric_experiments.agentskillos.config import (
    AGENTSKILLOS_ROOT,
    DATA_ROOT,
    DEFAULT_JUDGE_MODEL,
    DEFAULT_JUDGE_REASONING_EFFORT,
    RunConfig,
    validate_graph_workspace,
)
from skillfabric_experiments.agentskillos.graph_publication import (
    finalize_graph_build_layout,
    publish_graph_workspace,
)
from skillfabric_experiments.agentskillos.ranking import (
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_BOOTSTRAP_SEED,
    DEFAULT_CONFIDENCE_LEVEL,
    run_bradley_terry,
    summarize_pool_ranking_files,
)
from skillfabric_experiments.agentskillos.runner import run_experiment
from skillfabric_experiments.agentskillos.settings import (
    AblationJudgeSettings,
    AgentSkillOSSettings,
)
from skillfabric_experiments.agentskillos.tasks import load_tasks
from skillfabric_experiments.core.cli import add_profile_arguments, resolve_profile_arguments
from skillfabric_experiments.core.profiles import ProfileLoader
from skillfabric_experiments.paths import CONFIG_ROOT, EXPERIMENT_ROOT

DEFAULT_ABLATION_ROOT = AGENTSKILLOS_ROOT / "runs" / "ablation"
PROFILE_ROOT = CONFIG_ROOT


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S%z",
    )
    parser = argparse.ArgumentParser(prog="skillfabric-agentskillos")
    commands = parser.add_subparsers(dest="command", required=True)

    validate_parser = commands.add_parser("validate", help="Validate a tier and prebuilt graph")
    _add_workspace_arguments(validate_parser)
    validate_parser.set_defaults(handler=_validate)

    validate_graph_parser = commands.add_parser(
        "validate-graph",
        help="Validate one immutable formal AgentSkillOS graph",
    )
    validate_graph_parser.add_argument("--tier", choices=["seeds", "500", "1k"], required=True)
    validate_graph_parser.add_argument("--workspace", type=Path, required=True)
    validate_graph_parser.set_defaults(handler=_validate_graph)

    publish_graph_parser = commands.add_parser(
        "publish-graph",
        help="Publish a validated optimized graph to its formal AgentSkillOS tier",
    )
    publish_graph_parser.add_argument(
        "--tier",
        choices=["seeds", "500", "1k"],
        required=True,
    )
    publish_graph_parser.add_argument("--source", type=Path, required=True)
    publish_graph_parser.add_argument("--destination", type=Path)
    publish_graph_parser.set_defaults(handler=_publish_graph)

    finalize_graph_parser = commands.add_parser(
        "finalize-graph-build",
        help="Persist the build log and clean successful graph-build staging",
    )
    finalize_graph_parser.add_argument(
        "--tier",
        choices=["seeds", "500", "1k"],
        required=True,
    )
    finalize_graph_parser.add_argument("--workspace", type=Path, required=True)
    finalize_graph_parser.set_defaults(handler=_finalize_graph_build)

    run_parser = commands.add_parser("run", help="Run SkillFabric on AgentSkillOS tasks")
    add_profile_arguments(run_parser, defaults=("agentskillos/base",))
    run_parser.add_argument("--workspace", type=Path, required=True)
    run_parser.add_argument("--run-id", required=True)
    run_parser.add_argument("--executor-index", type=int, default=0)
    run_parser.add_argument(
        "--runtime-env",
        type=Path,
        help="Python environment directory used by executor shell commands",
    )
    run_parser.add_argument("--task", action="append", default=[])
    run_parser.add_argument("--max-tasks", type=int)
    run_parser.add_argument(
        "--resume",
        action="store_true",
        help="resume only tasks without a terminal result under this run ID",
    )
    run_parser.add_argument(
        "--seal-terminal-failures",
        action="store_true",
        help="return success after sealing a complete roster that contains failed tasks",
    )
    run_parser.set_defaults(handler=_run)

    ranking_parser = commands.add_parser("bt-rank", help="Run official AgentSkillOS BT ranking")
    ranking_parser.add_argument("--runs", nargs="+", required=True, metavar="PATH:LABEL")
    ranking_parser.add_argument("--env-file", type=Path, required=True)
    ranking_parser.add_argument("--tier", choices=["seeds", "500", "1k"], required=True)
    ranking_parser.add_argument("--executor-model", required=True)
    ranking_parser.add_argument("--executor-reasoning-effort", required=True)
    ranking_parser.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    ranking_parser.add_argument(
        "--judge-reasoning-effort",
        default=DEFAULT_JUDGE_REASONING_EFFORT,
    )
    ranking_parser.add_argument("--concurrency", type=int, default=3)
    ranking_parser.add_argument("--alpha", type=float, default=0.1)
    ranking_parser.add_argument("--task")
    ranking_parser.add_argument("--category")
    ranking_parser.add_argument("--output", type=Path)
    ranking_parser.add_argument("--checkpoint-dir", type=Path)
    ranking_parser.add_argument("--no-cache", action="store_true")
    ranking_parser.set_defaults(handler=_rank)

    summary_parser = commands.add_parser(
        "bt-summary",
        help="Build the equal-weight AgentSkillOS summary from three pool rankings",
    )
    summary_parser.add_argument(
        "--ranking",
        action="append",
        required=True,
        metavar="TIER=PATH",
    )
    summary_parser.add_argument("--output", type=Path, required=True)
    summary_parser.add_argument(
        "--bootstrap-resamples",
        type=int,
        default=DEFAULT_BOOTSTRAP_RESAMPLES,
    )
    summary_parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=DEFAULT_BOOTSTRAP_SEED,
    )
    summary_parser.add_argument(
        "--confidence-level",
        type=float,
        default=DEFAULT_CONFIDENCE_LEVEL,
    )
    summary_parser.set_defaults(handler=_summary)

    bundle_parser = commands.add_parser(
        "build-bundles",
        help="Build one reusable RouterBundle snapshot per task",
    )
    _add_ablation_runtime_arguments(bundle_parser)
    bundle_parser.add_argument("--bundle-root", type=Path)
    bundle_parser.add_argument("--task", action="append", default=[])
    bundle_parser.add_argument("--max-tasks", type=int)
    bundle_parser.set_defaults(handler=_build_bundles)

    ablation_run_parser = commands.add_parser(
        "run-ablation",
        help="Run one Core Wiki ablation variant from prepared bundles",
    )
    _add_ablation_runtime_arguments(ablation_run_parser)
    ablation_run_parser.add_argument(
        "--variant",
        choices=[variant.value for variant in AblationVariant],
        required=True,
    )
    ablation_run_parser.add_argument("--run-id", required=True)
    ablation_run_parser.add_argument("--bundle-root", type=Path)
    ablation_run_parser.add_argument("--task", action="append", default=[])
    ablation_run_parser.add_argument("--max-tasks", type=int)
    ablation_run_parser.add_argument(
        "--rerun-failed",
        action="store_true",
        help="Rerun operator-confirmed transient/provider failures only",
    )
    ablation_run_parser.set_defaults(handler=_run_ablation)

    ablation_evaluate_parser = commands.add_parser(
        "evaluate-ablation",
        help="Run the official five-variant Bradley-Terry ranking",
    )
    add_profile_arguments(
        ablation_evaluate_parser,
        defaults=("agentskillos/base", "agentskillos/500", "agentskillos/ablation"),
    )
    ablation_evaluate_parser.add_argument(
        "--analysis-root", type=Path, default=DEFAULT_ABLATION_ROOT
    )
    ablation_evaluate_parser.add_argument("--run-id", required=True)
    ablation_evaluate_parser.add_argument("--env-file", type=Path, required=True)
    ablation_evaluate_parser.add_argument("--concurrency", type=int)
    ablation_evaluate_parser.set_defaults(handler=_evaluate_ablation)

    ablation_aggregate_parser = commands.add_parser(
        "aggregate-ablation",
        help="Aggregate official Bradley-Terry scores and audit metrics",
    )
    add_profile_arguments(
        ablation_aggregate_parser,
        defaults=("agentskillos/base", "agentskillos/500", "agentskillos/ablation"),
    )
    ablation_aggregate_parser.add_argument(
        "--analysis-root", type=Path, default=DEFAULT_ABLATION_ROOT
    )
    ablation_aggregate_parser.add_argument("--run-id", required=True)
    ablation_aggregate_parser.set_defaults(handler=_aggregate_ablation)

    args = parser.parse_args(argv)
    args.handler(args)


def _add_workspace_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--tier", choices=["seeds", "500", "1k"], required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("--runtime-env", type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--reasoning-effort", default="medium")


def _add_ablation_runtime_arguments(parser: argparse.ArgumentParser) -> None:
    add_profile_arguments(
        parser,
        defaults=("agentskillos/base", "agentskillos/500", "agentskillos/ablation"),
    )
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--executor-index", type=int, default=0)
    parser.add_argument("--runtime-env", type=Path)
    parser.add_argument("--analysis-root", type=Path)


def _config(args: argparse.Namespace, **overrides: Any) -> RunConfig:
    values = {
        "tier": args.tier,
        "graph_workspace": args.workspace,
        "env_file": args.env_file,
        "runtime_env": args.runtime_env,
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        **overrides,
    }
    return RunConfig(**values)


def _validate(args: argparse.Namespace) -> None:
    print(json.dumps(_config(args).validate(), ensure_ascii=False, indent=2))


def _validate_graph(args: argparse.Namespace) -> None:
    print(
        json.dumps(
            validate_graph_workspace(args.tier, args.workspace),
            ensure_ascii=False,
            indent=2,
        )
    )


def _publish_graph(args: argparse.Namespace) -> None:
    print(
        json.dumps(
            publish_graph_workspace(args.tier, args.source, destination=args.destination),
            ensure_ascii=False,
            indent=2,
        )
    )


def _finalize_graph_build(args: argparse.Namespace) -> None:
    print(
        json.dumps(
            finalize_graph_build_layout(args.tier, args.workspace),
            ensure_ascii=False,
            indent=2,
        )
    )


def _run(args: argparse.Namespace) -> None:
    profile = resolve_profile_arguments(args, ProfileLoader(PROFILE_ROOT))
    settings = AgentSkillOSSettings.from_profile(
        profile,
        experiment_root=EXPERIMENT_ROOT,
        graph_workspace=args.workspace,
        executor_index=args.executor_index,
        run_id=args.run_id,
    )
    config = settings.to_run_config(runtime_env=args.runtime_env)
    if config.run_root.exists() and not args.resume:
        raise ValueError(
            f"run already exists; pass --resume to reuse terminal results: {config.run_root}"
        )
    selectors = [item for value in args.task for item in value.split(",") if item]
    tasks = load_tasks(config.tasks_dir, selectors, max_tasks=args.max_tasks)
    results = run_experiment(config, tasks)
    print(
        json.dumps(
            {
                "run_id": config.run_id,
                "completed": sum(result.status == "completed" for result in results),
                "failed": sum(result.status == "failed" for result in results),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if any(result.status == "failed" for result in results) and not args.seal_terminal_failures:
        raise SystemExit(1)


def _rank(args: argparse.Namespace) -> None:
    result = run_bradley_terry(
        args.runs,
        env_file=args.env_file,
        tier=args.tier,
        executor_model=args.executor_model,
        executor_reasoning_effort=args.executor_reasoning_effort,
        judge_model=args.judge_model,
        reasoning_effort=args.judge_reasoning_effort,
        concurrency=args.concurrency,
        alpha=args.alpha,
        task_id=args.task,
        category=args.category,
        output_path=args.output,
        checkpoint_dir=args.checkpoint_dir,
        use_cache=not args.no_cache,
    )
    print(
        json.dumps(
            {
                "judge": result["judge"],
                "ranking_completed": True,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def _summary(args: argparse.Namespace) -> None:
    ranking_paths: dict[str, Path] = {}
    for specification in args.ranking:
        tier, separator, path = specification.partition("=")
        if not separator or not tier or not path:
            raise ValueError(f"invalid ranking specification: {specification!r}")
        if tier in ranking_paths:
            raise ValueError(f"duplicate ranking tier: {tier}")
        ranking_paths[tier] = Path(path)
    result = summarize_pool_ranking_files(
        ranking_paths,
        args.output,
        bootstrap_resamples=args.bootstrap_resamples,
        bootstrap_seed=args.bootstrap_seed,
        confidence_level=args.confidence_level,
    )
    print(
        json.dumps(
            {
                "summary_completed": True,
                "methods": len(result["methods"]),
                "output": result["output_path"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def _ablation_config(
    args: argparse.Namespace,
    *,
    run_id: str,
) -> tuple[RunConfig, Path]:
    profile = resolve_profile_arguments(args, ProfileLoader(PROFILE_ROOT))
    settings = AgentSkillOSSettings.from_profile(
        profile,
        experiment_root=EXPERIMENT_ROOT,
        graph_workspace=args.workspace,
        executor_index=args.executor_index,
        run_id=run_id,
    )
    analysis_root = (
        settings.runs_root
        if args.analysis_root is None
        else args.analysis_root.expanduser().resolve()
    )
    return settings.to_run_config(runtime_env=args.runtime_env), analysis_root


def _task_selectors(values: list[str]) -> list[str]:
    return [item for value in values for item in value.split(",") if item]


def _build_bundles(args: argparse.Namespace) -> None:
    config, analysis_root = _ablation_config(args, run_id="bundle-build")
    tasks = load_tasks(
        config.tasks_dir,
        _task_selectors(args.task),
        max_tasks=args.max_tasks,
    )
    bundle_root = args.bundle_root or analysis_root / "bundles"
    snapshots = build_bundles(config, tasks, root=bundle_root)
    print(
        json.dumps(
            {"bundle_root": str(bundle_root), "tasks": len(snapshots)},
            ensure_ascii=False,
            indent=2,
        )
    )


def _run_ablation(args: argparse.Namespace) -> None:
    config, analysis_root = _ablation_config(
        args,
        run_id=f"{args.run_id}-{args.variant}",
    )
    tasks = load_tasks(
        config.tasks_dir,
        _task_selectors(args.task),
        max_tasks=args.max_tasks,
    )
    results = run_ablation_experiment(
        config,
        tasks,
        variant=args.variant,
        bundle_root=args.bundle_root or analysis_root / "bundles",
        analysis_root=analysis_root,
        run_id=args.run_id,
        rerun_failed=args.rerun_failed,
    )
    print(
        json.dumps(
            {
                "run_id": args.run_id,
                "variant": args.variant,
                "completed": sum(result.status == "completed" for result in results),
                "failed": sum(result.status == "failed" for result in results),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if any(result.status == "failed" for result in results):
        raise SystemExit(1)


def _evaluate_ablation(args: argparse.Namespace) -> None:
    run_id = require_analysis_run_id(args.run_id)
    judge = _ablation_judge_settings(args)
    result = run_ablation_bradley_terry(
        args.analysis_root,
        run_id=run_id,
        tasks_dir=DATA_ROOT / "bench" / "tasks",
        env_file=args.env_file,
        judge_model=judge.model,
        reasoning_effort=judge.reasoning_effort,
        concurrency=judge.concurrency if args.concurrency is None else args.concurrency,
        alpha=judge.alpha,
    )
    print(
        json.dumps(
            {
                "run_id": run_id,
                "methods": len(result["methods"]),
                "judge_calls": len(result["pairwise_details"]),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def _aggregate_ablation(args: argparse.Namespace) -> None:
    judge = _ablation_judge_settings(args)
    result = aggregate_ablation(
        args.analysis_root,
        run_id=args.run_id,
        tasks_dir=DATA_ROOT / "bench" / "tasks",
        judge_model=judge.model,
        reasoning_effort=judge.reasoning_effort,
        alpha=judge.alpha,
    )
    print(
        json.dumps(
            {"run_id": args.run_id, "task_count": result["task_count"]},
            ensure_ascii=False,
            indent=2,
        )
    )


def _ablation_judge_settings(args: argparse.Namespace) -> AblationJudgeSettings:
    profile = resolve_profile_arguments(args, ProfileLoader(PROFILE_ROOT))
    return AblationJudgeSettings.from_profile(profile)

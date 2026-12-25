"""Fail-closed command-line orchestration for the SkillsBench experiment."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from skillfabric.runtime.llm import read_env_file

from skillfabric_experiments.core.cli import add_profile_arguments, resolve_profile_arguments
from skillfabric_experiments.core.graph import inspect_graph_workspace
from skillfabric_experiments.core.profiles import ProfileLoader
from skillfabric_experiments.paths import CONFIG_ROOT, EXPERIMENT_ROOT
from skillfabric_experiments.skillsbench.aggregate import aggregate_run
from skillfabric_experiments.skillsbench.benchmark import (
    DEFAULT_RELEASE_ROOT,
    BenchmarkValidation,
    validate_benchmark_release,
)
from skillfabric_experiments.skillsbench.codex_explorer import (
    CodexExplorerConfig,
    CodexWikiExplorer,
    validate_skillfabric_route_runtime,
)
from skillfabric_experiments.skillsbench.config import TRIAL_SLOTS, ConditionSpec, condition_spec
from skillfabric_experiments.skillsbench.corpus import CorpusManifest, load_corpus_manifest
from skillfabric_experiments.skillsbench.gold import (
    DEFAULT_GOLD_LAYER_ROOT,
    GoldLayer,
    load_gold_layer,
)
from skillfabric_experiments.skillsbench.graph import (
    GraphValidation,
    GraphValidationError,
    validate_graph_workspace,
)
from skillfabric_experiments.skillsbench.methods import (
    AdapterNotInstalledError,
    GoldenSkillsMethod,
    RecordedSkillRouterMethod,
    WithoutSkillsMethod,
    create_method,
)
from skillfabric_experiments.skillsbench.runner import (
    ResumeMismatchError,
    RunSpec,
    execute_run,
    load_run_spec,
    package_check_run,
    prepare_run,
)
from skillfabric_experiments.skillsbench.settings import SkillsBenchSettings
from skillfabric_experiments.skillsbench.skillfabric_method import SkillFabricMethod
from skillfabric_experiments.skillsbench.skillrouter_selection import (
    SkillRouterSelection,
    load_skillrouter_selection,
)
from skillfabric_experiments.skillsbench.skillsvote_selection import (
    RecordedSkillsVoteMethod,
    SkillsVoteSelection,
    load_skillsvote_selection,
)

PROFILE_ROOT = CONFIG_ROOT

_SECRET_ASSIGNMENT = re.compile(
    r"(?i)\b((?:OPENAI|ANTHROPIC|CODEX|SKILLFABRIC_LLM)_?(?:API_KEY|AUTH_TOKEN)"
    r"|API_KEY)\s*=\s*([^\s,;]+)"
)
_BEARER = re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/-]+")
_OPENAI_TOKEN = re.compile(r"\bsk-[A-Za-z0-9._-]{8,}\b")
_PASSTHROUGH_ENV = frozenset(
    {
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "SSL_CERT_DIR",
        "SSL_CERT_FILE",
    }
)
_PUBLICATION_SECRET_VALUE_KEYS = (
    "EMBEDDING_API_KEY",
    "SKILLFABRIC_LLM_API_KEY",
    "API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "EMBEDDING_BASE_URL",
    "SKILLFABRIC_LLM_API_BASE",
    "BASE_URL",
    "OPENAI_BASE_URL",
    "OPENAI_API_BASE",
    "ANTHROPIC_BASE_URL",
    "HTTP_PROXY",
    "HTTPS_PROXY",
)


@dataclass(frozen=True, slots=True)
class _ValidatedExperiment:
    settings: SkillsBenchSettings
    condition: ConditionSpec
    benchmark: BenchmarkValidation
    corpus: CorpusManifest | None
    graph: GraphValidation | None
    gold: GoldLayer | None
    skillrouter_selection: SkillRouterSelection | None
    skillsvote_selection: SkillsVoteSelection | None
    route_runtime: Mapping[str, Any] | None
    env_file: Path
    source_env: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class _ExistingRun:
    spec: RunSpec
    benchmark: BenchmarkValidation
    corpus: CorpusManifest | None
    graph: GraphValidation | None
    gold: GoldLayer | None


class _CliArgumentError(ValueError):
    """An argparse contract failure that has not written to stderr."""


class _JsonArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise _CliArgumentError(message)


def build_parser() -> argparse.ArgumentParser:
    """Build the formal experiment CLI."""

    parser = _JsonArgumentParser(prog="skillfabric-skillsbench")
    commands = parser.add_subparsers(dest="command", required=True)

    validate_parser = commands.add_parser(
        "validate",
        help="Validate the locked release, runtime, and ready G_SB workspace",
    )
    _add_new_run_arguments(validate_parser)
    validate_parser.set_defaults(handler=_handle_validate)

    prepare_parser = commands.add_parser(
        "prepare",
        help="Prepare task selections for the configured execution trials",
    )
    _add_new_run_arguments(prepare_parser)
    prepare_parser.add_argument("--run-id", required=True)
    prepare_parser.add_argument("--run-root", type=Path)
    prepare_parser.set_defaults(handler=_handle_prepare)

    package_parser = commands.add_parser(
        "package-check",
        help="Resolve the selected local package closure and freeze it when complete",
    )
    _add_existing_graph_arguments(package_parser)
    package_parser.add_argument("--package-store", type=Path)
    package_parser.add_argument(
        "--freeze-missing",
        action="store_true",
        help="count missing runtime packages as terminal failures",
    )
    package_parser.set_defaults(handler=_handle_package_check)

    execute_parser = commands.add_parser(
        "execute",
        help="Execute prepared task/trial slots",
    )
    _add_existing_graph_arguments(execute_parser)
    execute_parser.add_argument("--package-store", type=Path)
    execute_parser.add_argument("--env-file", type=Path)
    execute_parser.add_argument(
        "--trial",
        dest="trials",
        action="append",
        type=int,
        choices=TRIAL_SLOTS,
        help="Execute only this formal trial in the current invocation; may be repeated",
    )
    execute_parser.set_defaults(handler=_handle_execute)

    aggregate_parser = commands.add_parser(
        "aggregate",
        help="Compute task-macro scores and the locked task bootstrap CI",
    )
    aggregate_parser.add_argument("--run-root", type=Path, required=True)
    aggregate_parser.add_argument(
        "--release-root",
        type=Path,
        default=DEFAULT_RELEASE_ROOT,
    )
    aggregate_parser.set_defaults(handler=_handle_aggregate)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Run one CLI command with final JSON on stdout and progress on stderr."""

    try:
        args = build_parser().parse_args(argv)
        report = args.handler(args)
    except Exception as exc:  # noqa: BLE001 - CLI converts failures to stable JSON.
        payload = {
            "error": _error_code(exc),
            "message": _redact_error(str(exc)),
        }
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True), file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _format_progress_event(event: Mapping[str, Any]) -> str:
    stage = str(event.get("stage", "run"))
    completed = int(event.get("completed_slots", 0))
    total = int(event.get("total_slots", 0))
    active = int(event.get("active_slots", 0))
    percent = (100.0 * completed / total) if total else 0.0
    prefix = f"[skillsbench] {stage} {completed}/{total} ({percent:.1f}%) active={active}"
    event_name = event.get("event")
    if event_name == "stage_started":
        return (
            f"{prefix} start run={event.get('run_id')} method={event.get('method_id')} "
            f"model={event.get('model')} parallel={event.get('parallelism')}"
        )
    if event_name in {"stage_completed", "stage_failed"}:
        outcome = "completed" if event_name == "stage_completed" else "failed"
        parts = [prefix, outcome]
        mean_score = event.get("observed_score_mean")
        if isinstance(mean_score, (int, float)) and not isinstance(mean_score, bool):
            parts.append(f"mean_score={float(mean_score):.4f}")
        observed_cost = event.get("observed_cost_usd")
        if isinstance(observed_cost, (int, float)) and not isinstance(observed_cost, bool):
            parts.append(f"cost_usd={float(observed_cost):.6f}")
        parts.append(f"elapsed={_format_duration(event.get('elapsed_seconds'))}")
        return " ".join(parts)

    parts = [prefix, str(event.get("slot", "unknown-slot")), "->", str(event.get("status"))]
    reward = event.get("reward")
    if isinstance(reward, (int, float)) and not isinstance(reward, bool):
        parts.append(f"reward={float(reward):.3f}")
    attempts = event.get("attempts")
    if type(attempts) is int:
        parts.append(f"attempts={attempts}")
    cost = event.get("cost_usd")
    if isinstance(cost, (int, float)) and not isinstance(cost, bool):
        parts.append(f"cost_usd={float(cost):.6f}")
    parts.append(f"elapsed={_format_duration(event.get('elapsed_seconds'))}")
    eta = event.get("eta_seconds")
    if isinstance(eta, (int, float)) and not isinstance(eta, bool):
        parts.append(f"eta={_format_duration(eta)}")
    return " ".join(parts)


def _format_duration(value: Any) -> str:
    seconds = max(0, round(float(value or 0.0)))
    if seconds < 60:
        return f"{seconds}s"
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m{seconds:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m"


def _emit_progress_event(event: dict[str, Any]) -> None:
    print(_format_progress_event(event), file=sys.stderr, flush=True)


def _add_new_run_arguments(parser: argparse.ArgumentParser) -> None:
    add_profile_arguments(
        parser,
        defaults=("skillsbench/base",),
    )
    parser.add_argument(
        "--executor-index",
        type=int,
        default=0,
        help="zero-based executor selected from run.executors",
    )
    parser.add_argument("--graph-workspace", type=Path)


def _add_existing_graph_arguments(
    parser: argparse.ArgumentParser,
) -> None:
    add_profile_arguments(parser, defaults=("skillsbench/base",))
    parser.add_argument("--executor-index", type=int, default=0)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument(
        "--release-root",
        type=Path,
    )
    parser.add_argument("--graph-workspace", type=Path)
    parser.add_argument("--corpus-manifest", type=Path)
    parser.add_argument("--gold-layer", type=Path)


def _handle_validate(args: argparse.Namespace) -> dict[str, Any]:
    return _validate_experiment(args)


def _validate_experiment(args: argparse.Namespace) -> dict[str, Any]:
    validated = _validate_new_run(args)
    return {
        "ready": True,
        "configuration": {
            "dataset_id": validated.settings.dataset_id,
            "condition": validated.settings.condition_id,
            "model": validated.settings.model,
            "reasoning_effort": validated.settings.reasoning_effort,
            "trials": list(validated.settings.trial_slots),
            "routing": {
                "max_selected_skills": validated.settings.max_selected_skills,
                "seed_limit": validated.settings.seed_limit,
                "expanded_limit": validated.settings.expanded_limit,
                "max_depth": validated.settings.max_depth,
            },
        },
        "condition": validated.condition.to_dict(),
        "benchmark": validated.benchmark.to_dict(),
        "corpus": (
            {
                "corpus_id": validated.corpus.corpus_id,
                "skill_count": validated.corpus.skill_count,
                "manifest_sha256": validated.corpus.manifest_sha256,
            }
            if validated.corpus is not None
            else None
        ),
        "graph": validated.graph.to_dict() if validated.graph is not None else None,
        "gold": (
            {
                "manifest_sha256": validated.gold.manifest_sha256,
                "packages_sha256": validated.gold.packages_sha256,
                "placements_sha256": validated.gold.placements_sha256,
                "task_count": validated.gold.task_count,
                "placement_count": validated.gold.placement_count,
                "package_count": validated.gold.package_count,
            }
            if validated.gold is not None
            else None
        ),
        "skillrouter": (
            validated.skillrouter_selection.metadata
            if validated.skillrouter_selection is not None
            else None
        ),
        "skillsvote": (
            validated.skillsvote_selection.metadata
            if validated.skillsvote_selection is not None
            else None
        ),
        "route_runtime": (
            dict(validated.route_runtime) if validated.route_runtime is not None else None
        ),
    }


def _handle_prepare(args: argparse.Namespace) -> dict[str, Any]:
    validated = _validate_new_run(args)
    if args.method == "skillfabric" and (validated.corpus is None or validated.graph is None):
        raise AssertionError("SkillFabric validation returned no corpus or graph")
    if args.method == "golden_skills" and validated.gold is None:
        raise AssertionError("Golden validation returned no gold layer")
    if args.method == "skillrouter" and validated.skillrouter_selection is None:
        raise AssertionError("SkillRouter validation returned no fixed selection")
    if args.method == "skillsvote" and validated.skillsvote_selection is None:
        raise AssertionError("SkillsVote validation returned no frozen selection")
    skillrouter_selection = getattr(validated, "skillrouter_selection", None)
    skillsvote_selection = getattr(validated, "skillsvote_selection", None)
    spec = RunSpec(
        run_id=args.run_id,
        run_root=args.run_root,
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        method_id=args.method,
        candidate_corpus_sha256=(
            validated.corpus.manifest_sha256 if validated.corpus is not None else None
        ),
        method_metadata=_method_metadata(validated),
        graph_build_id=validated.graph.build_id if validated.graph is not None else None,
        benchmark_roster_sha256=validated.benchmark.release.roster_sha256,
        embedding_model_id=(
            validated.graph.embedding_model_id if validated.graph is not None else None
        ),
        embedding_dimension=(
            validated.graph.embedding_dimension if validated.graph is not None else None
        ),
        graph_workspace=validated.settings.graph_workspace,
        parent_run_id=None,
        trial_slots=validated.settings.trial_slots,
        route_parallel=validated.settings.route_parallel,
        execute_parallel=validated.settings.execute_parallel,
        server_rpm=validated.settings.server_rpm,
        max_selected_skills=validated.settings.max_selected_skills,
        seed_limit=validated.settings.seed_limit,
        expanded_limit=validated.settings.expanded_limit,
        max_depth=validated.settings.max_depth,
    )

    def method_factory() -> Any:
        factories: dict[str, Callable[[], Any]] = {
            "without_skills": WithoutSkillsMethod,
        }
        if validated.gold is not None:
            factories["golden_skills"] = lambda: GoldenSkillsMethod(
                validated.gold.task_to_canonical_ids
            )
        if skillrouter_selection is not None:
            factories["skillrouter"] = lambda: RecordedSkillRouterMethod(
                skillrouter_selection.task_to_canonical_ids
            )
        if skillsvote_selection is not None:
            factories["skillsvote"] = lambda: RecordedSkillsVoteMethod(skillsvote_selection)

        def skillfabric_factory() -> SkillFabricMethod:
            if validated.graph is None:
                raise AssertionError("SkillFabric factory has no validated graph")
            explorer_config = CodexExplorerConfig(
                model=spec.model,
                reasoning_effort=spec.reasoning_effort,
                max_selected_skills=spec.max_selected_skills,
                max_attempts=validated.settings.explorer_max_attempts,
                timeout_seconds=validated.settings.explorer_timeout_seconds,
                retry_delay_seconds=validated.settings.explorer_retry_delay_seconds,
            )
            explorer = CodexWikiExplorer(
                explorer_config,
                source_env=validated.source_env,
            )
            return SkillFabricMethod(
                graph_workspace=args.graph_workspace,
                env_file=validated.env_file,
                explorer=explorer,
                planner_api_key=validated.source_env["OPENAI_API_KEY"],
                planner_api_base=validated.source_env["OPENAI_BASE_URL"],
                expected_embedding_model_id=validated.graph.embedding_model_id,
                expected_embedding_dimension=validated.graph.embedding_dimension,
                seed_limit=spec.seed_limit,
                expanded_limit=spec.expanded_limit,
                max_depth=spec.max_depth,
                planner_timeout_seconds=validated.settings.planner_timeout_seconds,
                planner_max_attempts=validated.settings.planner_max_attempts,
            )

        factories["skillfabric"] = skillfabric_factory
        return create_method(args.method, factories=factories)

    tasks = _tasks_for_run(spec, validated.benchmark)
    return prepare_run(
        spec,
        tasks,
        method_factory=method_factory,
        secret_values=_publication_secret_values(
            validated.env_file,
            validated.source_env,
        ),
        progress_callback=_emit_progress_event,
    )


def _handle_package_check(args: argparse.Namespace) -> dict[str, Any]:
    existing = _validate_existing_run(args)
    condition = condition_spec(existing.spec.method_id)
    if condition.requires_package_store and args.package_store is None:
        raise _CliArgumentError(f"{condition.condition_id} requires: --package-store")
    return package_check_run(
        existing.spec,
        _tasks_for_run(existing.spec, existing.benchmark),
        package_store=(
            args.package_store
            if args.package_store is not None
            else existing.spec.run_root / ".unused-package-store"
        ),
        freeze_missing=getattr(args, "freeze_missing", False),
        graph_skill_digests=_expected_skill_digests(existing),
    )


def _handle_execute(args: argparse.Namespace) -> dict[str, Any]:
    spec = load_run_spec(args.run_root)
    _resolve_existing_run_arguments(args, spec)
    benchmark = validate_benchmark_release(args.release_root)
    if benchmark.release.roster_sha256 != spec.benchmark_roster_sha256:
        raise ResumeMismatchError("SkillsBench roster does not match the immutable run manifest")
    terminal_manifest = spec.run_root / "terminal_results.json"
    if terminal_manifest.exists() or terminal_manifest.is_symlink():
        if getattr(args, "trials", None):
            raise _CliArgumentError("--trial is only valid for an unsealed run")
        unused_path = spec.run_root / ".sealed-resume-unused"
        return execute_run(
            spec,
            _tasks_for_run(spec, benchmark),
            package_store=unused_path,
            graph_skill_digests={},
            tasks_dir=Path(args.release_root) / "tasks",
            source_env={},
            progress_callback=_emit_progress_event,
        )

    _require_unsealed_execute_arguments(args, spec)
    existing = _validate_existing_run(args)
    source_env, env_file = _runtime_source_env(
        args.env_file,
        model=existing.spec.model,
        reasoning_effort=existing.spec.reasoning_effort,
    )
    return execute_run(
        existing.spec,
        _tasks_for_run(existing.spec, existing.benchmark),
        package_store=(
            args.package_store
            if args.package_store is not None
            else existing.spec.run_root / ".unused-package-store"
        ),
        graph_skill_digests=_expected_skill_digests(existing),
        tasks_dir=Path(args.release_root) / "tasks",
        source_env=source_env,
        secret_values=_publication_secret_values(env_file, source_env),
        trial_slots=getattr(args, "trials", None),
        progress_callback=_emit_progress_event,
    )


def _require_unsealed_execute_arguments(args: argparse.Namespace, spec: RunSpec) -> None:
    condition = condition_spec(spec.method_id)
    fields = ["env_file"]
    if condition.requires_package_store:
        fields.append("package_store")
    if condition.requires_corpus:
        fields.append("corpus_manifest")
    if condition.requires_graph:
        fields.append("graph_workspace")
    missing = [f"--{field.replace('_', '-')}" for field in fields if getattr(args, field) is None]
    if missing:
        raise _CliArgumentError(
            "the following arguments are required for unsealed execute: " + ", ".join(missing)
        )


def _handle_aggregate(args: argparse.Namespace) -> dict[str, Any]:
    spec = load_run_spec(args.run_root)
    benchmark = validate_benchmark_release(args.release_root)
    if benchmark.release.roster_sha256 != spec.benchmark_roster_sha256:
        raise ResumeMismatchError("SkillsBench roster does not match the immutable run manifest")
    return aggregate_run(spec.run_root, _tasks_for_run(spec, benchmark))


def _validate_new_run(args: argparse.Namespace) -> _ValidatedExperiment:
    settings = _resolve_new_run_arguments(args)
    condition = condition_spec(args.method)
    _validate_new_run_inputs(args, condition)
    benchmark = validate_benchmark_release(args.release_root)
    source_env, env_file = _runtime_source_env(
        args.env_file,
        model=args.model,
        reasoning_effort=args.reasoning_effort,
    )
    corpus = load_corpus_manifest(args.corpus_manifest) if condition.requires_corpus else None
    gold = (
        load_gold_layer(
            getattr(args, "gold_layer", None) or DEFAULT_GOLD_LAYER_ROOT,
            expected_task_ids=benchmark.task_ids,
        )
        if condition.condition_id == "golden_skills"
        else None
    )
    skillrouter_selection = None
    if condition.condition_id == "skillrouter":
        if corpus is None:
            raise AssertionError("SkillRouter validation returned no candidate corpus")
        skillrouter_selection = load_skillrouter_selection(
            args.skillrouter_selection,
            expected_task_ids=benchmark.task_ids,
            candidate_ids=corpus.nodes,
        )
    skillsvote_selection = None
    if condition.condition_id == "skillsvote":
        if corpus is None:
            raise AssertionError("SkillsVote validation returned no candidate corpus")
        skillsvote_selection = load_skillsvote_selection(
            args.skillsvote_selection,
            expected_task_ids=benchmark.task_ids,
            candidate_ids=corpus.nodes,
        )
    graph = None
    if condition.requires_graph:
        assert corpus is not None
        graph_workspace = inspect_graph_workspace(
            args.graph_workspace,
            expected_graph="G_SB",
        )
        args.graph_build_id = graph_workspace.build_id
        graph = validate_graph_workspace(
            args.graph_workspace,
            args.graph_build_id,
            corpus,
        )
    route_runtime = None
    if condition.condition_id == "skillfabric":
        route_runtime = validate_skillfabric_route_runtime(
            CodexExplorerConfig(
                model=args.model,
                reasoning_effort=args.reasoning_effort,
                max_selected_skills=settings.max_selected_skills,
                max_attempts=settings.explorer_max_attempts,
                timeout_seconds=settings.explorer_timeout_seconds,
                retry_delay_seconds=settings.explorer_retry_delay_seconds,
            )
        )
    return _ValidatedExperiment(
        settings=settings,
        condition=condition,
        benchmark=benchmark,
        corpus=corpus,
        graph=graph,
        gold=gold,
        skillrouter_selection=skillrouter_selection,
        skillsvote_selection=skillsvote_selection,
        route_runtime=route_runtime,
        env_file=env_file,
        source_env=source_env,
    )


def _resolve_new_run_arguments(args: argparse.Namespace) -> SkillsBenchSettings:
    if args.profile_layers == ["skillsbench/base"]:
        args.profile_layers = [*args.profile_layers, "skillsbench/skillfabric"]
    profile = resolve_profile_arguments(args, ProfileLoader(PROFILE_ROOT))
    settings = SkillsBenchSettings.from_profile(
        profile,
        experiment_root=EXPERIMENT_ROOT,
        executor_index=args.executor_index,
        graph_workspace=args.graph_workspace,
    )
    args.method = settings.condition_id
    args.release_root = settings.release_root
    args.env_file = settings.env_file
    args.model = settings.model
    args.reasoning_effort = settings.reasoning_effort
    args.execute_parallel = settings.execute_parallel
    args.corpus_manifest = settings.corpus_manifest if settings.requires_corpus else None
    args.gold_layer = settings.gold_layer
    args.skillrouter_selection = (
        settings.selection_path if settings.condition_id == "skillrouter" else None
    )
    args.skillsvote_selection = (
        settings.selection_path if settings.condition_id == "skillsvote" else None
    )
    args.graph_build_id = None
    if hasattr(args, "run_id") and args.run_root is None:
        args.run_root = settings.runs_root / settings.condition_id / settings.model / args.run_id
    return settings


def _validate_new_run_inputs(args: argparse.Namespace, condition: ConditionSpec) -> None:
    missing: list[str] = []
    if condition.requires_corpus and args.corpus_manifest is None:
        missing.append("--corpus-manifest")
    if (
        condition.condition_id == "skillrouter"
        and getattr(args, "skillrouter_selection", None) is None
    ):
        missing.append("--skillrouter-selection")
    if (
        condition.condition_id == "skillsvote"
        and getattr(args, "skillsvote_selection", None) is None
    ):
        missing.append("--skillsvote-selection")
    if condition.requires_graph and args.graph_workspace is None:
        missing.append("--graph-workspace")
    if missing:
        raise _CliArgumentError(f"{condition.condition_id} requires: " + ", ".join(missing))
    unexpected: list[str] = []
    if condition.condition_id != "golden_skills" and getattr(args, "gold_layer", None) is not None:
        unexpected.append("--gold-layer")
    if (
        condition.condition_id != "skillrouter"
        and getattr(args, "skillrouter_selection", None) is not None
    ):
        unexpected.append("--skillrouter-selection")
    if (
        condition.condition_id != "skillsvote"
        and getattr(args, "skillsvote_selection", None) is not None
    ):
        unexpected.append("--skillsvote-selection")
    if not condition.requires_corpus and args.corpus_manifest is not None:
        unexpected.append("--corpus-manifest")
    if not condition.requires_graph and args.graph_workspace is not None:
        unexpected.append("--graph-workspace")
    if unexpected:
        raise _CliArgumentError(
            f"{condition.condition_id} does not accept: " + ", ".join(unexpected)
        )


def _validate_existing_run(args: argparse.Namespace) -> _ExistingRun:
    spec = load_run_spec(args.run_root)
    _resolve_existing_run_arguments(args, spec)
    condition = condition_spec(spec.method_id)
    _validate_existing_run_inputs(args, condition)
    benchmark = validate_benchmark_release(args.release_root)
    if benchmark.release.roster_sha256 != spec.benchmark_roster_sha256:
        raise ResumeMismatchError("SkillsBench roster does not match the immutable run manifest")
    corpus = load_corpus_manifest(args.corpus_manifest) if condition.requires_corpus else None
    gold = (
        load_gold_layer(
            getattr(args, "gold_layer", None) or DEFAULT_GOLD_LAYER_ROOT,
            expected_task_ids=benchmark.task_ids,
        )
        if condition.condition_id == "golden_skills"
        else None
    )
    if gold is not None and dict(spec.method_metadata) != gold.metadata:
        raise ResumeMismatchError("gold layer does not match the immutable run manifest")
    if corpus is not None and corpus.manifest_sha256 != spec.candidate_corpus_sha256:
        raise ResumeMismatchError("candidate corpus does not match the immutable run manifest")
    graph = None
    if condition.requires_graph:
        assert corpus is not None
        graph = validate_graph_workspace(
            args.graph_workspace,
            spec.graph_build_id,
            corpus,
        )
        if (
            graph.embedding_model_id != spec.embedding_model_id
            or graph.embedding_dimension != spec.embedding_dimension
        ):
            raise ResumeMismatchError(
                "graph embedding identity does not match the immutable run manifest"
            )
    return _ExistingRun(
        spec=spec,
        benchmark=benchmark,
        corpus=corpus,
        graph=graph,
        gold=gold,
    )


def _resolve_existing_run_arguments(
    args: argparse.Namespace,
    spec: RunSpec,
) -> SkillsBenchSettings:
    condition_profile = f"skillsbench/{spec.method_id}"
    if condition_profile not in args.profile_layers:
        args.profile_layers = [*args.profile_layers, condition_profile]
    profile = resolve_profile_arguments(args, ProfileLoader(PROFILE_ROOT))
    graph_workspace = args.graph_workspace or spec.graph_workspace
    settings = SkillsBenchSettings.from_profile(
        profile,
        experiment_root=EXPERIMENT_ROOT,
        executor_index=args.executor_index,
        graph_workspace=graph_workspace,
    )
    if (
        settings.condition_id != spec.method_id
        or settings.model != spec.model
        or settings.reasoning_effort != spec.reasoning_effort
    ):
        raise ResumeMismatchError("profile does not match the existing run configuration")
    args.release_root = args.release_root or settings.release_root
    args.graph_workspace = graph_workspace
    args.corpus_manifest = args.corpus_manifest or (
        settings.corpus_manifest if settings.requires_corpus else None
    )
    args.gold_layer = args.gold_layer or settings.gold_layer
    if hasattr(args, "package_store") and args.package_store is None:
        args.package_store = settings.package_store
    if hasattr(args, "env_file") and args.env_file is None:
        args.env_file = settings.env_file
    return settings


def _validate_existing_run_inputs(args: argparse.Namespace, condition: ConditionSpec) -> None:
    missing: list[str] = []
    if condition.requires_corpus and args.corpus_manifest is None:
        missing.append("--corpus-manifest")
    if condition.requires_graph and args.graph_workspace is None:
        missing.append("--graph-workspace")
    if missing:
        raise _CliArgumentError(f"{condition.condition_id} requires: " + ", ".join(missing))
    unexpected: list[str] = []
    if condition.condition_id != "golden_skills" and getattr(args, "gold_layer", None) is not None:
        unexpected.append("--gold-layer")
    if not condition.requires_corpus and args.corpus_manifest is not None:
        unexpected.append("--corpus-manifest")
    if not condition.requires_graph and args.graph_workspace is not None:
        unexpected.append("--graph-workspace")
    if unexpected:
        raise _CliArgumentError(
            f"{condition.condition_id} does not accept: " + ", ".join(unexpected)
        )


def _method_metadata(validated: _ValidatedExperiment) -> Mapping[str, Any]:
    if validated.condition.condition_id == "without_skills":
        return {"query_source": "task.md", "selection": "empty"}
    if validated.condition.condition_id == "golden_skills":
        if validated.gold is None:
            raise AssertionError("Golden method metadata has no gold layer")
        return validated.gold.metadata
    if validated.condition.condition_id == "skillrouter":
        if validated.skillrouter_selection is None:
            raise AssertionError("SkillRouter method metadata has no recorded selection")
        return validated.skillrouter_selection.metadata
    if validated.condition.condition_id == "skillsvote":
        if validated.skillsvote_selection is None:
            raise AssertionError("SkillsVote method metadata has no recorded selection")
        return validated.skillsvote_selection.metadata
    if validated.route_runtime is None:
        raise AssertionError("SkillFabric method metadata has no route runtime")
    return {
        "query_source": "task.md",
        "selection": "skillfabric-product-route",
        "route_runtime": dict(validated.route_runtime),
    }


def _tasks_for_run(spec: RunSpec, benchmark: BenchmarkValidation) -> tuple[Any, ...]:
    del spec
    return benchmark.tasks


def _expected_skill_digests(existing: _ExistingRun) -> Mapping[str, str]:
    if existing.gold is not None:
        return existing.gold.skill_md_sha256
    return {}


def _runtime_source_env(
    env_file: str | Path,
    *,
    model: str,
    reasoning_effort: str,
) -> tuple[dict[str, str], Path]:
    if not model.strip() or not reasoning_effort.strip():
        raise ValueError("model and reasoning effort must be non-empty")
    raw_path = Path(env_file).expanduser()
    if raw_path.is_symlink() or not raw_path.is_file():
        raise FileNotFoundError("runtime env file is missing or is not a regular file")
    path = raw_path.resolve()
    values = read_env_file(path)

    api_key = _first_value(
        values,
        ("OPENAI_API_KEY",),
    )
    base_url = _first_value(
        values,
        ("OPENAI_BASE_URL",),
    )
    if not api_key:
        raise ValueError("runtime env requires OPENAI_API_KEY")
    if not base_url:
        raise ValueError("runtime env requires a Responses-compatible base URL")
    source_env = {
        key: values.get(key) or os.environ[key]
        for key in _PASSTHROUGH_ENV
        if values.get(key) or os.environ.get(key)
    }
    source_env["OPENAI_API_KEY"] = api_key
    source_env["OPENAI_BASE_URL"] = base_url
    source_env["PATH"] = os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin")
    return source_env, path


def _first_value(
    values: Mapping[str, str],
    keys: tuple[str, ...],
    *,
    default: str = "",
) -> str:
    for key in keys:
        if values.get(key):
            return values[key]
    for key in keys:
        if os.environ.get(key):
            return os.environ[key]
    return default


def _publication_secret_values(
    env_file: str | Path,
    source_env: Mapping[str, str],
) -> tuple[str, ...]:
    """Collect runtime credential and endpoint values without publishing their names or values."""

    values = read_env_file(env_file)
    secrets: set[str] = set()
    for key in _PUBLICATION_SECRET_VALUE_KEYS:
        value = values.get(key) or os.environ.get(key)
        if isinstance(value, str) and value:
            secrets.add(value)
        normalized = source_env.get(key)
        if isinstance(normalized, str) and normalized:
            secrets.add(normalized)
    return tuple(sorted(secrets))


def _error_code(exc: BaseException) -> str:
    if isinstance(exc, _CliArgumentError):
        return "invalid_arguments"
    if isinstance(exc, GraphValidationError):
        return exc.code
    if isinstance(exc, AdapterNotInstalledError):
        return "adapter_not_installed"
    if isinstance(exc, ResumeMismatchError):
        return "resume_mismatch"
    if isinstance(exc, FileNotFoundError):
        return "missing_artifact"
    if isinstance(exc, (TypeError, ValueError)):
        return "validation_error"
    return "stage_failed"


def _redact_error(message: str) -> str:
    redacted = _SECRET_ASSIGNMENT.sub(lambda match: f"{match.group(1)}=[redacted]", message)
    redacted = _BEARER.sub("Bearer [redacted]", redacted)
    return _OPENAI_TOKEN.sub("[redacted]", redacted)


__all__ = ["build_parser", "main"]

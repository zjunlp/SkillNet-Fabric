"""JSON-only CLI for SkillRouter localization-exploration analysis."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from skillfabric.storage import Workspace
from skillfabric.wiki.loader import WikiSource, load_wiki_source

from skillfabric_experiments.core.cli import (
    add_profile_arguments,
    resolve_profile_arguments,
    write_json,
)
from skillfabric_experiments.core.profiles import ProfileLoader
from skillfabric_experiments.paths import CONFIG_ROOT
from skillfabric_experiments.skillrouter.artifacts import sanitize_json, sanitize_text
from skillfabric_experiments.skillrouter.capabilities import preflight
from skillfabric_experiments.skillrouter.config import (
    DATA_ROOT,
    DEFAULT_CODEX_BIN,
    DEFAULT_SCORED_TASKS,
    IDENTITY_ROOT,
    SKILLROUTER_ROOT,
)
from skillfabric_experiments.skillrouter.data import (
    load_scored_tasks,
    load_scoring_labels,
    validate_route_data,
)
from skillfabric_experiments.skillrouter.graph import (
    GraphValidationReport,
    validate_graph_workspace,
)
from skillfabric_experiments.skillrouter.identity import IdentityMap, load_identity_map
from skillfabric_experiments.skillrouter.localization_analysis.aggregation import (
    aggregate_localization_analysis,
)
from skillfabric_experiments.skillrouter.localization_analysis.method import (
    LocalizationAnalysisMethod,
)
from skillfabric_experiments.skillrouter.localization_analysis.preparation import (
    DEFAULT_PREPARATION_PARALLEL,
    DEFAULT_STORE_ROOT,
    prepare_localization_store,
)
from skillfabric_experiments.skillrouter.localization_analysis.protocol import (
    ANALYSIS_PROTOCOL,
    PAPER_ANALYSIS_PROTOCOL,
    LocalizationAnalysisProtocol,
    analysis_run_config,
    graph_snapshot_sha256,
)
from skillfabric_experiments.skillrouter.localization_analysis.settings import (
    LocalizationAnalysisSettings,
)
from skillfabric_experiments.skillrouter.localization_analysis.store import (
    LocalizationStore,
    LocalizationStoreManifest,
    load_localization_store,
)
from skillfabric_experiments.skillrouter.models import BenchmarkTask
from skillfabric_experiments.skillrouter.runner import prepare_run, run_experiment
from skillfabric_experiments.skillrouter.scoring import score_run

DEFAULT_ANALYSIS_RUNS_ROOT = SKILLROUTER_ROOT / "runs" / "analysis" / ANALYSIS_PROTOCOL.protocol_id
PROFILE_ROOT = CONFIG_ROOT
_TERMINAL_STATUSES = {"completed_nonempty", "completed_empty", "route_failed"}


class CliUsageError(ValueError):
    pass


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise CliUsageError(message)


@dataclass(frozen=True, slots=True)
class AnalysisContext:
    tasks: tuple[BenchmarkTask, ...]
    identities: IdentityMap
    graph_report: GraphValidationReport
    graph_fingerprint: str
    source: WikiSource
    store: LocalizationStore
    protocol: LocalizationAnalysisProtocol = PAPER_ANALYSIS_PROTOCOL


def load_analysis_context(
    *,
    store_root: str | Path,
    graph_workspace: str | Path,
    data_root: str | Path,
    identity_root: str | Path,
    scored_tasks: str | Path,
    verify_store_content: bool = True,
    protocol: LocalizationAnalysisProtocol = PAPER_ANALYSIS_PROTOCOL,
) -> AnalysisContext:
    if type(verify_store_content) is not bool:
        raise ValueError("verify_store_content must be a boolean")
    tasks = load_scored_tasks(data_root, scored_tasks_path=scored_tasks)
    if len(tasks) != protocol.scored_task_count:
        raise ValueError("loaded task roster does not match the configured protocol")
    identities = load_identity_map(identity_root, data_root=data_root)
    report = validate_graph_workspace(graph_workspace, identities)
    fingerprint = graph_snapshot_sha256(report)
    source = load_wiki_source(Workspace(graph_workspace))
    if source.build_id != report.build_id:
        raise ValueError("validated graph build differs from the Wiki source")
    store = load_localization_store(
        store_root,
        tasks=tasks,
        graph_build_id=report.build_id,
        graph_fingerprint=fingerprint,
        verify_content=verify_store_content,
        protocol=protocol,
    )
    return AnalysisContext(
        tasks=tasks,
        identities=identities,
        graph_report=report,
        graph_fingerprint=fingerprint,
        source=source,
        store=store,
        protocol=protocol,
    )


@dataclass(frozen=True, slots=True)
class AnalysisCliDependencies:
    prepare_store: Callable[..., Any] = prepare_localization_store
    load_context: Callable[..., Any] = load_analysis_context
    prepare_run: Callable[..., Any] = prepare_run
    run_experiment: Callable[..., Any] = run_experiment
    score_run: Callable[..., Any] = score_run
    preflight: Callable[..., Any] = preflight
    validate_route_data: Callable[..., Any] = validate_route_data
    validate_graph_workspace: Callable[..., Any] = validate_graph_workspace
    load_scoring_labels: Callable[..., Any] = load_scoring_labels
    aggregate_analysis: Callable[..., Any] = aggregate_localization_analysis

    def __post_init__(self) -> None:
        for field in fields(self):
            if not callable(getattr(self, field.name)):
                raise ValueError(f"analysis CLI dependency {field.name} must be callable")


def default_dependencies() -> AnalysisCliDependencies:
    return AnalysisCliDependencies()


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="skillrouter-localization-analysis", allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate", allow_abbrev=False)
    _add_store_arguments(validate)
    validate.set_defaults(handler=_handle_validate)
    prepare = commands.add_parser("prepare", allow_abbrev=False)
    _add_store_arguments(prepare)
    prepare.add_argument("--env-file", required=True, type=Path)
    prepare.add_argument(
        "--parallel",
        type=_positive_integer,
        default=DEFAULT_PREPARATION_PARALLEL,
    )
    prepare.set_defaults(handler=_handle_prepare)
    for name, handler in (("preflight", _handle_preflight), ("run", _handle_run)):
        command = commands.add_parser(name, allow_abbrev=False)
        _add_store_arguments(command)
        _add_run_arguments(command)
        command.set_defaults(handler=handler)
    reproduce = commands.add_parser("reproduce", allow_abbrev=False)
    add_profile_arguments(reproduce)
    reproduce.add_argument("--graph-workspace", required=True, type=Path)
    reproduce.add_argument("--model")
    reproduce.add_argument("--localization-budget", type=_positive_integer)
    reproduce.add_argument("--repetition", type=_positive_integer)
    reproduce.add_argument("--dry-run", action="store_true")
    reproduce.set_defaults(handler=_handle_reproduce)
    score = commands.add_parser("score", allow_abbrev=False)
    score.add_argument("--run-root", required=True, type=Path)
    score.add_argument("--data-root", type=Path, default=DATA_ROOT)
    score.add_argument("--identity-root", type=Path, default=IDENTITY_ROOT)
    score.set_defaults(handler=_handle_score)

    aggregate = commands.add_parser("aggregate", allow_abbrev=False)
    _add_store_arguments(aggregate)
    aggregate.add_argument("--runs-root", type=Path, default=DEFAULT_ANALYSIS_RUNS_ROOT)
    aggregate.add_argument(
        "--output-root",
        type=Path,
        default=SKILLROUTER_ROOT / "reports" / ANALYSIS_PROTOCOL.protocol_id,
    )
    aggregate.set_defaults(handler=_handle_aggregate)
    return parser


def _add_store_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--store-root", type=Path, default=DEFAULT_STORE_ROOT)
    parser.add_argument("--graph-workspace", required=True, type=Path)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--identity-root", type=Path, default=IDENTITY_ROOT)
    parser.add_argument("--scored-tasks", type=Path, default=DEFAULT_SCORED_TASKS)


def _add_run_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--localization-budget",
        required=True,
        type=_positive_integer,
    )
    parser.add_argument(
        "--repetition",
        required=True,
        type=_positive_integer,
    )
    parser.add_argument("--env-file", required=True, type=Path)
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_ANALYSIS_RUNS_ROOT)


def main(
    argv: Sequence[str] | None = None,
    *,
    dependencies: AnalysisCliDependencies | None = None,
) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    namespace: argparse.Namespace | None = None
    try:
        namespace = build_parser().parse_args(arguments)
        deps = default_dependencies() if dependencies is None else dependencies
        if not isinstance(deps, AnalysisCliDependencies):
            raise ValueError("dependencies must be AnalysisCliDependencies")
        payload = namespace.handler(namespace, deps)
        write_json(sys.stdout, payload)
        return 0
    except CliUsageError as exc:
        _error(exc, "usage", namespace)
        return 2
    except Exception as exc:  # noqa: BLE001 - JSON-only process boundary.
        _error(exc, "failure", namespace)
        return 2


def _handle_validate(ns: argparse.Namespace, deps: AnalysisCliDependencies) -> dict[str, Any]:
    context = deps.load_context(**_context_arguments(ns))
    manifest = context.store.manifest
    return {
        "schema_version": 1,
        "command": "validate",
        "ok": True,
        "protocol_id": manifest.protocol_id,
        "task_count": len(context.tasks),
        "graph_build_id": manifest.graph_build_id,
        "graph_fingerprint": context.graph_fingerprint,
        "store_sha256": manifest.store_sha256,
    }


def _handle_prepare(ns: argparse.Namespace, deps: AnalysisCliDependencies) -> dict[str, Any]:
    manifest = deps.prepare_store(
        **_context_arguments(ns),
        env_file=ns.env_file,
        parallel=ns.parallel,
        protocol=PAPER_ANALYSIS_PROTOCOL,
    )
    if not isinstance(manifest, LocalizationStoreManifest) and not hasattr(
        manifest, "store_sha256"
    ):
        raise ValueError("prepare_store returned an invalid manifest")
    return {
        "schema_version": 1,
        "command": "prepare",
        "ok": True,
        "protocol_id": manifest.protocol_id,
        "graph_build_id": manifest.graph_build_id,
        "parallel": ns.parallel,
        "store_sha256": manifest.store_sha256,
    }


def _handle_preflight(ns: argparse.Namespace, deps: AnalysisCliDependencies) -> dict[str, Any]:
    context = deps.load_context(
        **_context_arguments(ns),
        verify_store_content=False,
    )
    config = _config(ns)
    prepared = deps.prepare_run(config, **_runner_injections(context, ns, deps))
    return {
        "schema_version": 1,
        "command": "preflight",
        "ready": bool(prepared.preflight_report.ready and prepared.capability.capable),
        "run_id": prepared.config.run_id,
        "run_root": str(prepared.run_root),
        "method_metadata": prepared.method_metadata.to_dict(),
    }


def _handle_run(ns: argparse.Namespace, deps: AnalysisCliDependencies) -> dict[str, Any]:
    context = deps.load_context(
        **_context_arguments(ns),
        verify_store_content=False,
    )
    config = _config(ns)
    outcome = deps.run_experiment(
        config,
        **_runner_injections(context, ns, deps),
        progress_callback=_progress,
    )
    return {
        "schema_version": 1,
        "command": "run",
        **_validated_run_report(outcome, context),
    }


def _handle_reproduce(
    ns: argparse.Namespace,
    deps: AnalysisCliDependencies,
) -> dict[str, Any]:
    profile = resolve_profile_arguments(ns, ProfileLoader(PROFILE_ROOT))
    settings = LocalizationAnalysisSettings.from_profile(
        profile,
        experiment_root=PROFILE_ROOT.parent,
        graph_workspace=ns.graph_workspace,
    )
    models = _selected(ns.model, settings.models, label="model")
    budgets = _selected(
        ns.localization_budget,
        settings.localization_budgets,
        label="localization budget",
    )
    repetitions = _selected(
        ns.repetition,
        settings.repetitions,
        label="repetition",
    )
    configs = tuple(
        settings.run_config(
            model=model,
            localization_budget=budget,
            repetition=repetition,
        )
        for model in models
        for budget in budgets
        for repetition in repetitions
    )
    if ns.dry_run:
        return {
            "schema_version": 1,
            "command": "reproduce",
            "dry_run": True,
            "runs": [asdict(config) for config in configs],
            "protocol": settings.protocol.to_dict(),
        }

    deps.prepare_store(
        store_root=settings.store_root,
        graph_workspace=settings.graph_workspace,
        data_root=settings.data_root,
        identity_root=settings.identity_root,
        scored_tasks=settings.scored_tasks,
        env_file=settings.env_file,
        parallel=settings.parallel,
        protocol=settings.protocol,
    )
    context = deps.load_context(
        store_root=settings.store_root,
        graph_workspace=settings.graph_workspace,
        data_root=settings.data_root,
        identity_root=settings.identity_root,
        scored_tasks=settings.scored_tasks,
        verify_store_content=False,
        protocol=settings.protocol,
    )
    reports: list[dict[str, Any]] = []
    for config in configs:
        outcome = deps.run_experiment(
            config,
            **_runner_injections(context, settings, deps),
            progress_callback=_progress,
        )
        route = _validated_run_report(outcome, context)
        score = _score_run(
            config.run_root,
            data_root=settings.data_root,
            identity_root=settings.identity_root,
            deps=deps,
            expected_task_count=settings.protocol.scored_task_count,
        )
        reports.append(
            {
                "model": config.model,
                "condition": config.condition,
                "repetition": config.repetition,
                "run_root": str(config.run_root),
                "route": route,
                "score": score,
            }
        )
    return {
        "schema_version": 1,
        "command": "reproduce",
        "dry_run": False,
        "runs": reports,
    }


def _selected(
    value: Any,
    configured: tuple[Any, ...],
    *,
    label: str,
) -> tuple[Any, ...]:
    if value is None:
        return configured
    if value not in configured:
        allowed = ", ".join(str(item) for item in configured)
        raise ValueError(f"{label} must be one of: {allowed}")
    return (value,)


def _validated_run_report(outcome: Any, context: AnalysisContext | Any) -> dict[str, Any]:
    results = tuple(getattr(outcome, "results", ()))
    task_ids = tuple(getattr(result, "task_id", None) for result in results)
    expected_ids = tuple(task.task_id for task in context.tasks)
    statuses = Counter(getattr(result, "status", None) for result in results)
    if (
        len(results) != len(expected_ids)
        or tuple(sorted(task_ids)) != expected_ids
        or set(statuses) - _TERMINAL_STATUSES
    ):
        raise RuntimeError(
            "analysis run must contain one valid terminal result for every configured task"
        )
    return {
        "terminal_count": len(results),
        "executed_count": getattr(outcome, "executed_count", None),
        "resumed_count": getattr(outcome, "resumed_count", None),
        "status_counts": {status: statuses.get(status, 0) for status in sorted(_TERMINAL_STATUSES)},
    }


def _handle_score(ns: argparse.Namespace, deps: AnalysisCliDependencies) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "command": "score",
        **_score_run(
            ns.run_root,
            data_root=ns.data_root,
            identity_root=ns.identity_root,
            deps=deps,
            expected_task_count=PAPER_ANALYSIS_PROTOCOL.scored_task_count,
        ),
    }


def _score_run(
    run_root: Path,
    *,
    data_root: Path,
    identity_root: Path,
    deps: AnalysisCliDependencies,
    expected_task_count: int,
) -> dict[str, Any]:
    outcome = deps.score_run(
        run_root,
        data_root=data_root,
        identity_loader=lambda: load_identity_map(identity_root, data_root=data_root),
        progress_callback=_progress,
    )
    per_task = tuple(getattr(outcome, "per_task", ()))
    summary = getattr(outcome, "summary", None)
    if len(per_task) != expected_task_count or not isinstance(summary, Mapping):
        raise RuntimeError("analysis score must contain one task record per configured task")
    return {
        "task_count": len(per_task),
        "summary": summary,
    }


def _handle_aggregate(ns: argparse.Namespace, deps: AnalysisCliDependencies) -> dict[str, Any]:
    context = deps.load_context(
        **_context_arguments(ns),
        verify_store_content=False,
    )
    labels = deps.load_scoring_labels(
        ns.data_root,
        expected_task_ids=(task.task_id for task in context.tasks),
        select_expected=True,
    )
    report = deps.aggregate_analysis(
        runs_root=ns.runs_root,
        output_root=ns.output_root,
        store=context.store,
        labels=labels,
        identities=context.identities,
        protocol=context.protocol,
    )
    panels = report.get("panels") if isinstance(report, Mapping) else None
    if (
        not isinstance(report, Mapping)
        or report.get("task_count") != context.protocol.scored_task_count
        or not isinstance(panels, Mapping)
    ):
        raise RuntimeError("analysis aggregate must contain the complete configured report")
    return {
        "schema_version": 1,
        "command": "aggregate",
        "ok": True,
        "task_count": context.protocol.scored_task_count,
        "model_count": len(context.protocol.routing_models),
        "condition_count": len(context.protocol.localization_budgets),
        "output_root": str(ns.output_root),
    }


def _runner_injections(
    context: AnalysisContext | Any,
    ns: argparse.Namespace,
    deps: AnalysisCliDependencies,
) -> dict[str, Any]:
    return {
        "preflight_runner": lambda candidate: deps.preflight(
            candidate,
            data_validator=lambda: deps.validate_route_data(
                ns.data_root,
                scored_tasks_path=ns.scored_tasks,
            ),
            identity_loader=lambda: context.identities,
            graph_validator=lambda workspace, identities: _context_graph_report(
                context,
                expected_workspace=ns.graph_workspace,
                workspace=workspace,
                identities=identities,
            ),
        ),
        "method_factory": lambda _method, candidate: LocalizationAnalysisMethod(
            candidate,
            store=context.store,
            tasks=context.tasks,
            source=context.source,
            protocol=context.protocol,
        ),
        "tasks_loader": lambda: context.tasks,
        "identity_loader": lambda: context.identities,
    }


def _context_graph_report(
    context: AnalysisContext | Any,
    *,
    expected_workspace: str | Path,
    workspace: str | Path,
    identities: IdentityMap | Any,
) -> GraphValidationReport | Any:
    expected = Path(expected_workspace).expanduser().absolute()
    actual = Path(workspace).expanduser().absolute()
    if actual != expected:
        raise ValueError("preflight graph workspace differs from the loaded analysis context")
    if identities is not context.identities:
        raise ValueError("preflight identity map differs from the loaded analysis context")
    return context.graph_report


def _config(ns: argparse.Namespace):
    return analysis_run_config(
        model=ns.model,
        localization_budget=ns.localization_budget,
        repetition=ns.repetition,
        graph_workspace=ns.graph_workspace,
        env_file=ns.env_file,
        runs_root=ns.runs_root,
        codex_bin=DEFAULT_CODEX_BIN,
        protocol=PAPER_ANALYSIS_PROTOCOL,
        data_root=ns.data_root,
        identity_root=ns.identity_root,
        scored_tasks=ns.scored_tasks,
    )


def _context_arguments(ns: argparse.Namespace) -> dict[str, Path]:
    return {
        "store_root": ns.store_root,
        "graph_workspace": ns.graph_workspace,
        "data_root": ns.data_root,
        "identity_root": ns.identity_root,
        "scored_tasks": ns.scored_tasks,
    }


def _positive_integer(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _progress(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


def _error(exc: Exception, kind: str, namespace: argparse.Namespace | None) -> None:
    roots = (
        tuple(
            value
            for name in (
                "store_root",
                "graph_workspace",
                "data_root",
                "identity_root",
                "scored_tasks",
                "env_file",
                "runs_root",
                "codex_bin",
                "run_root",
                "output_root",
            )
            if isinstance((value := getattr(namespace, name, None)), Path)
        )
        if namespace is not None
        else ()
    )
    payload = sanitize_json(
        {
            "schema_version": 1,
            "ok": False,
            "command": getattr(namespace, "command", None),
            "error": {
                "kind": kind,
                "class": type(exc).__name__,
                "message": sanitize_text(str(exc) or type(exc).__name__, roots=roots),
            },
        },
        roots=roots,
    )
    write_json(sys.stderr, payload)


__all__ = [
    "AnalysisCliDependencies",
    "AnalysisContext",
    "build_parser",
    "default_dependencies",
    "load_analysis_context",
    "main",
]

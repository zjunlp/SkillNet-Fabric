"""JSON command-line orchestration for SkillRouter experiments."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from skillfabric_experiments.core.cli import (
    CliUsageError,
    JsonArgumentParser,
    add_profile_arguments,
    resolve_profile_arguments,
    write_error,
    write_json,
)
from skillfabric_experiments.core.profiles import ProfileLoader
from skillfabric_experiments.core.settings import ConfigView
from skillfabric_experiments.paths import CONFIG_ROOT, EXPERIMENT_ROOT
from skillfabric_experiments.skillrouter.aggregation import aggregate_runs
from skillfabric_experiments.skillrouter.capabilities import PreflightReport, preflight
from skillfabric_experiments.skillrouter.config import (
    DATA_ROOT,
    IDENTITY_ROOT,
    RunConfig,
)
from skillfabric_experiments.skillrouter.data import (
    load_scored_tasks,
    validate_data,
    validate_route_data,
)
from skillfabric_experiments.skillrouter.graph import validate_graph_workspace
from skillfabric_experiments.skillrouter.identity import load_identity_map, validate_identity
from skillfabric_experiments.skillrouter.methods.base import MethodContext
from skillfabric_experiments.skillrouter.methods.registry import create_method, list_methods
from skillfabric_experiments.skillrouter.models import CapabilityReport, MethodMetadata
from skillfabric_experiments.skillrouter.runner import run_experiment
from skillfabric_experiments.skillrouter.scoring import score_run
from skillfabric_experiments.skillrouter.settings import SkillRouterRunSettings

PROFILE_ROOT = CONFIG_ROOT
_TERMINAL_STATUSES = ("completed_empty", "completed_nonempty", "route_failed")


@dataclass(frozen=True, slots=True)
class CliDependencies:
    validate_data: Callable[..., Any] = validate_data
    validate_route_data: Callable[..., Any] = validate_route_data
    validate_identity: Callable[..., Any] = validate_identity
    load_identity_map: Callable[..., Any] = load_identity_map
    validate_graph_workspace: Callable[..., Any] = validate_graph_workspace
    preflight: Callable[..., Any] = preflight
    run_experiment: Callable[..., Any] = run_experiment
    load_scored_tasks: Callable[..., Any] = load_scored_tasks
    score_run: Callable[..., Any] = score_run
    aggregate_runs: Callable[..., Any] = aggregate_runs
    list_methods: Callable[..., Any] = list_methods
    create_method: Callable[..., Any] = create_method

    def __post_init__(self) -> None:
        for field in fields(self):
            if not callable(getattr(self, field.name)):
                raise ValueError(f"CLI dependency {field.name} must be callable")


def default_dependencies() -> CliDependencies:
    return CliDependencies()


def build_parser() -> argparse.ArgumentParser:
    parser = JsonArgumentParser(prog="skillfabric-skillrouter", allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)

    data_parser = commands.add_parser("validate-data", allow_abbrev=False)
    data_parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    data_parser.set_defaults(handler=_handle_validate_data)

    identity_parser = commands.add_parser("validate-identities", allow_abbrev=False)
    identity_parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    identity_parser.add_argument("--identity-root", type=Path, default=IDENTITY_ROOT)
    identity_parser.set_defaults(handler=_handle_validate_identities)

    graph_parser = commands.add_parser("validate-graph", allow_abbrev=False)
    graph_parser.add_argument("--graph-workspace", required=True, type=Path)
    graph_parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    graph_parser.add_argument("--identity-root", type=Path, default=IDENTITY_ROOT)
    graph_parser.set_defaults(handler=_handle_validate_graph)

    methods_parser = commands.add_parser("list-methods", allow_abbrev=False)
    methods_parser.set_defaults(handler=_handle_list_methods)

    for name, handler in (("preflight", _handle_preflight), ("run", _handle_run)):
        run_parser = commands.add_parser(name, allow_abbrev=False)
        add_profile_arguments(run_parser, defaults=("skillrouter/main",))
        run_parser.add_argument("--graph-workspace", type=Path)
        run_parser.add_argument("--budget", required=True, type=int)
        run_parser.add_argument("--repetition", required=True, type=int)
        run_parser.add_argument("--run-id")
        run_parser.set_defaults(handler=handler)

    reproduce_parser = commands.add_parser("reproduce", allow_abbrev=False)
    add_profile_arguments(reproduce_parser)
    reproduce_parser.add_argument("--graph-workspace", type=Path)
    reproduce_parser.add_argument("--budget", type=int)
    reproduce_parser.add_argument("--repetition", type=int)
    reproduce_parser.add_argument("--run-id")
    reproduce_parser.add_argument("--dry-run", action="store_true")
    reproduce_parser.set_defaults(handler=_handle_reproduce)

    score_parser = commands.add_parser("score", allow_abbrev=False)
    score_parser.add_argument("--run-root", required=True, type=Path)
    score_parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    score_parser.add_argument("--identity-root", type=Path, default=IDENTITY_ROOT)
    score_parser.set_defaults(handler=_handle_score)

    aggregate_parser = commands.add_parser("aggregate", allow_abbrev=False)
    aggregate_parser.add_argument("--budget-root", required=True, type=Path)
    aggregate_parser.add_argument("--output", type=Path)
    aggregate_parser.set_defaults(handler=_handle_aggregate)
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    dependencies: CliDependencies | None = None,
) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    namespace: argparse.Namespace | None = None
    try:
        namespace = build_parser().parse_args(arguments)
        operations = default_dependencies() if dependencies is None else dependencies
        if not isinstance(operations, CliDependencies):
            raise ValueError("dependencies must be a CliDependencies instance")
        payload, exit_code = namespace.handler(namespace, operations)
        write_json(sys.stdout, payload)
        return exit_code
    except CliUsageError as error:
        write_error(
            sys.stderr,
            error,
            kind="usage",
            command=_command(namespace, arguments),
            roots=_roots(namespace),
        )
        return 2
    except Exception as error:  # noqa: BLE001 - process boundary.
        write_error(
            sys.stderr,
            error,
            kind="failure",
            command=_command(namespace, arguments),
            roots=_roots(namespace),
        )
        return 2


def _settings(namespace: argparse.Namespace) -> SkillRouterRunSettings:
    profile = resolve_profile_arguments(namespace, ProfileLoader(PROFILE_ROOT))
    return _settings_from_profile(
        profile,
        graph_workspace=namespace.graph_workspace,
        budget=namespace.budget,
        repetition=namespace.repetition,
        run_id=namespace.run_id,
    )


def _settings_from_profile(
    profile: Mapping[str, Any],
    *,
    graph_workspace: Path | None,
    budget: int,
    repetition: int,
    run_id: str | None = None,
) -> SkillRouterRunSettings:
    return SkillRouterRunSettings.from_profile(
        profile,
        experiment_root=EXPERIMENT_ROOT,
        graph_workspace=graph_workspace,
        budget=budget,
        repetition=repetition,
        run_id=run_id,
    )


def _handle_validate_data(
    namespace: argparse.Namespace,
    dependencies: CliDependencies,
) -> tuple[dict[str, Any], int]:
    return _report("validate-data", dependencies.validate_data(namespace.data_root)), 0


def _handle_validate_identities(
    namespace: argparse.Namespace,
    dependencies: CliDependencies,
) -> tuple[dict[str, Any], int]:
    result = dependencies.validate_identity(
        namespace.identity_root,
        data_root=namespace.data_root,
    )
    return _report("validate-identities", result), 0


def _handle_validate_graph(
    namespace: argparse.Namespace,
    dependencies: CliDependencies,
) -> tuple[dict[str, Any], int]:
    identities = dependencies.load_identity_map(
        namespace.identity_root,
        data_root=namespace.data_root,
    )
    result = dependencies.validate_graph_workspace(namespace.graph_workspace, identities)
    return _report("validate-graph", result), 0


def _handle_list_methods(
    _namespace: argparse.Namespace,
    dependencies: CliDependencies,
) -> tuple[dict[str, Any], int]:
    return {"schema_version": 1, "methods": dependencies.list_methods()}, 0


def _handle_preflight(
    namespace: argparse.Namespace,
    dependencies: CliDependencies,
) -> tuple[dict[str, Any], int]:
    config = _settings(namespace).to_run_config()
    report = _preflight(config, dependencies)
    if not isinstance(report, PreflightReport):
        raise ValueError("preflight must return PreflightReport")
    if report.ready:
        method = dependencies.create_method(config.method, config)
        metadata = method.metadata()
        if not isinstance(metadata, MethodMetadata):
            raise ValueError("method metadata is invalid")
        capability = method.preflight(MethodContext(config=config, preflight_report=report))
        if not isinstance(capability, CapabilityReport):
            raise ValueError("method preflight is invalid")
        if not capability.capable:
            report = PreflightReport(
                data_report=report.data_report,
                identity_report=report.identity_report,
                graph_report=report.graph_report,
                capability=capability,
            )
    return report.to_dict(), 0 if report.ready else 2


def _handle_run(
    namespace: argparse.Namespace,
    dependencies: CliDependencies,
) -> tuple[dict[str, Any], int]:
    settings = _settings(namespace)
    return _execute_run(settings, dependencies), 0


def _execute_run(
    settings: SkillRouterRunSettings,
    dependencies: CliDependencies,
) -> dict[str, Any]:
    config = settings.to_run_config()
    outcome = dependencies.run_experiment(
        config,
        preflight_runner=lambda candidate: _preflight(candidate, dependencies),
        tasks_loader=lambda: dependencies.load_scored_tasks(
            config.data_root,
            scored_tasks_path=config.scored_tasks,
        ),
        identity_loader=lambda: dependencies.load_identity_map(
            config.identity_root,
            data_root=config.data_root,
        ),
        progress_callback=_progress,
    )
    results = tuple(outcome.results)
    if len(results) != settings.scored_task_count:
        raise RuntimeError(
            f"route run produced {len(results)} tasks; expected {settings.scored_task_count}"
        )
    counts = Counter(result.status for result in results)
    if set(counts) - set(_TERMINAL_STATUSES):
        raise RuntimeError("route run contains an invalid terminal status")
    return {
        "schema_version": 1,
        "phase": "route",
        "method": config.method,
        "budget": config.budget,
        "repetition": config.repetition,
        "terminal_count": len(results),
        "executed_count": outcome.executed_count,
        "resumed_count": outcome.resumed_count,
        "status_counts": {status: counts.get(status, 0) for status in _TERMINAL_STATUSES},
    }


def _handle_reproduce(
    namespace: argparse.Namespace,
    dependencies: CliDependencies,
) -> tuple[dict[str, Any], int]:
    profile = resolve_profile_arguments(namespace, ProfileLoader(PROFILE_ROOT))
    run = ConfigView(profile).section("run")
    configured_budgets = run.integer_list("budgets", minimum=1)
    configured_repetitions = run.integer_list("repetitions", minimum=1)
    budgets = _selected_values(namespace.budget, configured_budgets, label="budget")
    repetitions = _selected_values(
        namespace.repetition,
        configured_repetitions,
        label="repetition",
    )
    if namespace.run_id is not None and len(repetitions) != 1:
        raise ValueError("--run-id requires selecting exactly one repetition")
    settings = tuple(
        _settings_from_profile(
            profile,
            graph_workspace=namespace.graph_workspace,
            budget=budget,
            repetition=repetition,
            run_id=namespace.run_id,
        )
        for budget in budgets
        for repetition in repetitions
    )
    if namespace.dry_run:
        return {
            "schema_version": 1,
            "command": "reproduce",
            "dry_run": True,
            "runs": [asdict(item) for item in settings],
        }, 0

    run_reports: list[dict[str, Any]] = []
    for item in settings:
        route = _execute_run(item, dependencies)
        score = _score_settings(item, dependencies)
        run_reports.append(
            {
                "budget": item.budget,
                "repetition": item.repetition,
                "run_root": str(item.run_root),
                "route": route,
                "score": score,
            }
        )

    aggregate_reports: list[dict[str, Any]] = []
    if namespace.repetition is None:
        for budget in budgets:
            representative = next(item for item in settings if item.budget == budget)
            budget_root = representative.run_root.parent
            output = budget_root / "aggregate.json"
            result = dependencies.aggregate_runs(
                budget_root,
                output,
                run_roots=tuple(item.run_root for item in settings if item.budget == budget),
            )
            if not isinstance(result, Mapping):
                raise ValueError("aggregate_runs must return a mapping")
            aggregate_reports.append(
                {
                    "budget": budget,
                    "budget_root": str(budget_root),
                    "output": str(output),
                    "report": dict(result),
                }
            )
    return {
        "schema_version": 1,
        "command": "reproduce",
        "dry_run": False,
        "runs": run_reports,
        "aggregates": aggregate_reports,
    }, 0


def _selected_values(
    selected: int | None,
    configured: tuple[int, ...],
    *,
    label: str,
) -> tuple[int, ...]:
    if selected is None:
        return configured
    if selected not in configured:
        allowed = ", ".join(str(value) for value in configured)
        raise ValueError(f"{label} must be one of: {allowed}")
    return (selected,)


def _preflight(config: RunConfig, dependencies: CliDependencies) -> Any:
    return dependencies.preflight(
        config,
        data_validator=lambda: dependencies.validate_route_data(
            config.data_root,
            scored_tasks_path=config.scored_tasks,
        ),
        identity_loader=lambda: dependencies.load_identity_map(
            config.identity_root,
            data_root=config.data_root,
        ),
        graph_validator=dependencies.validate_graph_workspace,
    )


def _handle_score(
    namespace: argparse.Namespace,
    dependencies: CliDependencies,
) -> tuple[dict[str, Any], int]:
    return _score_run(
        namespace.run_root,
        data_root=namespace.data_root,
        identity_root=namespace.identity_root,
        dependencies=dependencies,
    ), 0


def _score_run(
    run_root: Path,
    *,
    data_root: Path,
    identity_root: Path,
    dependencies: CliDependencies,
) -> dict[str, Any]:
    outcome = dependencies.score_run(
        run_root,
        data_root=data_root,
        identity_loader=lambda: dependencies.load_identity_map(
            identity_root,
            data_root=data_root,
        ),
        progress_callback=_progress,
    )
    return {
        "schema_version": 1,
        "phase": "score",
        "task_count": len(outcome.per_task),
        "summary": dict(outcome.summary),
    }


def _score_settings(
    settings: SkillRouterRunSettings,
    dependencies: CliDependencies,
) -> dict[str, Any]:
    return _score_run(
        settings.run_root,
        data_root=settings.data_root,
        identity_root=settings.identity_root,
        dependencies=dependencies,
    )


def _handle_aggregate(
    namespace: argparse.Namespace,
    dependencies: CliDependencies,
) -> tuple[dict[str, Any], int]:
    result = dependencies.aggregate_runs(namespace.budget_root, namespace.output)
    if not isinstance(result, Mapping):
        raise ValueError("aggregate_runs must return a mapping")
    return dict(result), 0


def _report(command: str, value: Any) -> dict[str, Any]:
    to_dict = getattr(value, "to_dict", None)
    if not callable(to_dict):
        raise ValueError(f"{command} must return a report")
    return {
        "schema_version": 1,
        "command": command,
        "ok": True,
        "report": to_dict(),
    }


def _progress(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


def _command(namespace: argparse.Namespace | None, arguments: list[str]) -> str | None:
    if namespace is not None and isinstance(getattr(namespace, "command", None), str):
        return namespace.command
    return arguments[0] if arguments and not arguments[0].startswith("-") else None


def _roots(namespace: argparse.Namespace | None) -> tuple[Path, ...]:
    if namespace is None:
        return ()
    names = (
        "data_root",
        "identity_root",
        "graph_workspace",
        "run_root",
        "budget_root",
        "output",
    )
    return tuple(
        value for name in names if isinstance((value := getattr(namespace, name, None)), Path)
    )


__all__ = ["CliDependencies", "build_parser", "default_dependencies", "main"]

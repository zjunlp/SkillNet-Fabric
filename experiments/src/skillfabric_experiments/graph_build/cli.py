"""JSON-only CLI for experiment-owned dual-graph construction."""

from __future__ import annotations

import argparse
import math
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

from skillfabric.runtime.llm import llm_usage_context

from skillfabric_experiments.core.artifacts import atomic_write_json, read_json_object
from skillfabric_experiments.core.cli import (
    add_profile_arguments,
    resolve_profile_arguments,
    write_json,
)
from skillfabric_experiments.core.profiles import ProfileLoader
from skillfabric_experiments.graph_build.agentskillos import load_agentskillos_corpus
from skillfabric_experiments.graph_build.cache import ensure_cache_snapshot
from skillfabric_experiments.graph_build.corpus import prepare_corpora, validate_prepared_corpus
from skillfabric_experiments.graph_build.large_scale.quality import (
    TerraBlindRelationJudge,
    evaluate_quality_replay,
    run_blind_relation_review,
)
from skillfabric_experiments.graph_build.large_scale.resources import validate_formal_server_profile
from skillfabric_experiments.graph_build.models import (
    DEFAULT_RUNTIME_TUNING,
    FORMAL_BUILD_PROTOCOL,
    FORMAL_GRAPH_DEFINITIONS,
    BuildRuntimeTuning,
    GraphKind,
)
from skillfabric_experiments.graph_build.runner import (
    BuildConfig,
    run_build,
    validate_published_workspace,
)
from skillfabric_experiments.graph_build.settings import GraphBuildSettings
from skillfabric_experiments.paths import (
    CONFIG_ROOT,
    DATA_ROOT,
    DEFAULT_ENV_FILE,
    EXPERIMENT_ROOT,
    OUTPUT_ROOT,
)

DEFAULT_CORPUS_ROOT = DATA_ROOT
DEFAULT_GRAPHBUILD_ROOT = OUTPUT_ROOT / "graph_build"
DEFAULT_MANIFEST_ROOT = DEFAULT_GRAPHBUILD_ROOT / "manifests"
DEFAULT_GRAPH_ROOT = OUTPUT_ROOT / "graphs"
DEFAULT_WORK_ROOT = DEFAULT_GRAPHBUILD_ROOT / "work"
DEFAULT_SNAPSHOT_ROOT = DEFAULT_GRAPH_ROOT / "cache_snapshots"
PROFILE_ROOT = CONFIG_ROOT
_SECRET_ASSIGNMENT = re.compile(
    r"(?i)\b([A-Z0-9_]*(?:API_KEY|AUTH_TOKEN|TOKEN))\s*[:=]\s*([^\s,;]+)"
)
_OPENAI_TOKEN = re.compile(r"\bsk-[A-Za-z0-9._-]{8,}\b")
_BEARER = re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/-]+")


class CliUsageError(ValueError):
    """An argparse error rendered as JSON instead of process help text."""


class _JsonArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise CliUsageError(message)


@dataclass(frozen=True, slots=True)
class CliDependencies:
    prepare_corpora: Callable[..., Any] = prepare_corpora
    validate_prepared_corpus: Callable[..., Any] = validate_prepared_corpus
    run_build: Callable[..., Any] = run_build
    ensure_cache_snapshot: Callable[..., Any] = ensure_cache_snapshot
    validate_published_workspace: Callable[..., Any] = validate_published_workspace
    evaluate_quality_replay: Callable[..., Any] = evaluate_quality_replay
    terra_judge_factory: Callable[..., Any] = TerraBlindRelationJudge.from_env
    run_blind_relation_review: Callable[..., Any] = run_blind_relation_review
    load_agentskillos_corpus: Callable[..., Any] = load_agentskillos_corpus
    validate_formal_resources: Callable[..., Any] = validate_formal_server_profile

    def __post_init__(self) -> None:
        for field in fields(self):
            if not callable(getattr(self, field.name)):
                raise ValueError(f"CLI dependency {field.name} must be callable")


def default_dependencies() -> CliDependencies:
    return CliDependencies()


def build_parser() -> argparse.ArgumentParser:
    parser = _JsonArgumentParser(prog="skillfabric-graph-build", allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare-corpora", allow_abbrev=False)
    _add_corpus_roots(prepare)
    prepare.set_defaults(handler=_handle_prepare_corpora)

    validate_corpus = commands.add_parser("validate-corpus", allow_abbrev=False)
    _add_corpus_roots(validate_corpus)
    validate_corpus.add_argument("--graph", choices=("all", *GraphKind), default="all")
    validate_corpus.set_defaults(handler=_handle_validate_corpus)

    build = commands.add_parser("build", allow_abbrev=False)
    _add_graph_identity(build)
    _add_corpus_roots(build)
    build.add_argument("--graph-root", type=Path, default=DEFAULT_GRAPH_ROOT)
    build.add_argument("--work-root", type=Path, default=DEFAULT_WORK_ROOT)
    build.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    build.add_argument("--cache-snapshot", type=Path)
    build.add_argument("--parent-build-id")
    build.add_argument("--resume", action="store_true")
    _add_runtime_tuning(build)
    build.set_defaults(handler=_handle_build)

    reproduce = commands.add_parser("reproduce", allow_abbrev=False)
    add_profile_arguments(reproduce, defaults=("graph_build/base",))
    reproduce.add_argument("--build-id", required=True)
    reproduce.add_argument("--parent-build-id")
    reproduce.add_argument("--cache-snapshot", type=Path)
    reproduce.add_argument("--resume", action="store_true")
    reproduce.add_argument("--rebuild", action="store_true")
    reproduce.add_argument("--dry-run", action="store_true")
    reproduce.set_defaults(handler=_handle_reproduce)

    snapshot = commands.add_parser("snapshot-cache", allow_abbrev=False)
    snapshot.add_argument("--build-id", required=True)
    snapshot.add_argument("--source-workspace", type=Path)
    snapshot.add_argument("--output", type=Path)
    snapshot.add_argument("--graph-root", type=Path, default=DEFAULT_GRAPH_ROOT)
    snapshot.add_argument("--snapshot-root", type=Path, default=DEFAULT_SNAPSHOT_ROOT)
    _add_corpus_roots(snapshot)
    snapshot.set_defaults(handler=_handle_snapshot_cache)

    validate_workspace = commands.add_parser("validate-workspace", allow_abbrev=False)
    _add_graph_identity(validate_workspace)
    _add_corpus_roots(validate_workspace)
    validate_workspace.add_argument("--workspace", type=Path)
    validate_workspace.add_argument("--graph-root", type=Path, default=DEFAULT_GRAPH_ROOT)
    validate_workspace.set_defaults(handler=_handle_validate_workspace)

    validate_resources = commands.add_parser("validate-resources", allow_abbrev=False)
    validate_resources.add_argument("--workspace-root", type=Path, default=DEFAULT_WORK_ROOT)
    validate_resources.set_defaults(handler=_handle_validate_resources)

    quality = commands.add_parser("quality-replay", allow_abbrev=False)
    quality.add_argument("--baseline-workspace", type=Path, required=True)
    quality.add_argument("--candidate-workspace", type=Path, required=True)
    quality.add_argument(
        "--expected-pair-count",
        type=_positive_int_argument,
        required=True,
    )
    quality.add_argument("--output", type=Path, required=True)
    quality.set_defaults(handler=_handle_quality_replay)

    blind = commands.add_parser("blind-review", allow_abbrev=False)
    blind.add_argument("--quality-report", type=Path, required=True)
    blind.add_argument("--baseline-workspace", type=Path, required=True)
    blind.add_argument("--candidate-workspace", type=Path, required=True)
    blind.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    blind.add_argument("--output", type=Path, required=True)
    blind.set_defaults(handler=_handle_blind_review)

    agentskillos = commands.add_parser("build-agentskillos", allow_abbrev=False)
    agentskillos.add_argument("--tier", choices=("seeds", "500", "1k"), required=True)
    agentskillos.add_argument("--skill-root", type=Path, required=True)
    agentskillos.add_argument("--build-id", required=True)
    agentskillos.add_argument("--graph-root", type=Path, required=True)
    agentskillos.add_argument("--work-root", type=Path, required=True)
    agentskillos.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    agentskillos.add_argument("--resume", action="store_true")
    agentskillos.add_argument("--rebuild", action="store_true")
    _add_runtime_tuning(agentskillos)
    agentskillos.set_defaults(handler=_handle_build_agentskillos)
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
        active = default_dependencies() if dependencies is None else dependencies
        if not isinstance(active, CliDependencies):
            raise ValueError("dependencies must be a CliDependencies instance")
        payload = namespace.handler(namespace, active)
        write_json(sys.stdout, payload)
        return 0
    except CliUsageError as exc:
        _write_error(exc, "usage", namespace, arguments)
        return 2
    except Exception as exc:  # noqa: BLE001 - traceback-free CLI boundary.
        _write_error(exc, "failure", namespace, arguments)
        return 2


def _add_corpus_roots(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--corpus-root", type=Path, default=DEFAULT_CORPUS_ROOT)
    parser.add_argument("--manifest-root", type=Path, default=DEFAULT_MANIFEST_ROOT)


def _add_graph_identity(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--graph", type=GraphKind, choices=tuple(GraphKind), required=True)
    parser.add_argument("--build-id", required=True)


def _add_runtime_tuning(parser: argparse.ArgumentParser) -> None:
    defaults = DEFAULT_RUNTIME_TUNING
    parser.add_argument(
        "--embedding-batch-size",
        type=_positive_int_argument,
        default=defaults.embedding_batch_size,
    )
    parser.add_argument(
        "--embedding-concurrency",
        type=_positive_int_argument,
        default=defaults.embedding_concurrency,
    )
    parser.add_argument(
        "--embedding-timeout-seconds",
        type=_positive_float_argument,
        default=defaults.embedding_timeout_seconds,
    )
    parser.add_argument(
        "--embedding-max-retries",
        type=_nonnegative_int_argument,
        default=defaults.embedding_max_retries,
    )
    parser.add_argument(
        "--contract-llm-concurrency",
        type=_positive_int_argument,
        default=defaults.contract_llm_concurrency,
    )
    parser.add_argument(
        "--relation-llm-concurrency",
        type=_positive_int_argument,
        default=defaults.relation_llm_concurrency,
    )
    parser.add_argument(
        "--cycle-llm-concurrency",
        type=_positive_int_argument,
        default=defaults.cycle_llm_concurrency,
    )
    parser.add_argument(
        "--llm-timeout-seconds",
        type=_positive_float_argument,
        default=defaults.llm_timeout_seconds,
    )
    parser.add_argument(
        "--llm-max-retries",
        type=_nonnegative_int_argument,
        default=defaults.llm_max_retries,
    )
    parser.add_argument(
        "--llm-retry-backoff-seconds",
        type=_nonnegative_float_argument,
        default=defaults.llm_retry_backoff_seconds,
    )
    parser.add_argument(
        "--llm-rate-limit-per-minute",
        type=_nonnegative_float_argument,
        default=defaults.llm_rate_limit_per_minute,
    )
    parser.add_argument(
        "--llm-progress-every",
        type=_positive_int_argument,
        default=defaults.llm_progress_every,
    )
    parser.add_argument(
        "--llm-checkpoint-interval",
        type=_positive_int_argument,
        default=defaults.llm_checkpoint_interval,
    )
    parser.add_argument(
        "--llm-circuit-breaker-threshold",
        type=_positive_int_argument,
        default=defaults.llm_circuit_breaker_threshold,
    )
    parser.add_argument(
        "--faiss-threads",
        type=_positive_int_argument,
        default=defaults.faiss_threads,
    )
    parser.add_argument(
        "--faiss-query-batch-rows",
        type=_positive_int_argument,
        default=defaults.faiss_query_batch_rows,
    )
    parser.add_argument(
        "--bm25-workers",
        type=_positive_int_argument,
        default=defaults.bm25_workers,
    )
    parser.add_argument(
        "--resource-min-available-memory-gib",
        type=_positive_float_argument,
        default=defaults.resource_min_available_memory_gib,
    )


def _positive_int_argument(value: str) -> int:
    parsed = _integer_argument(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _nonnegative_int_argument(value: str) -> int:
    parsed = _integer_argument(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return parsed


def _integer_argument(value: str) -> int:
    try:
        return int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc


def _positive_float_argument(value: str) -> float:
    parsed = _finite_float_argument(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive finite number")
    return parsed


def _nonnegative_float_argument(value: str) -> float:
    parsed = _finite_float_argument(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be a non-negative finite number")
    return parsed


def _finite_float_argument(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a finite number") from exc
    if not math.isfinite(parsed):
        raise argparse.ArgumentTypeError("must be a finite number")
    return parsed


def _handle_prepare_corpora(
    namespace: argparse.Namespace,
    dependencies: CliDependencies,
) -> dict[str, Any]:
    reused = namespace.manifest_root.exists() or namespace.manifest_root.is_symlink()
    if reused:
        prepared = _validate_graphs(namespace, dependencies, tuple(GraphKind))
    else:
        prepared = dependencies.prepare_corpora(namespace.corpus_root, namespace.manifest_root)
    return {
        "schema_version": 1,
        "command": "prepare-corpora",
        "reused": reused,
        "graphs": _prepared_graphs(prepared),
    }


def _handle_validate_corpus(
    namespace: argparse.Namespace,
    dependencies: CliDependencies,
) -> dict[str, Any]:
    graphs = tuple(GraphKind) if namespace.graph == "all" else (GraphKind(namespace.graph),)
    prepared = _validate_graphs(namespace, dependencies, graphs)
    return {
        "schema_version": 1,
        "command": "validate-corpus",
        "graphs": _prepared_graphs(prepared),
    }


def _handle_build(namespace: argparse.Namespace, dependencies: CliDependencies) -> dict[str, Any]:
    graph = GraphKind(namespace.graph)
    config = BuildConfig(
        graph=graph,
        build_id=namespace.build_id,
        corpus_root=namespace.corpus_root,
        manifest_root=namespace.manifest_root / graph.value,
        graph_root=namespace.graph_root,
        work_root=namespace.work_root,
        env_file=namespace.env_file,
        cache_snapshot=namespace.cache_snapshot,
        parent_build_id=namespace.parent_build_id,
        resume=namespace.resume,
    )
    runtime_tuning = _runtime_tuning_from_namespace(namespace)
    result = dependencies.run_build(
        config,
        definition=FORMAL_GRAPH_DEFINITIONS[graph],
        runtime_tuning=runtime_tuning,
    )
    return {
        "schema_version": 1,
        "command": "build",
        "graph": graph.value,
        "build_id": result.build_id,
        "workspace": str(result.workspace),
        "reused": result.reused,
        "skill_count": result.summary.get("skill_count"),
        "runtime_tuning": result.summary.get("runtime_tuning"),
        "requested_runtime_tuning": runtime_tuning.to_dict(),
    }


def _handle_reproduce(
    namespace: argparse.Namespace,
    dependencies: CliDependencies,
) -> dict[str, Any]:
    profile = resolve_profile_arguments(namespace, ProfileLoader(PROFILE_ROOT))
    settings = GraphBuildSettings.from_profile(
        profile,
        experiment_root=EXPERIMENT_ROOT,
        build_id=namespace.build_id,
        parent_build_id=namespace.parent_build_id,
        cache_snapshot=namespace.cache_snapshot,
        resume=namespace.resume,
        rebuild=namespace.rebuild,
    )
    graph = GraphKind(settings.graph)
    definition = FORMAL_GRAPH_DEFINITIONS[graph]
    protocol = _protocol_from_settings(settings)
    runtime_tuning = _runtime_tuning_from_settings(settings)
    if namespace.dry_run:
        return {
            "schema_version": 1,
            "command": "reproduce",
            "dry_run": True,
            "graph": graph.value,
            "build_id": settings.build_id,
            "configuration": asdict(settings),
            "protocol": protocol.to_dict(),
            "runtime_tuning": runtime_tuning.to_dict(),
        }

    if settings.manifest_root.exists() or settings.manifest_root.is_symlink():
        dependencies.validate_prepared_corpus(
            settings.corpus_root,
            settings.manifest_root / graph.value,
            definition=definition,
        )
    else:
        dependencies.prepare_corpora(settings.corpus_root, settings.manifest_root)

    if graph is GraphKind.G_SB:
        assert settings.parent_build_id is not None
        assert settings.cache_snapshot is not None
        parent_definition = FORMAL_GRAPH_DEFINITIONS[GraphKind.G_SR]
        parent_workspace = settings.graph_root / GraphKind.G_SR.value
        dependencies.validate_published_workspace(
            parent_workspace,
            graph=GraphKind.G_SR,
            build_id=settings.parent_build_id,
            corpus_root=settings.corpus_root,
            manifest_root=settings.manifest_root / GraphKind.G_SR.value,
            definition=parent_definition,
            protocol=protocol,
        )
        dependencies.ensure_cache_snapshot(
            parent_workspace,
            settings.cache_snapshot,
            expected_build_id=settings.parent_build_id,
            protocol=protocol,
        )

    config = BuildConfig(
        graph=graph,
        build_id=settings.build_id,
        corpus_root=settings.corpus_root,
        manifest_root=settings.manifest_root / graph.value,
        graph_root=settings.graph_root,
        work_root=settings.work_root,
        env_file=settings.env_file,
        cache_snapshot=settings.cache_snapshot,
        parent_build_id=settings.parent_build_id,
        resume=settings.resume,
        rebuild=settings.rebuild,
    )
    result = dependencies.run_build(
        config,
        definition=definition,
        protocol=protocol,
        runtime_tuning=runtime_tuning,
    )

    snapshot_payload: dict[str, Any] | None = None
    if settings.publish_cache_snapshot:
        snapshot = dependencies.ensure_cache_snapshot(
            result.workspace,
            settings.snapshot_root / graph.value / settings.build_id,
            expected_build_id=settings.build_id,
            protocol=protocol,
        )
        snapshot_payload = {
            "created": not snapshot.reused,
            "path": str(settings.snapshot_root / graph.value / settings.build_id),
            "sha256": snapshot.snapshot.snapshot_sha256,
        }
    return {
        "schema_version": 1,
        "command": "reproduce",
        "graph": graph.value,
        "build_id": result.build_id,
        "workspace": str(result.workspace),
        "reused": result.reused,
        "skill_count": result.summary.get("skill_count"),
        "runtime_tuning": runtime_tuning.to_dict(),
        "snapshot": snapshot_payload,
    }


def _protocol_from_settings(settings: GraphBuildSettings) -> Any:
    return replace(
        FORMAL_BUILD_PROTOCOL,
        builder_model=settings.builder_model,
        provider_model=settings.provider_model,
        reasoning_effort=settings.reasoning_effort,
        embedding_model=settings.embedding_model,
        embedding_dimension=settings.embedding_dimension,
        candidate_top_k=settings.candidate_top_k,
        relation_max_pairs=settings.relation_max_pairs,
        relation_max_prompt_tokens=settings.relation_max_prompt_tokens,
    )


def _runtime_tuning_from_settings(settings: GraphBuildSettings) -> BuildRuntimeTuning:
    return BuildRuntimeTuning(
        embedding_batch_size=settings.embedding_batch_size,
        embedding_concurrency=settings.embedding_concurrency,
        embedding_timeout_seconds=settings.embedding_timeout_seconds,
        embedding_max_retries=settings.embedding_max_retries,
        contract_llm_concurrency=settings.contract_llm_concurrency,
        relation_llm_concurrency=settings.relation_llm_concurrency,
        cycle_llm_concurrency=settings.cycle_llm_concurrency,
        llm_timeout_seconds=settings.llm_timeout_seconds,
        llm_max_retries=settings.llm_max_retries,
        llm_retry_backoff_seconds=settings.llm_retry_backoff_seconds,
        llm_rate_limit_per_minute=settings.llm_rate_limit_per_minute,
        llm_progress_every=settings.llm_progress_every,
        llm_checkpoint_interval=settings.llm_checkpoint_interval,
        llm_circuit_breaker_threshold=settings.llm_circuit_breaker_threshold,
        faiss_threads=settings.faiss_threads,
        faiss_query_batch_rows=settings.faiss_query_batch_rows,
        bm25_workers=settings.bm25_workers,
        resource_min_available_memory_gib=settings.resource_min_available_memory_gib,
    )


def _runtime_tuning_from_namespace(namespace: argparse.Namespace) -> BuildRuntimeTuning:
    try:
        return BuildRuntimeTuning(
            embedding_batch_size=namespace.embedding_batch_size,
            embedding_concurrency=namespace.embedding_concurrency,
            embedding_timeout_seconds=namespace.embedding_timeout_seconds,
            embedding_max_retries=namespace.embedding_max_retries,
            contract_llm_concurrency=namespace.contract_llm_concurrency,
            relation_llm_concurrency=namespace.relation_llm_concurrency,
            cycle_llm_concurrency=namespace.cycle_llm_concurrency,
            llm_timeout_seconds=namespace.llm_timeout_seconds,
            llm_max_retries=namespace.llm_max_retries,
            llm_retry_backoff_seconds=namespace.llm_retry_backoff_seconds,
            llm_rate_limit_per_minute=namespace.llm_rate_limit_per_minute,
            llm_progress_every=namespace.llm_progress_every,
            llm_checkpoint_interval=namespace.llm_checkpoint_interval,
            llm_circuit_breaker_threshold=namespace.llm_circuit_breaker_threshold,
            faiss_threads=namespace.faiss_threads,
            faiss_query_batch_rows=namespace.faiss_query_batch_rows,
            bm25_workers=namespace.bm25_workers,
            resource_min_available_memory_gib=namespace.resource_min_available_memory_gib,
        )
    except ValueError as exc:
        raise CliUsageError(str(exc)) from exc


def _handle_snapshot_cache(
    namespace: argparse.Namespace,
    dependencies: CliDependencies,
) -> dict[str, Any]:
    source = namespace.source_workspace or namespace.graph_root / GraphKind.G_SR.value
    output = namespace.output or (
        namespace.snapshot_root / GraphKind.G_SR.value / namespace.build_id
    )
    dependencies.validate_published_workspace(
        source,
        graph=GraphKind.G_SR,
        build_id=namespace.build_id,
        corpus_root=namespace.corpus_root,
        manifest_root=namespace.manifest_root / GraphKind.G_SR.value,
        definition=FORMAL_GRAPH_DEFINITIONS[GraphKind.G_SR],
    )
    result = dependencies.ensure_cache_snapshot(
        source,
        output,
        expected_build_id=namespace.build_id,
        protocol=FORMAL_BUILD_PROTOCOL,
    )
    return {
        "schema_version": 1,
        "command": "snapshot-cache",
        "build_id": result.snapshot.source_build_id,
        "snapshot": str(output),
        "snapshot_sha256": result.snapshot.snapshot_sha256,
        "file_count": len(result.snapshot.files),
        "reused": result.reused,
    }


def _handle_validate_workspace(
    namespace: argparse.Namespace,
    dependencies: CliDependencies,
) -> dict[str, Any]:
    graph = GraphKind(namespace.graph)
    workspace = namespace.workspace or namespace.graph_root / graph.value
    report = dependencies.validate_published_workspace(
        workspace,
        graph=graph,
        build_id=namespace.build_id,
        corpus_root=namespace.corpus_root,
        manifest_root=namespace.manifest_root / graph.value,
        definition=FORMAL_GRAPH_DEFINITIONS[graph],
    )
    return {
        "schema_version": 1,
        "command": "validate-workspace",
        "graph": graph.value,
        "build_id": namespace.build_id,
        "report": report,
    }


def _handle_validate_resources(
    namespace: argparse.Namespace,
    dependencies: CliDependencies,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "command": "validate-resources",
        "report": dependencies.validate_formal_resources(namespace.workspace_root),
    }


def _handle_quality_replay(
    namespace: argparse.Namespace,
    dependencies: CliDependencies,
) -> dict[str, Any]:
    report = dependencies.evaluate_quality_replay(
        namespace.baseline_workspace,
        namespace.candidate_workspace,
        expected_pair_count=namespace.expected_pair_count,
    )
    _write_new_report(namespace.output, report)
    return {
        "schema_version": 1,
        "command": "quality-replay",
        "output": str(namespace.output),
        "passed": report.get("offline_gate", {}).get("passed") is True,
        "disagreement_count": report.get("relation_quality", {}).get("disagreement_count"),
    }


def _handle_blind_review(
    namespace: argparse.Namespace,
    dependencies: CliDependencies,
) -> dict[str, Any]:
    quality_report = read_json_object(namespace.quality_report, label="quality replay report")
    judge = dependencies.terra_judge_factory(namespace.env_file)
    usage_path = namespace.output.with_suffix(".usage.jsonl")
    with llm_usage_context(
        log_path=usage_path,
        metadata={"operation": "large_scale_quality_blind_review"},
    ):
        report = dependencies.run_blind_relation_review(
            quality_report,
            namespace.baseline_workspace,
            namespace.candidate_workspace,
            judge=judge,
        )
    _write_new_report(namespace.output, report)
    return {
        "schema_version": 1,
        "command": "blind-review",
        "output": str(namespace.output),
        "usage": str(usage_path),
        "passed": report.get("summary", {}).get("passed") is True,
    }


def _handle_build_agentskillos(
    namespace: argparse.Namespace,
    dependencies: CliDependencies,
) -> dict[str, Any]:
    corpus = dependencies.load_agentskillos_corpus(namespace.tier, namespace.skill_root)
    config = BuildConfig(
        graph=GraphKind.G_SR,
        build_id=namespace.build_id,
        corpus_root=corpus.skill_root,
        manifest_root=corpus.skill_root,
        graph_root=namespace.graph_root,
        work_root=namespace.work_root,
        env_file=namespace.env_file,
        resume=namespace.resume,
        rebuild=namespace.rebuild,
    )
    runtime_tuning = _runtime_tuning_from_namespace(namespace)
    result = dependencies.run_build(
        config,
        definition=corpus.definition,
        runtime_tuning=runtime_tuning,
        formal_validator=_agentskillos_validator,
        prepared_corpus=corpus.prepared,
        skill_nodes=corpus.skills,
    )
    return {
        "schema_version": 1,
        "command": "build-agentskillos",
        "tier": namespace.tier,
        "build_id": result.build_id,
        "workspace": str(result.workspace),
        "reused": result.reused,
        "skill_count": result.summary.get("skill_count"),
        "runtime_tuning": result.summary.get("runtime_tuning"),
    }


def _agentskillos_validator(
    _workspace: Path,
    _config: Any,
    prepared: Any,
) -> dict[str, Any]:
    return {
        "ready": True,
        "corpus_id": prepared.definition.corpus_id,
        "skill_count": len(prepared.nodes),
    }


def _write_new_report(path: Path, payload: dict[str, Any]) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"report output already exists: {path}")
    atomic_write_json(path, payload)


def _validate_graphs(
    namespace: argparse.Namespace,
    dependencies: CliDependencies,
    graphs: tuple[GraphKind, ...],
) -> dict[GraphKind, Any]:
    return {
        graph: dependencies.validate_prepared_corpus(
            namespace.corpus_root,
            namespace.manifest_root / graph.value,
            definition=FORMAL_GRAPH_DEFINITIONS[graph],
        )
        for graph in sorted(graphs, key=lambda item: item.value)
    }


def _prepared_graphs(prepared: Mapping[GraphKind, Any]) -> dict[str, Any]:
    return {
        graph.value: {
            "corpus_id": item.definition.corpus_id,
            "skill_count": item.definition.skill_count,
            "manifest_sha256": item.manifest_sha256,
            "build_records_sha256": item.build_records_sha256,
        }
        for graph, item in sorted(prepared.items(), key=lambda entry: entry[0].value)
    }


def _write_error(
    error: Exception,
    kind: str,
    namespace: argparse.Namespace | None,
    arguments: list[str],
) -> None:
    command = getattr(namespace, "command", None)
    if not isinstance(command, str) and arguments and not arguments[0].startswith("-"):
        command = arguments[0]
    message = _sanitize(str(error) or type(error).__name__, _redaction_roots(namespace))
    write_json(
        sys.stderr,
        {
            "schema_version": 1,
            "ok": False,
            "command": command,
            "error": {
                "kind": kind,
                "class": type(error).__name__,
                "message": message,
            },
        },
    )


def _redaction_roots(namespace: argparse.Namespace | None) -> tuple[Path, ...]:
    if namespace is None:
        return ()
    roots = []
    for name in (
        "corpus_root",
        "manifest_root",
        "graph_root",
        "work_root",
        "workspace",
        "source_workspace",
        "snapshot_root",
        "output",
        "env_file",
        "cache_snapshot",
        "baseline_workspace",
        "candidate_workspace",
        "quality_report",
        "manifest",
    ):
        value = getattr(namespace, name, None)
        if isinstance(value, Path):
            roots.append(value)
    return tuple(sorted(roots, key=lambda path: len(str(path)), reverse=True))


def _sanitize(message: str, roots: tuple[Path, ...]) -> str:
    cleaned = _SECRET_ASSIGNMENT.sub(r"\1=[redacted]", message)
    cleaned = _OPENAI_TOKEN.sub("[redacted]", cleaned)
    cleaned = _BEARER.sub("Bearer [redacted]", cleaned)
    for root in roots:
        cleaned = cleaned.replace(str(root), f"<{root.name or 'root'}>")
    return cleaned[:1000]


__all__ = ["CliDependencies", "build_parser", "default_dependencies", "main"]

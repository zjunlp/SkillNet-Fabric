"""Transactional orchestration over existing SkillFabric graph stages."""

from __future__ import annotations

import hashlib
import re
import shutil
import stat
import sys
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from skillfabric.graph.models import GraphDocument
from skillfabric.graph.semantic.models import CandidateRetrievalResult
from skillfabric.indexing.bm25 import build_bm25_index
from skillfabric.indexing.embeddings import ApiEmbeddingProvider
from skillfabric.registry.models import SkillNode
from skillfabric.runtime.jobs import LLMJobOptions
from skillfabric.runtime.llm import LLMConfig, llm_usage_context
from skillfabric.runtime.usage import load_usage_records, summarize_usage
from skillfabric.storage import Workspace
from skillfabric.wiki.models import WikiBuildConfig

from skillfabric_experiments.core.artifacts import (
    atomic_write_json,
    atomic_write_jsonl,
    canonical_json_sha256,
    file_sha256,
    iter_jsonl,
    read_json_object,
)
from skillfabric_experiments.graph_build.cache import (
    CacheSeedReport,
    CacheSnapshotError,
    load_cache_snapshot,
    seed_cache_snapshot,
    validate_seeded_cache_snapshot,
)
from skillfabric_experiments.graph_build.corpus import validate_prepared_corpus
from skillfabric_experiments.graph_build.large_scale.candidate_checkpoint import (
    CandidateCheckpointError,
    CandidateCheckpointIdentity,
    candidate_checkpoint_paths,
    discard_uncommitted_candidate_checkpoint,
    load_candidate_checkpoint,
    read_candidate_checkpoint_identity,
    rebind_route_only_embedding_extension,
    write_candidate_checkpoint,
)
from skillfabric_experiments.graph_build.large_scale.candidates import (
    repair_route_only_embedding_extension_large_scale,
    retrieve_candidate_pairs_large_scale,
)
from skillfabric_experiments.graph_build.large_scale.checkpoint_cache import (
    JsonObjectCheckpointCache,
)
from skillfabric_experiments.graph_build.large_scale.contracts import (
    LargeScaleContractExtractor,
    extract_skill_contracts_large_scale,
)
from skillfabric_experiments.graph_build.large_scale.cycle_checkpoint import (
    CYCLE_CHECKPOINT_SCHEMA_VERSION,
)
from skillfabric_experiments.graph_build.large_scale.cycle_projection import (
    CYCLE_PROJECTION_STRATEGY_VERSION,
    CycleProjectionOptions,
)
from skillfabric_experiments.graph_build.large_scale.cycles import LargeScaleCycleAdjudicator
from skillfabric_experiments.graph_build.large_scale.embedding_store import (
    BinaryEmbeddingStoreError,
    discard_unpublished_binary_embedding_staging,
    load_binary_embedding_store,
)
from skillfabric_experiments.graph_build.large_scale.projection import (
    project_relation_decisions_large_scale,
)
from skillfabric_experiments.graph_build.large_scale.relations import (
    LargeScaleRelationJudge,
    validate_candidate_pairs_batched,
)
from skillfabric_experiments.graph_build.large_scale.resources import GIB, ResourceUsageRecorder
from skillfabric_experiments.graph_build.large_scale.wiki import build_wiki_large_scale
from skillfabric_experiments.graph_build.loader import load_skill_nodes
from skillfabric_experiments.graph_build.models import (
    DEFAULT_RUNTIME_TUNING,
    FORMAL_BUILD_PROTOCOL,
    FORMAL_GRAPH_DEFINITIONS,
    BuildProtocol,
    BuildRuntimeTuning,
    GraphDefinition,
    GraphKind,
    PreparedCorpus,
)
from skillfabric_experiments.graph_build.validation import validate_graph_contents

_SAFE_COMPONENT = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?")
_ROUTE_ONLY_EMBEDDING_JOURNAL = "route_only_embedding_extension.json"
_ROUTE_ONLY_EMBEDDING_MATRIX_BACKUP = "route_only_embedding_extension.npy.backup"
_ROUTE_ONLY_EMBEDDING_JOURNAL_FIELDS = {
    "schema_version",
    "checkpoint_identity",
    "replacement_embedding_metadata_sha256",
    "replacement_embedding_matrix_sha256",
    "route_only_skill_ids",
}


class ResumeError(RuntimeError):
    """A work or final workspace cannot be safely reused."""


@dataclass(frozen=True, slots=True)
class _RouteOnlyEmbeddingJournal:
    checkpoint_identity: CandidateCheckpointIdentity
    replacement_identity: CandidateCheckpointIdentity | None
    route_only_skill_ids: frozenset[str]


@dataclass(frozen=True, slots=True)
class BuildConfig:
    graph: GraphKind
    build_id: str
    corpus_root: Path
    manifest_root: Path
    graph_root: Path
    work_root: Path
    env_file: Path
    cache_snapshot: Path | None = None
    parent_build_id: str | None = None
    resume: bool = False
    rebuild: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.graph, GraphKind):
            raise ValueError("graph must be a GraphKind")
        if not isinstance(self.build_id, str) or _SAFE_COMPONENT.fullmatch(self.build_id) is None:
            raise ValueError("build_id must be a safe path component")
        for name in ("corpus_root", "manifest_root", "graph_root", "work_root", "env_file"):
            value = getattr(self, name)
            if not isinstance(value, Path):
                object.__setattr__(self, name, Path(value))
        if self.cache_snapshot is not None and not isinstance(self.cache_snapshot, Path):
            object.__setattr__(self, "cache_snapshot", Path(self.cache_snapshot))
        if not isinstance(self.resume, bool):
            raise ValueError("resume must be a boolean")
        if not isinstance(self.rebuild, bool):
            raise ValueError("rebuild must be a boolean")
        if self.resume and self.rebuild:
            raise ValueError("resume and rebuild are mutually exclusive")
        if self.graph is GraphKind.G_SB:
            if self.cache_snapshot is None or not self.parent_build_id:
                raise ValueError("G_SB requires a G_SR cache snapshot and parent build ID")
        elif self.cache_snapshot is not None or self.parent_build_id is not None:
            raise ValueError("G_SR may not use a parent cache snapshot")

    @property
    def final_workspace(self) -> Path:
        return self.graph_root / self.graph.value

    @property
    def working_workspace(self) -> Path:
        return self.work_root / self.graph.value / self.build_id


@dataclass(frozen=True, slots=True)
class PublishedBuildConfig:
    graph: GraphKind
    build_id: str
    corpus_root: Path
    manifest_root: Path
    workspace: Path

    def __post_init__(self) -> None:
        if not isinstance(self.graph, GraphKind):
            raise ValueError("graph must be a GraphKind")
        if not isinstance(self.build_id, str) or _SAFE_COMPONENT.fullmatch(self.build_id) is None:
            raise ValueError("build_id must be a safe path component")
        for name in ("corpus_root", "manifest_root", "workspace"):
            value = getattr(self, name)
            if not isinstance(value, Path):
                object.__setattr__(self, name, Path(value))


@dataclass(frozen=True, slots=True)
class BuildDependencies:
    contract_extractor: Any
    relation_judge: Any
    cycle_adjudicator: Any
    embedding_provider: Any
    contract_job_options: LLMJobOptions
    relation_job_options: LLMJobOptions


@dataclass(frozen=True, slots=True)
class BuildStages:
    extract_contracts: Callable[..., Any]
    build_bm25: Callable[..., Any]
    retrieve_candidates: Callable[..., Any]
    validate_relations: Callable[..., Any]
    project_relations: Callable[..., Any]
    build_wiki: Callable[..., Any]


DEFAULT_STAGES = BuildStages(
    extract_contracts=extract_skill_contracts_large_scale,
    build_bm25=build_bm25_index,
    retrieve_candidates=retrieve_candidate_pairs_large_scale,
    validate_relations=validate_candidate_pairs_batched,
    project_relations=project_relation_decisions_large_scale,
    build_wiki=build_wiki_large_scale,
)


@dataclass(frozen=True, slots=True)
class BuildResult:
    workspace: Path
    build_id: str
    graph: GraphKind
    reused: bool
    summary: dict[str, Any]


FormalValidator = Callable[[Path, BuildConfig | PublishedBuildConfig, PreparedCorpus], Any]


def run_build(
    config: BuildConfig,
    *,
    definition: GraphDefinition,
    dependencies: BuildDependencies | None = None,
    stages: BuildStages = DEFAULT_STAGES,
    formal_validator: FormalValidator | None = None,
    protocol: BuildProtocol = FORMAL_BUILD_PROTOCOL,
    runtime_tuning: BuildRuntimeTuning = DEFAULT_RUNTIME_TUNING,
    parent_definition: GraphDefinition | None = None,
    prepared_corpus: PreparedCorpus | None = None,
    skill_nodes: tuple[SkillNode, ...] | None = None,
) -> BuildResult:
    """Run or reuse one fail-closed graph build."""

    if definition.graph is not config.graph:
        raise ValueError("graph definition does not match build config")
    if not isinstance(runtime_tuning, BuildRuntimeTuning):
        raise ValueError("runtime_tuning must be a BuildRuntimeTuning instance")
    if prepared_corpus is None and skill_nodes is None:
        prepared = validate_prepared_corpus(
            config.corpus_root,
            config.manifest_root,
            definition=definition,
        )
        supplied_skills: list[SkillNode] | None = None
    elif prepared_corpus is not None and skill_nodes is not None:
        prepared, supplied_skills = _validate_supplied_build_input(
            prepared_corpus,
            skill_nodes,
            definition=definition,
        )
    else:
        raise ValueError("prepared_corpus and skill_nodes must be supplied together")
    snapshot_sha256: str | None = None
    if config.cache_snapshot is not None:
        snapshot = load_cache_snapshot(config.cache_snapshot, protocol=protocol)
        if snapshot.source_build_id != config.parent_build_id:
            raise ResumeError("cache snapshot source build does not match parent build ID")
        source_definition = parent_definition or FORMAL_GRAPH_DEFINITIONS[GraphKind.G_SR]
        if source_definition.graph is not GraphKind.G_SR:
            raise ValueError("parent graph definition must describe G_SR")
        source_corpus = validate_prepared_corpus(
            config.corpus_root,
            config.manifest_root.parent / GraphKind.G_SR.value,
            definition=source_definition,
        )
        if snapshot.source_corpus_manifest_sha256 != source_corpus.manifest_sha256:
            raise ResumeError("cache snapshot source corpus does not match canonical G_SR")
        snapshot_sha256 = snapshot.snapshot_sha256
    request = _build_request(config, prepared, protocol, snapshot_sha256)
    validator = formal_validator or _formal_validator

    final = config.final_workspace
    work = config.working_workspace
    if config.rebuild:
        _discard_build_workspace(final, label="candidate graph workspace")
        _discard_build_workspace(work, label="working graph workspace")
    if final.exists() or final.is_symlink():
        if work.exists() or work.is_symlink():
            raise ResumeError("both final and working graph workspaces exist")
        _validate_existing_request(final, request)
        generic = validate_graph_contents(
            final,
            prepared=prepared,
            build_id=config.build_id,
            protocol=protocol,
        )
        validator(final, config, prepared)
        summary = read_json_object(final / "reports" / "build_summary.json", label="build summary")
        return BuildResult(
            workspace=final,
            build_id=config.build_id,
            graph=config.graph,
            reused=True,
            summary={**summary, "validation": generic},
        )

    _validate_publication_filesystem(work, final)
    resumable_state: str | None = None
    if work.exists() or work.is_symlink():
        if not config.resume:
            raise ResumeError("working graph exists; pass --resume to continue it")
        resumable_state = _validate_resumable_work(work, request, protocol)
    else:
        if config.resume:
            raise ResumeError("--resume requires an existing working graph")
        work.mkdir(parents=True, exist_ok=False)
        atomic_write_json(work / "build_request.json", request)

    workspace = Workspace(work)
    summary: dict[str, Any] | None = None
    try:
        if resumable_state == "ready":
            _make_workspace_writable(work)
            summary = _recover_ready_publication(
                config,
                prepared,
                work,
                final,
                validator,
                protocol,
            )
            return BuildResult(
                workspace=final,
                build_id=config.build_id,
                graph=config.graph,
                reused=False,
                summary=summary,
            )
        workspace.ensure()
        cache_seed = _initialize_cache_seed(config, prepared, work, protocol)
        resolved_dependencies = dependencies or _production_dependencies(
            config,
            protocol,
            runtime_tuning,
        )
        _validate_dependencies(resolved_dependencies, protocol, runtime_tuning)
        with workspace.lock():
            if config.resume:
                _compact_resume_checkpoints(work)
                _reset_derived_outputs(work)
            runtime_attempt_count = _record_runtime_attempt(
                workspace.reports_dir / "runtime_attempts.jsonl",
                resume=config.resume,
                runtime_tuning=runtime_tuning,
            )
            _write_state(work, config, state="building", stage="load")
            atomic_write_json(
                workspace.status_path,
                {"state": "building", "stage": "load", "build_id": config.build_id},
            )
            skills = (
                list(supplied_skills)
                if supplied_skills is not None
                else load_skill_nodes(
                    config.corpus_root,
                    config.manifest_root,
                    definition=definition,
                )
            )
            summary = _execute_stages(
                config,
                prepared,
                skills,
                workspace,
                resolved_dependencies,
                stages,
                protocol,
                runtime_tuning,
                runtime_attempt_count,
                cache_seed,
            )
            generic = validate_graph_contents(
                work,
                prepared=prepared,
                build_id=config.build_id,
                protocol=protocol,
            )
            validator(work, config, prepared)
            summary["validation"] = generic
            atomic_write_json(work / "reports" / "build_summary.json", summary)
            _write_state(work, config, state="building", stage="publish")
        _write_state(work, config, state="ready", stage="complete")
        _freeze_workspace(work)
        _publish_workspace(work, final)
        return BuildResult(
            workspace=final,
            build_id=config.build_id,
            graph=config.graph,
            reused=False,
            summary=summary,
        )
    except Exception as exc:
        _make_workspace_writable(work)
        _write_failure(work, config, exc)
        raise


def validate_published_workspace(
    workspace: str | Path,
    *,
    graph: GraphKind,
    build_id: str,
    corpus_root: str | Path,
    manifest_root: str | Path,
    definition: GraphDefinition,
    formal_validator: FormalValidator | None = None,
    protocol: BuildProtocol = FORMAL_BUILD_PROTOCOL,
) -> dict[str, Any]:
    """Validate one published graph without mutating it or requiring cache inputs."""

    context = PublishedBuildConfig(
        graph=graph,
        build_id=build_id,
        corpus_root=Path(corpus_root),
        manifest_root=Path(manifest_root),
        workspace=Path(workspace),
    )
    if definition.graph is not graph:
        raise ValueError("graph definition does not match validation config")
    prepared = validate_prepared_corpus(
        context.corpus_root,
        context.manifest_root,
        definition=definition,
    )
    _validate_published_request(context.workspace, context, prepared, protocol)
    generic = validate_graph_contents(
        context.workspace,
        prepared=prepared,
        build_id=build_id,
        protocol=protocol,
    )
    validator = formal_validator or _formal_validator
    benchmark = validator(context.workspace, context, prepared)
    return {
        "generic": generic,
        "benchmark": _report_dict(benchmark),
    }


def _execute_stages(
    config: BuildConfig,
    prepared: PreparedCorpus,
    skills: list[Any],
    workspace: Workspace,
    dependencies: BuildDependencies,
    stages: BuildStages,
    protocol: BuildProtocol,
    runtime_tuning: BuildRuntimeTuning,
    runtime_attempt_count: int,
    cache_seed: CacheSeedReport | None,
) -> dict[str, Any]:
    timings: dict[str, float] = {}
    started = time.perf_counter()
    resource_recorder = ResourceUsageRecorder(
        workspace.reports_dir / "resource_usage.jsonl",
        workspace=workspace.root,
        attempt=runtime_attempt_count,
        minimum_stage_memory_bytes=int(runtime_tuning.resource_min_available_memory_gib * GIB),
        enforce_memory_floor=prepared.definition.skill_count >= 10_000,
    )

    def stage(name: str) -> float:
        _write_state(workspace.root, config, state="building", stage=name)
        atomic_write_json(
            workspace.status_path,
            {"state": "building", "stage": name, "build_id": config.build_id},
        )
        resource_recorder.stage_start(name)
        return time.perf_counter()

    def finish_stage(name: str, mark: float) -> None:
        elapsed = time.perf_counter() - mark
        timings[name] = round(elapsed, 6)
        resource_recorder.stage_end(name, wall_time_seconds=elapsed)

    usage_path = workspace.reports_dir / "llm_usage.jsonl"
    if not usage_path.exists():
        usage_path.write_text("", encoding="utf-8")
    with llm_usage_context(log_path=usage_path, metadata={"build_id": config.build_id}):
        mark = stage("contracts")
        contract_records = stages.extract_contracts(
            skills,
            extractor=dependencies.contract_extractor,
            cache_path=workspace.cache_dir / "contracts.json",
            job_options=dependencies.contract_job_options,
        )
        contracts = {record.contract.skill_id: record.contract for record in contract_records}
        if set(contracts) != {skill.id for skill in skills}:
            raise ValueError("contract stage did not cover the target corpus")
        finish_stage("contracts", mark)

        mark = stage("indexes")
        _candidate_rows, candidate_manifest_path = candidate_checkpoint_paths(workspace.cache_dir)
        _recover_interrupted_route_only_embedding_publication(
            workspace,
            route_only_skill_ids=_route_only_skill_ids(contracts),
        )
        checkpoint_identity = _candidate_checkpoint_identity(workspace.root, contracts)
        manifest_present = candidate_manifest_path.exists() or candidate_manifest_path.is_symlink()
        if manifest_present and checkpoint_identity is None:
            raise CandidateCheckpointError(
                "candidate checkpoint input artifact is missing or unsafe"
            )
        checkpoint_load_identity = checkpoint_identity
        if manifest_present:
            assert checkpoint_identity is not None
            manifest_identity = read_candidate_checkpoint_identity(workspace.cache_dir)
            checkpoint_load_identity = _candidate_checkpoint_load_identity(
                workspace.cache_dir,
                current_identity=checkpoint_identity,
                manifest_identity=manifest_identity,
                route_only_skill_ids=_route_only_skill_ids(contracts),
            )
        retrieval = (
            None
            if checkpoint_load_identity is None
            else load_candidate_checkpoint(
                workspace.cache_dir,
                identity=checkpoint_load_identity,
            )
        )
        candidate_checkpoint_reused = retrieval is not None
        if retrieval is None:
            stages.build_bm25(
                skills,
                workspace.graph_dir / "bm25.sqlite",
                contracts=contracts,
            )
            retrieval = stages.retrieve_candidates(
                contracts,
                skills,
                provider=dependencies.embedding_provider,
                bm25_path=workspace.graph_dir / "bm25.sqlite",
                store_path=workspace.graph_dir / "embeddings.json",
                candidate_top_k=protocol.candidate_top_k,
                faiss_threads=runtime_tuning.faiss_threads,
                bm25_workers=runtime_tuning.bm25_workers,
                faiss_query_batch_rows=runtime_tuning.faiss_query_batch_rows,
                scale_report_path=workspace.reports_dir / "candidate_scale.json",
            )
            checkpoint_identity = _candidate_checkpoint_identity(workspace.root, contracts)
            if checkpoint_identity is None:
                raise CandidateCheckpointError(
                    "candidate retrieval did not produce all checkpoint inputs"
                )
            candidate_manifest = write_candidate_checkpoint(
                workspace.cache_dir,
                retrieval=retrieval,
                identity=checkpoint_identity,
            )
        else:
            assert checkpoint_load_identity is not None
            retrieval, candidate_manifest = _repair_reused_candidate_embeddings(
                workspace,
                contracts,
                skills,
                provider=dependencies.embedding_provider,
                current_identity=checkpoint_load_identity,
                retrieval=retrieval,
            )
        finish_stage("indexes", mark)

        mark = stage("decisions")
        decisions = stages.validate_relations(
            retrieval.pairs,
            skills,
            contracts,
            judge=dependencies.relation_judge,
            cache_path=workspace.cache_dir / "relation_decisions.json",
            job_options=dependencies.relation_job_options,
            max_pairs=protocol.relation_max_pairs,
            max_prompt_tokens=protocol.relation_max_prompt_tokens,
            allowed_orphan_cache_keys=_allowed_relation_cache_orphans(config),
        )
        finish_stage("decisions", mark)

        mark = stage("projection")
        projection = stages.project_relations(
            decisions,
            skills,
            cycle_adjudicator=dependencies.cycle_adjudicator,
            cycle_options=_cycle_projection_options(runtime_tuning),
            checkpoint_root=workspace.cache_dir / "cycle_projection",
            report_path=workspace.reports_dir / "cycle_projection.json",
            base_relation_sha256=file_sha256(workspace.cache_dir / "relation_decisions.json"),
        )
        finish_stage("projection", mark)

    mark = stage("artifacts")
    atomic_write_jsonl(
        workspace.graph_dir / "registry.jsonl",
        (skill.to_dict(include_raw_text=True) for skill in skills),
    )
    atomic_write_jsonl(
        workspace.graph_dir / "contracts.jsonl",
        (contracts[skill_id].to_dict() for skill_id in sorted(contracts)),
    )
    atomic_write_jsonl(
        workspace.graph_dir / "relation_decisions.jsonl",
        (decision.to_dict() for decision in projection.decisions),
    )
    graph = GraphDocument(
        build_id=config.build_id,
        nodes=skills,
        edges=list(projection.edges),
    )
    atomic_write_json(workspace.graph_dir / "graph.json", graph.to_dict())
    finish_stage("artifacts", mark)

    edge_counts = Counter(edge.type for edge in projection.edges)
    embedding = {
        **protocol.embedding_dict(),
        "batch_size": runtime_tuning.embedding_batch_size,
        "concurrency": runtime_tuning.embedding_concurrency,
        "timeout_seconds": runtime_tuning.embedding_timeout_seconds,
        "max_retries": runtime_tuning.embedding_max_retries,
        **dict(retrieval.metrics),
    }
    embedding.update(protocol.embedding_dict())
    contract_jobs = dependencies.contract_job_options.normalized()
    relation_jobs = dependencies.relation_job_options.normalized()
    summary: dict[str, Any] = {
        "build_id": config.build_id,
        "skill_count": len(skills),
        "edge_count": len(projection.edges),
        "edge_counts": {
            "depend_on": edge_counts.get("depend_on", 0),
            "compose_with": edge_counts.get("compose_with", 0),
            "similar_to": edge_counts.get("similar_to", 0),
        },
        "candidate_pair_count": len(retrieval.pairs),
        "candidate_checkpoint": {
            "algorithm_id": candidate_manifest["algorithm_id"],
            "pair_count": candidate_manifest["pairs"]["pair_count"],
            "pairs_sha256": candidate_manifest["pairs"]["sha256"],
            "reused": candidate_checkpoint_reused,
        },
        "accepted_relation_count": sum(
            1 for decision in projection.decisions if decision.relation != "none"
        ),
        "rejected_relation_count": sum(
            1 for decision in projection.decisions if decision.relation == "none"
        ),
        "contract_cache_hits": sum(bool(record.cache_hit) for record in contract_records),
        "relation_cache_hits": sum(bool(decision.cache_hit) for decision in decisions),
        "cycle_review_count": projection.cycle_review_count,
        "contract_model_id": dependencies.contract_extractor.model_id,
        "relation_model_id": dependencies.relation_judge.model_id,
        "builder": protocol.builder_dict(),
        "embedding": embedding,
        "cache_protocol": protocol.cache_protocol_dict(),
        "runtime_tuning": runtime_tuning.to_dict(),
        "runtime_attempts": {
            "count": runtime_attempt_count,
            "path": "reports/runtime_attempts.jsonl",
        },
        "llm_reliability": {
            "timeout_seconds": runtime_tuning.llm_timeout_seconds,
            "contract": {
                "concurrency": contract_jobs.concurrency,
                "pending_queue_size": contract_jobs.batch_size,
            },
            "relation": {
                "concurrency": relation_jobs.concurrency,
                "pending_queue_size": relation_jobs.batch_size,
                "max_pairs_per_request": protocol.relation_max_pairs,
                "max_prompt_tokens": protocol.relation_max_prompt_tokens,
            },
            "transport": {
                "max_retries": relation_jobs.max_retries,
                "retry_backoff_seconds": relation_jobs.retry_backoff_seconds,
                "rate_limit_per_minute": relation_jobs.rate_limit_per_minute,
                "progress_every": relation_jobs.progress_every,
                "checkpoint_interval": relation_jobs.checkpoint_interval,
                "circuit_breaker_threshold": relation_jobs.circuit_breaker_threshold,
            },
        },
        "corpus": {
            "corpus_id": prepared.definition.corpus_id,
            "skill_count": prepared.definition.skill_count,
            "included_layers": list(prepared.definition.included_layers),
            "excluded_layers": list(prepared.definition.excluded_layers),
            "nodes_sha256": prepared.nodes_sha256,
            "manifest_sha256": prepared.manifest_sha256,
        },
        "cache_seed": None if cache_seed is None else cache_seed.to_dict(),
        "stage_wall_time_seconds": timings,
    }
    atomic_write_json(workspace.reports_dir / "build_summary.json", summary)
    _write_state(workspace.root, config, state="building", stage="wiki")
    atomic_write_json(
        workspace.status_path,
        {"state": "ready", "stage": "complete", "build_id": config.build_id},
    )

    resource_recorder.stage_start("wiki")
    mark = time.perf_counter()
    wiki = stages.build_wiki(WikiBuildConfig(workspace=workspace.root))
    finish_stage("wiki", mark)
    summary["wiki"] = {
        "pages_written": wiki.pages_written,
    }
    summary["stage_wall_time_seconds"] = timings
    summary["build_wall_time_seconds"] = round(time.perf_counter() - started, 6)
    summary["llm_usage"] = summarize_usage(
        load_usage_records(usage_path),
        metadata={"build_id": config.build_id},
    ).to_dict()
    atomic_write_json(workspace.reports_dir / "build_summary.json", summary)
    return summary


def _route_only_skill_ids(contracts: dict[str, Any]) -> frozenset[str]:
    return frozenset(
        skill_id for skill_id, contract in contracts.items() if contract.source_status == "empty"
    )


def _candidate_checkpoint_load_identity(
    cache_dir: Path,
    *,
    current_identity: CandidateCheckpointIdentity,
    manifest_identity: CandidateCheckpointIdentity,
    route_only_skill_ids: frozenset[str],
) -> CandidateCheckpointIdentity:
    if current_identity == manifest_identity:
        return current_identity
    _validate_route_only_identity_delta(manifest_identity, current_identity)
    journal_path = cache_dir / _ROUTE_ONLY_EMBEDDING_JOURNAL
    if not journal_path.exists() and not journal_path.is_symlink():
        raise CandidateCheckpointError(
            "candidate embedding identity drift has no route-only extension journal"
        )
    journal = _load_route_only_embedding_journal(
        journal_path,
        route_only_skill_ids=route_only_skill_ids,
    )
    if (
        journal.checkpoint_identity != manifest_identity
        or journal.replacement_identity != current_identity
    ):
        raise CandidateCheckpointError(
            "route-only embedding replacement artifacts do not match the checkpoint"
        )
    return manifest_identity


def _validate_route_only_identity_delta(
    current_identity: CandidateCheckpointIdentity,
    replacement_identity: CandidateCheckpointIdentity,
) -> None:
    for field_name in ("build_request_sha256", "contracts_sha256", "bm25_sha256"):
        if getattr(current_identity, field_name) != getattr(replacement_identity, field_name):
            raise CandidateCheckpointError(
                "route-only embedding extension changed a non-embedding input"
            )
    if (
        current_identity.embedding_metadata_sha256 == replacement_identity.embedding_metadata_sha256
        or current_identity.embedding_matrix_sha256 == replacement_identity.embedding_matrix_sha256
    ):
        raise CandidateCheckpointError(
            "route-only embedding extension must replace both embedding artifacts"
        )


def _route_only_embedding_journal_payload(
    identity: CandidateCheckpointIdentity,
    route_only_skill_ids: frozenset[str],
    *,
    replacement_identity: CandidateCheckpointIdentity | None = None,
) -> dict[str, Any]:
    if not route_only_skill_ids:
        raise CandidateCheckpointError("route-only embedding extension requires excluded Skills")
    if replacement_identity is not None:
        _validate_route_only_identity_delta(identity, replacement_identity)
    return {
        "schema_version": 1,
        "checkpoint_identity": identity.to_dict(),
        "replacement_embedding_metadata_sha256": (
            None if replacement_identity is None else replacement_identity.embedding_metadata_sha256
        ),
        "replacement_embedding_matrix_sha256": (
            None if replacement_identity is None else replacement_identity.embedding_matrix_sha256
        ),
        "route_only_skill_ids": sorted(route_only_skill_ids),
    }


def _prepare_route_only_embedding_journal(
    cache_dir: Path,
    *,
    identity: CandidateCheckpointIdentity,
    route_only_skill_ids: frozenset[str],
    matrix_path: Path,
) -> Path:
    path = cache_dir / _ROUTE_ONLY_EMBEDDING_JOURNAL
    backup_path = cache_dir / _ROUTE_ONLY_EMBEDDING_MATRIX_BACKUP
    expected = _route_only_embedding_journal_payload(identity, route_only_skill_ids)
    if path.exists() or path.is_symlink():
        existing = _load_route_only_embedding_journal(
            path,
            route_only_skill_ids=route_only_skill_ids,
        )
        if existing.checkpoint_identity == identity:
            _validate_route_only_embedding_backup(
                backup_path,
                expected_sha256=identity.embedding_matrix_sha256,
            )
            return path
        if existing.replacement_identity != identity:
            raise CandidateCheckpointError("route-only embedding extension journal is incompatible")
        if backup_path.exists() or backup_path.is_symlink():
            _validate_route_only_embedding_backup(
                backup_path,
                expected_sha256=existing.checkpoint_identity.embedding_matrix_sha256,
            )
        return path
    if matrix_path.is_symlink() or not matrix_path.is_file():
        raise CandidateCheckpointError("route-only embedding extension matrix is missing or unsafe")
    if backup_path.exists() or backup_path.is_symlink():
        _validate_route_only_embedding_backup(
            backup_path,
            expected_sha256=identity.embedding_matrix_sha256,
        )
    else:
        try:
            backup_path.hardlink_to(matrix_path)
        except OSError as exc:
            raise CandidateCheckpointError(
                "cannot create route-only embedding matrix backup"
            ) from exc
        _validate_route_only_embedding_backup(
            backup_path,
            expected_sha256=identity.embedding_matrix_sha256,
        )
    atomic_write_json(path, expected)
    return path


def _record_route_only_embedding_replacement(
    journal_path: Path,
    *,
    current_identity: CandidateCheckpointIdentity,
    route_only_skill_ids: frozenset[str],
    metadata_path: Path,
    matrix_path: Path,
) -> None:
    journal = _load_route_only_embedding_journal(
        journal_path,
        route_only_skill_ids=route_only_skill_ids,
    )
    if journal.checkpoint_identity != current_identity:
        raise CandidateCheckpointError(
            "route-only embedding extension journal does not match the checkpoint"
        )
    if (
        metadata_path.is_symlink()
        or not metadata_path.is_file()
        or matrix_path.is_symlink()
        or not matrix_path.is_file()
    ):
        raise CandidateCheckpointError(
            "route-only embedding replacement artifacts are missing or unsafe"
        )
    replacement_identity = CandidateCheckpointIdentity(
        build_request_sha256=current_identity.build_request_sha256,
        contracts_sha256=current_identity.contracts_sha256,
        bm25_sha256=current_identity.bm25_sha256,
        embedding_metadata_sha256=file_sha256(metadata_path),
        embedding_matrix_sha256=file_sha256(matrix_path),
    )
    _validate_route_only_identity_delta(current_identity, replacement_identity)
    if (
        journal.replacement_identity is not None
        and journal.replacement_identity != replacement_identity
    ):
        raise CandidateCheckpointError(
            "route-only embedding replacement artifacts changed across publication attempts"
        )
    atomic_write_json(
        journal_path,
        _route_only_embedding_journal_payload(
            current_identity,
            route_only_skill_ids,
            replacement_identity=replacement_identity,
        ),
    )


def _validate_route_only_embedding_backup(
    path: Path,
    *,
    expected_sha256: str,
) -> None:
    if path.is_symlink() or not path.is_file():
        raise CandidateCheckpointError("route-only embedding matrix backup is missing or unsafe")
    if file_sha256(path) != expected_sha256:
        raise CandidateCheckpointError(
            "route-only embedding matrix backup failed integrity validation"
        )


def _validate_route_only_embedding_commit_identity(
    journal_path: Path,
    *,
    current_identity: CandidateCheckpointIdentity,
    replacement_identity: CandidateCheckpointIdentity,
    route_only_skill_ids: frozenset[str],
) -> None:
    journal = _load_route_only_embedding_journal(
        journal_path,
        route_only_skill_ids=route_only_skill_ids,
    )
    if replacement_identity == current_identity:
        complete_without_rewrite = (
            journal.checkpoint_identity == current_identity and journal.replacement_identity is None
        )
        interrupted_cleanup = journal.replacement_identity == current_identity
        if complete_without_rewrite or interrupted_cleanup:
            return
    elif (
        journal.checkpoint_identity == current_identity
        and journal.replacement_identity == replacement_identity
    ):
        return
    raise CandidateCheckpointError(
        "route-only embedding replacement artifacts changed before checkpoint commit"
    )


def _recover_interrupted_route_only_embedding_publication(
    workspace: Workspace,
    *,
    route_only_skill_ids: frozenset[str] | None,
) -> None:
    journal_path = workspace.cache_dir / _ROUTE_ONLY_EMBEDDING_JOURNAL
    if not journal_path.exists() and not journal_path.is_symlink():
        return
    journal = _load_route_only_embedding_journal(
        journal_path,
        route_only_skill_ids=route_only_skill_ids,
    )
    original = journal.checkpoint_identity
    replacement = journal.replacement_identity
    metadata_path = workspace.graph_dir / "embeddings.json"
    matrix_path = workspace.graph_dir / "embeddings.npy"
    if metadata_path.is_symlink() or not metadata_path.is_file():
        raise CandidateCheckpointError("route-only embedding metadata is missing or unsafe")
    if matrix_path.is_symlink() or (matrix_path.exists() and not matrix_path.is_file()):
        raise CandidateCheckpointError("route-only embedding matrix is unsafe")
    metadata_sha256 = file_sha256(metadata_path)
    matrix_sha256 = file_sha256(matrix_path) if matrix_path.is_file() else None
    metadata_is_original = metadata_sha256 == original.embedding_metadata_sha256
    matrix_is_original = matrix_sha256 == original.embedding_matrix_sha256
    if metadata_is_original and matrix_is_original:
        if replacement is not None:
            atomic_write_json(
                journal_path,
                _route_only_embedding_journal_payload(
                    original,
                    journal.route_only_skill_ids,
                ),
            )
        return
    if replacement is None:
        raise CandidateCheckpointError(
            "route-only embedding replacement artifacts were not recorded before publication"
        )
    metadata_is_replacement = metadata_sha256 == replacement.embedding_metadata_sha256
    matrix_is_replacement = matrix_sha256 == replacement.embedding_matrix_sha256
    if metadata_is_replacement and matrix_is_replacement:
        return
    if metadata_is_original and matrix_is_replacement:
        backup_path = workspace.cache_dir / _ROUTE_ONLY_EMBEDDING_MATRIX_BACKUP
        _validate_route_only_embedding_backup(
            backup_path,
            expected_sha256=original.embedding_matrix_sha256,
        )
        restore_path = matrix_path.with_name(matrix_path.name + ".route-only-restore.tmp")
        if restore_path.exists() or restore_path.is_symlink():
            _validate_route_only_embedding_backup(
                restore_path,
                expected_sha256=original.embedding_matrix_sha256,
            )
        else:
            try:
                restore_path.hardlink_to(backup_path)
            except OSError as exc:
                raise CandidateCheckpointError(
                    "cannot stage interrupted route-only embedding matrix restore"
                ) from exc
        try:
            restore_path.replace(matrix_path)
        except OSError as exc:
            restore_path.unlink(missing_ok=True)
            raise CandidateCheckpointError(
                "cannot restore interrupted route-only embedding matrix"
            ) from exc
        if file_sha256(matrix_path) != original.embedding_matrix_sha256:
            raise CandidateCheckpointError(
                "restored route-only embedding matrix failed integrity validation"
            )
        atomic_write_json(
            journal_path,
            _route_only_embedding_journal_payload(
                original,
                journal.route_only_skill_ids,
            ),
        )
        return
    raise CandidateCheckpointError(
        "route-only embedding replacement artifacts do not match the publication journal"
    )


def _load_route_only_embedding_journal(
    journal_path: Path,
    *,
    route_only_skill_ids: frozenset[str] | None,
) -> _RouteOnlyEmbeddingJournal:
    if journal_path.is_symlink() or not journal_path.is_file():
        raise CandidateCheckpointError(
            "route-only embedding extension journal must be a regular file"
        )
    try:
        journal = read_json_object(
            journal_path,
            label="route-only embedding extension journal",
        )
    except ValueError as exc:
        raise CandidateCheckpointError(str(exc)) from exc
    journal_skill_ids = journal.get("route_only_skill_ids")
    replacement_metadata_sha256 = journal.get("replacement_embedding_metadata_sha256")
    replacement_matrix_sha256 = journal.get("replacement_embedding_matrix_sha256")
    if (
        set(journal) != _ROUTE_ONLY_EMBEDDING_JOURNAL_FIELDS
        or journal.get("schema_version") != 1
        or not isinstance(journal_skill_ids, list)
        or not journal_skill_ids
        or any(not isinstance(item, str) or not item for item in journal_skill_ids)
        or journal_skill_ids != sorted(set(journal_skill_ids))
        or (route_only_skill_ids is not None and journal_skill_ids != sorted(route_only_skill_ids))
        or (replacement_metadata_sha256 is None) != (replacement_matrix_sha256 is None)
    ):
        raise CandidateCheckpointError("route-only embedding extension journal is incompatible")
    checkpoint_identity = CandidateCheckpointIdentity.from_dict(journal.get("checkpoint_identity"))
    replacement_payload = {
        "build_request_sha256": checkpoint_identity.build_request_sha256,
        "contracts_sha256": checkpoint_identity.contracts_sha256,
        "bm25_sha256": checkpoint_identity.bm25_sha256,
        "embedding_metadata_sha256": replacement_metadata_sha256,
        "embedding_matrix_sha256": replacement_matrix_sha256,
    }
    replacement_identity = (
        None
        if replacement_metadata_sha256 is None
        else CandidateCheckpointIdentity.from_dict(replacement_payload)
    )
    if replacement_identity is not None:
        _validate_route_only_identity_delta(
            checkpoint_identity,
            replacement_identity,
        )
    return _RouteOnlyEmbeddingJournal(
        checkpoint_identity=checkpoint_identity,
        replacement_identity=replacement_identity,
        route_only_skill_ids=frozenset(journal_skill_ids),
    )


def _validate_recoverable_route_only_embedding_publication(
    workspace: Workspace,
) -> None:
    journal = _load_route_only_embedding_journal(
        workspace.cache_dir / _ROUTE_ONLY_EMBEDDING_JOURNAL,
        route_only_skill_ids=None,
    )
    original = journal.checkpoint_identity
    replacement = journal.replacement_identity
    metadata_path = workspace.graph_dir / "embeddings.json"
    matrix_path = workspace.graph_dir / "embeddings.npy"
    if metadata_path.is_symlink() or not metadata_path.is_file():
        raise CandidateCheckpointError("route-only embedding metadata is missing or unsafe")
    if matrix_path.is_symlink() or (matrix_path.exists() and not matrix_path.is_file()):
        raise CandidateCheckpointError("route-only embedding matrix is unsafe")
    metadata_sha256 = file_sha256(metadata_path)
    matrix_sha256 = file_sha256(matrix_path) if matrix_path.is_file() else None
    if replacement is None or not (
        metadata_sha256 == original.embedding_metadata_sha256
        and matrix_sha256 == replacement.embedding_matrix_sha256
    ):
        raise CandidateCheckpointError(
            "route-only embedding publication is not a recoverable matrix-first commit"
        )
    _validate_route_only_embedding_backup(
        workspace.cache_dir / _ROUTE_ONLY_EMBEDDING_MATRIX_BACKUP,
        expected_sha256=original.embedding_matrix_sha256,
    )


def _clear_route_only_embedding_journal(path: Path) -> None:
    if path.is_symlink() or not path.is_file():
        raise CandidateCheckpointError(
            "route-only embedding extension journal disappeared before commit"
        )
    backup_path = path.with_name(_ROUTE_ONLY_EMBEDDING_MATRIX_BACKUP)
    if backup_path.exists() or backup_path.is_symlink():
        if backup_path.is_symlink() or not backup_path.is_file():
            raise CandidateCheckpointError("route-only embedding matrix backup is unsafe")
        backup_path.unlink()
    path.unlink()


def _repair_reused_candidate_embeddings(
    workspace: Workspace,
    contracts: dict[str, Any],
    skills: list[SkillNode],
    *,
    provider: Any,
    current_identity: CandidateCheckpointIdentity,
    retrieval: CandidateRetrievalResult,
) -> tuple[CandidateRetrievalResult, dict[str, Any]]:
    expected_route_only_skill_ids = _route_only_skill_ids(contracts)
    journal_path = (
        _prepare_route_only_embedding_journal(
            workspace.cache_dir,
            identity=current_identity,
            route_only_skill_ids=expected_route_only_skill_ids,
            matrix_path=workspace.graph_dir / "embeddings.npy",
        )
        if expected_route_only_skill_ids
        else None
    )
    before_publish: Callable[[Path, Path], None] | None = None
    if journal_path is not None:

        def before_publish(metadata_path: Path, matrix_path: Path) -> None:
            _record_route_only_embedding_replacement(
                journal_path,
                current_identity=current_identity,
                route_only_skill_ids=expected_route_only_skill_ids,
                metadata_path=metadata_path,
                matrix_path=matrix_path,
            )

    store, cache_hits, embedded_count, route_only_skill_ids = (
        repair_route_only_embedding_extension_large_scale(
            contracts,
            skills,
            provider=provider,
            store_path=workspace.graph_dir / "embeddings.json",
            scale_report_path=workspace.reports_dir / "candidate_scale.json",
            before_publish=before_publish,
        )
    )
    if route_only_skill_ids != expected_route_only_skill_ids:
        raise CandidateCheckpointError(
            "route-only embedding repair changed the excluded Skill closure"
        )
    replacement_identity = _candidate_checkpoint_identity(workspace.root, contracts)
    if replacement_identity is None:
        raise CandidateCheckpointError(
            "route-only embedding repair did not produce checkpoint inputs"
        )
    if journal_path is not None:
        _validate_route_only_embedding_commit_identity(
            journal_path,
            current_identity=current_identity,
            replacement_identity=replacement_identity,
            route_only_skill_ids=expected_route_only_skill_ids,
        )
    manifest_path = candidate_checkpoint_paths(workspace.cache_dir)[1]
    if replacement_identity == current_identity:
        if embedded_count != 0:
            raise CandidateCheckpointError(
                "route-only embedding repair changed rows without changing identity"
            )
        manifest = read_json_object(
            manifest_path,
            label="candidate checkpoint manifest",
        )
        if journal_path is not None:
            _clear_route_only_embedding_journal(journal_path)
        return retrieval, manifest
    if not route_only_skill_ids:
        raise CandidateCheckpointError(
            "candidate embedding identity changed without route-only Skills"
        )

    metrics = {
        **dict(retrieval.metrics),
        "embedded_record_count": len(store.rows),
        "cache_hit_count": cache_hits,
        "new_embedding_count": embedded_count,
        "empty_source_contract_count": len(route_only_skill_ids),
    }
    repaired = CandidateRetrievalResult(
        pairs=retrieval.pairs,
        metrics=metrics,
    )
    manifest = rebind_route_only_embedding_extension(
        workspace.cache_dir,
        current_identity=current_identity,
        replacement_identity=replacement_identity,
        retrieval=repaired,
        added_skill_ids=route_only_skill_ids,
    )
    sys.stderr.write(
        "[embedding-closure] "
        f"route_only_skills={len(route_only_skill_ids)} "
        f"cache_hits={cache_hits} new_embeddings={embedded_count} "
        f"total_records={len(store.rows)}\n"
    )
    sys.stderr.flush()
    if journal_path is not None:
        _clear_route_only_embedding_journal(journal_path)
    return repaired, manifest


def _production_dependencies(
    config: BuildConfig,
    protocol: BuildProtocol,
    runtime_tuning: BuildRuntimeTuning,
) -> BuildDependencies:
    llm = LLMConfig.from_env(
        env_path=config.env_file,
        model=protocol.provider_model,
        reasoning_effort=protocol.reasoning_effort,
    )
    llm.timeout = runtime_tuning.llm_timeout_seconds
    embedding = ApiEmbeddingProvider.from_env(
        env_path=config.env_file,
        model_id=protocol.embedding_model,
        dimension=protocol.embedding_dimension,
    )
    embedding.batch_size = runtime_tuning.embedding_batch_size
    embedding.concurrency = runtime_tuning.embedding_concurrency
    embedding.timeout = runtime_tuning.embedding_timeout_seconds
    embedding.max_retries = runtime_tuning.embedding_max_retries
    return BuildDependencies(
        contract_extractor=LargeScaleContractExtractor(config=llm),
        relation_judge=LargeScaleRelationJudge(config=llm),
        cycle_adjudicator=LargeScaleCycleAdjudicator(
            config=llm,
            transport_max_retries=runtime_tuning.llm_max_retries,
            retry_backoff_seconds=runtime_tuning.llm_retry_backoff_seconds,
        ),
        embedding_provider=embedding,
        contract_job_options=_job_options(
            runtime_tuning,
            concurrency=runtime_tuning.contract_llm_concurrency,
        ),
        relation_job_options=_job_options(
            runtime_tuning,
            concurrency=runtime_tuning.relation_llm_concurrency,
        ),
    )


def _validate_supplied_build_input(
    prepared: PreparedCorpus,
    skills: tuple[SkillNode, ...],
    *,
    definition: GraphDefinition,
) -> tuple[PreparedCorpus, list[SkillNode]]:
    if not isinstance(prepared, PreparedCorpus) or prepared.definition != definition:
        raise ValueError("supplied prepared corpus does not match the graph definition")
    if prepared.root.is_symlink() or not prepared.root.is_dir():
        raise ValueError("supplied prepared corpus root must be a non-symlink directory")
    if not isinstance(skills, tuple) or any(not isinstance(skill, SkillNode) for skill in skills):
        raise ValueError("supplied skill_nodes must be a tuple of SkillNode values")
    identities = tuple(sorted((skill.id, skill.content_hash) for skill in skills))
    if len(identities) != len({skill_id for skill_id, _digest in identities}):
        raise ValueError("supplied skill_nodes contain duplicate Skill IDs")
    if identities != prepared.nodes:
        raise ValueError("supplied skill_nodes do not match the prepared corpus")
    for skill in skills:
        digest = hashlib.sha256(skill.raw_text.encode("utf-8")).hexdigest()
        if digest != skill.content_hash:
            raise ValueError(f"supplied Skill source digest mismatch: {skill.id}")
    return prepared, sorted(skills, key=lambda skill: skill.id)


def _job_options(
    runtime_tuning: BuildRuntimeTuning,
    *,
    concurrency: int,
) -> LLMJobOptions:
    return LLMJobOptions(
        concurrency=concurrency,
        batch_size=None,
        max_retries=runtime_tuning.llm_max_retries,
        retry_backoff_seconds=runtime_tuning.llm_retry_backoff_seconds,
        rate_limit_per_minute=runtime_tuning.llm_rate_limit_per_minute,
        progress_every=runtime_tuning.llm_progress_every,
        checkpoint_interval=runtime_tuning.llm_checkpoint_interval,
        circuit_breaker_threshold=runtime_tuning.llm_circuit_breaker_threshold,
    )


def _cycle_projection_options(
    runtime_tuning: BuildRuntimeTuning,
) -> CycleProjectionOptions:
    maximum = runtime_tuning.cycle_llm_concurrency
    tiers = tuple(dict.fromkeys((min(192, maximum), min(256, maximum), maximum)))
    return CycleProjectionOptions(
        concurrency_tiers=tiers,
        rate_limit_per_minute=runtime_tuning.llm_rate_limit_per_minute,
    )


def _validate_dependencies(
    dependencies: BuildDependencies,
    protocol: BuildProtocol,
    runtime_tuning: BuildRuntimeTuning,
) -> None:
    if dependencies.contract_extractor.model_id != protocol.provider_model:
        raise ValueError("contract extractor model does not match the formal protocol")
    if dependencies.relation_judge.model_id != protocol.provider_model:
        raise ValueError("relation judge model does not match the formal protocol")
    if dependencies.cycle_adjudicator.model_id != protocol.provider_model:
        raise ValueError("cycle adjudicator model does not match the formal protocol")
    if (
        dependencies.cycle_adjudicator.transport_max_retries != runtime_tuning.llm_max_retries
        or dependencies.cycle_adjudicator.retry_backoff_seconds
        != runtime_tuning.llm_retry_backoff_seconds
    ):
        raise ValueError("cycle adjudicator transport does not match runtime tuning")
    embedding = dependencies.embedding_provider
    expected = {
        "model_id": protocol.embedding_model,
        "dimension": protocol.embedding_dimension,
        "batch_size": runtime_tuning.embedding_batch_size,
        "concurrency": runtime_tuning.embedding_concurrency,
        "timeout": runtime_tuning.embedding_timeout_seconds,
        "max_retries": runtime_tuning.embedding_max_retries,
    }
    if {key: getattr(embedding, key, None) for key in expected} != expected:
        raise ValueError("embedding provider does not match protocol and runtime tuning")
    expected_transport = {
        "max_retries": runtime_tuning.llm_max_retries,
        "retry_backoff_seconds": runtime_tuning.llm_retry_backoff_seconds,
        "rate_limit_per_minute": runtime_tuning.llm_rate_limit_per_minute,
        "progress_every": runtime_tuning.llm_progress_every,
        "checkpoint_interval": runtime_tuning.llm_checkpoint_interval,
        "circuit_breaker_threshold": runtime_tuning.llm_circuit_breaker_threshold,
    }
    for label, options, concurrency in (
        (
            "contract",
            dependencies.contract_job_options,
            runtime_tuning.contract_llm_concurrency,
        ),
        (
            "relation",
            dependencies.relation_job_options,
            runtime_tuning.relation_llm_concurrency,
        ),
    ):
        normalized = options.normalized()
        if normalized.concurrency != concurrency or normalized.batch_size != concurrency * 4:
            raise ValueError(f"{label} LLM queue does not match runtime tuning")
        if {key: getattr(normalized, key) for key in expected_transport} != expected_transport:
            raise ValueError(f"{label} LLM transport does not match runtime tuning")


def _initialize_cache_seed(
    config: BuildConfig,
    prepared: PreparedCorpus,
    work: Path,
    protocol: BuildProtocol,
) -> CacheSeedReport | None:
    report_path = work / "reports" / "cache_seed.json"
    if config.graph is GraphKind.G_SR:
        return None
    if report_path.exists():
        try:
            return validate_seeded_cache_snapshot(
                config.cache_snapshot,
                work,
                expected_source_build_id=config.parent_build_id,
                target_skill_ids={skill_id for skill_id, _content_hash in prepared.nodes},
                protocol=protocol,
            )
        except CacheSnapshotError as exc:
            raise ResumeError(f"seeded cache validation failed: {exc}") from exc
    return seed_cache_snapshot(
        config.cache_snapshot,
        work,
        expected_source_build_id=config.parent_build_id,
        protocol=protocol,
    )


def _build_request(
    config: BuildConfig,
    prepared: PreparedCorpus,
    protocol: BuildProtocol,
    snapshot_sha256: str | None,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "graph": config.graph.value,
        "build_id": config.build_id,
        "corpus_manifest_sha256": prepared.manifest_sha256,
        "build_records_sha256": prepared.build_records_sha256,
        "protocol": protocol.to_dict(),
        "parent_build_id": config.parent_build_id,
        "cache_snapshot_sha256": snapshot_sha256,
    }


def _validate_existing_request(root: Path, expected: dict[str, Any]) -> None:
    if root.is_symlink() or not root.is_dir():
        raise ResumeError("graph workspace must be a non-symlink directory")
    actual = read_json_object(root / "build_request.json", label="build request")
    if actual != expected:
        raise ResumeError("graph workspace build request does not match")
    state = read_json_object(root / "build_state.json", label="build state")
    if state != {"state": "ready", "stage": "complete", "build_id": expected["build_id"]}:
        raise ResumeError("final graph workspace is not ready")


def _validate_published_request(
    root: Path,
    config: PublishedBuildConfig,
    prepared: PreparedCorpus,
    protocol: BuildProtocol,
) -> None:
    if root.is_symlink() or not root.is_dir():
        raise ResumeError("graph workspace must be a non-symlink directory")
    request = read_json_object(root / "build_request.json", label="build request")
    fields = {
        "schema_version",
        "graph",
        "build_id",
        "corpus_manifest_sha256",
        "build_records_sha256",
        "protocol",
        "parent_build_id",
        "cache_snapshot_sha256",
    }
    if set(request) != fields or request.get("schema_version") != 1:
        raise ResumeError("published graph build request is not canonical")
    expected = {
        "graph": config.graph.value,
        "build_id": config.build_id,
        "corpus_manifest_sha256": prepared.manifest_sha256,
        "build_records_sha256": prepared.build_records_sha256,
        "protocol": protocol.to_dict(),
    }
    if any(request.get(key) != value for key, value in expected.items()):
        raise ResumeError("published graph build request does not match")
    parent = request["parent_build_id"]
    snapshot = request["cache_snapshot_sha256"]
    if config.graph is GraphKind.G_SR:
        if parent is not None or snapshot is not None:
            raise ResumeError("published G_SR may not declare a parent cache")
    elif (
        not isinstance(parent, str)
        or _SAFE_COMPONENT.fullmatch(parent) is None
        or not isinstance(snapshot, str)
        or re.fullmatch(r"sha256:[0-9a-f]{64}", snapshot) is None
    ):
        raise ResumeError("published G_SB parent cache provenance is invalid")
    state = read_json_object(root / "build_state.json", label="build state")
    if state != {"state": "ready", "stage": "complete", "build_id": config.build_id}:
        raise ResumeError("published graph workspace is not ready")


def _validate_resumable_work(
    root: Path,
    expected: dict[str, Any],
    protocol: BuildProtocol,
) -> str:
    if root.is_symlink() or not root.is_dir():
        raise ResumeError("working graph must be a non-symlink directory")
    actual = read_json_object(root / "build_request.json", label="build request")
    if actual != expected:
        raise ResumeError("working graph build request does not match")
    state = read_json_object(root / "build_state.json", label="build state")
    ready_state = {"state": "ready", "stage": "complete", "build_id": expected["build_id"]}
    if state == ready_state:
        return "ready"
    if (
        state.get("state") not in {"building", "failed"}
        or state.get("build_id") != expected["build_id"]
    ):
        raise ResumeError("working graph is not in a resumable state")
    cache_seed_path = root / "reports" / "cache_seed.json"
    if expected["graph"] == GraphKind.G_SB.value:
        if cache_seed_path.is_symlink() or not cache_seed_path.is_file():
            raise ResumeError("G_SB resume requires a canonical cache seed report")
        for relative in (
            "cache/contracts.json",
            "cache/relation_decisions.json",
            "graph/embeddings.json",
            "graph/embeddings.npy",
        ):
            path = root / relative
            if path.is_symlink() or not path.is_file():
                raise ResumeError(f"seeded cache artifact is missing: {relative}")
    elif cache_seed_path.exists() or cache_seed_path.is_symlink():
        raise ResumeError("G_SR workspaces may not contain a cache seed report")
    attempts = _load_runtime_attempts(root / "reports" / "runtime_attempts.jsonl")
    checkpoint_interval = (
        DEFAULT_RUNTIME_TUNING.llm_checkpoint_interval
        if not attempts
        else attempts[-1]["runtime_tuning"]["llm_checkpoint_interval"]
    )
    _validate_optional_checkpoint(
        root / "cache" / "contracts.json",
        interval=checkpoint_interval,
    )
    _validate_optional_checkpoint(
        root / "cache" / "relation_decisions.json",
        interval=checkpoint_interval,
    )
    embedding_path = root / "graph" / "embeddings.json"
    matrix_path = root / "graph" / "embeddings.npy"
    if embedding_path.exists() or embedding_path.is_symlink():
        if embedding_path.is_symlink():
            raise ResumeError("resume binary embedding metadata may not be a symlink")
        try:
            load_binary_embedding_store(
                embedding_path,
                expected_model_id=protocol.embedding_model,
                expected_dimension=protocol.embedding_dimension,
            )
        except BinaryEmbeddingStoreError as exc:
            try:
                _validate_recoverable_route_only_embedding_publication(Workspace(root))
            except CandidateCheckpointError:
                raise ResumeError(f"resume binary embedding cache is incompatible: {exc}") from exc
    elif matrix_path.exists() or matrix_path.is_symlink():
        raise ResumeError("resume binary embedding matrix has no metadata")
    return str(state["state"])


def _validate_optional_checkpoint(path: Path, *, interval: int) -> None:
    checkpoint_dir = path.with_name(f"{path.stem}.checkpoints")
    if not path.exists() and not checkpoint_dir.exists():
        return
    JsonObjectCheckpointCache(path, interval=interval).load()


def _record_runtime_attempt(
    path: Path,
    *,
    resume: bool,
    runtime_tuning: BuildRuntimeTuning,
) -> int:
    attempts = _load_runtime_attempts(path)
    attempts.append(
        {
            "schema_version": 2,
            "attempt": len(attempts) + 1,
            "resume": resume,
            "runtime_tuning": runtime_tuning.to_dict(),
            "cycle_projection": {
                "strategy_version": CYCLE_PROJECTION_STRATEGY_VERSION,
                "checkpoint_schema_version": CYCLE_CHECKPOINT_SCHEMA_VERSION,
            },
        }
    )
    atomic_write_jsonl(path, attempts)
    return len(attempts)


def _load_runtime_attempts(path: Path) -> list[dict[str, Any]]:
    if not path.exists() and not path.is_symlink():
        return []
    attempts = list(iter_jsonl(path, label="runtime attempts"))
    fields = {
        "schema_version",
        "attempt",
        "resume",
        "runtime_tuning",
        "cycle_projection",
    }
    tuning_fields = set(DEFAULT_RUNTIME_TUNING.to_dict())
    expected_cycle_projection = {
        "strategy_version": CYCLE_PROJECTION_STRATEGY_VERSION,
        "checkpoint_schema_version": CYCLE_CHECKPOINT_SCHEMA_VERSION,
    }
    for expected_attempt, payload in enumerate(attempts, start=1):
        tuning = payload.get("runtime_tuning")
        if (
            payload.get("schema_version") != 2
            or set(payload) != fields
            or payload.get("attempt") != expected_attempt
            or not isinstance(payload.get("resume"), bool)
            or not isinstance(tuning, dict)
            or set(tuning) != tuning_fields
            or payload.get("cycle_projection") != expected_cycle_projection
        ):
            raise ResumeError("runtime attempt history is not canonical")
        try:
            normalized = BuildRuntimeTuning(**tuning)
        except (TypeError, ValueError) as exc:
            raise ResumeError("runtime attempt history contains invalid tuning") from exc
        if normalized.to_dict() != tuning:
            raise ResumeError("runtime attempt tuning is not canonical")
    return attempts


def _compact_resume_checkpoints(root: Path) -> None:
    attempts = _load_runtime_attempts(root / "reports" / "runtime_attempts.jsonl")
    if not attempts:
        return
    interval = attempts[-1]["runtime_tuning"]["llm_checkpoint_interval"]
    for relative in ("cache/contracts.json", "cache/relation_decisions.json"):
        path = root / relative
        checkpoint_dir = path.with_name(f"{path.stem}.checkpoints")
        if not checkpoint_dir.exists():
            continue
        cache = JsonObjectCheckpointCache(path, interval=interval)
        cache.load()
        cache.compact()


def _reset_derived_outputs(root: Path) -> None:
    for relative, label in (
        (
            f"cache/{_ROUTE_ONLY_EMBEDDING_JOURNAL}",
            "route-only embedding journal",
        ),
        ("reports/candidate_scale.json", "candidate scale report"),
    ):
        _discard_atomic_staging(root / relative, label=label)
    try:
        discard_unpublished_binary_embedding_staging(root / "graph" / "embeddings.json")
    except BinaryEmbeddingStoreError as exc:
        raise ResumeError(f"cannot discard interrupted embedding staging: {exc}") from exc
    try:
        discard_uncommitted_candidate_checkpoint(root / "cache")
    except CandidateCheckpointError as exc:
        raise ResumeError(f"cannot discard interrupted candidate staging: {exc}") from exc
    _candidate_rows, candidate_manifest = candidate_checkpoint_paths(root / "cache")
    preserve_bm25 = candidate_manifest.is_file() and not candidate_manifest.is_symlink()
    for relative in (
        "graph/graph.json",
        "graph/registry.jsonl",
        "graph/contracts.jsonl",
        "graph/relation_decisions.jsonl",
        "graph/bm25.sqlite-wal",
        "graph/bm25.sqlite-shm",
        "reports/build_summary.json",
    ):
        (root / relative).unlink(missing_ok=True)
    if not preserve_bm25:
        (root / "graph" / "bm25.sqlite").unlink(missing_ok=True)
    wiki = root / "wiki"
    if wiki.exists():
        shutil.rmtree(wiki)
    wiki.mkdir(parents=True)


def _discard_atomic_staging(path: Path, *, label: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    if not temporary.exists() and not temporary.is_symlink():
        return
    if temporary.is_symlink() or not temporary.is_file():
        raise ResumeError(f"{label} staging must be a regular file")
    temporary.unlink()


def _candidate_checkpoint_identity(
    root: Path,
    contracts: dict[str, Any],
) -> CandidateCheckpointIdentity | None:
    required = {
        "build_request": root / "build_request.json",
        "bm25": root / "graph" / "bm25.sqlite",
        "embedding_metadata": root / "graph" / "embeddings.json",
        "embedding_matrix": root / "graph" / "embeddings.npy",
    }
    if not all(path.is_file() and not path.is_symlink() for path in required.values()):
        return None
    request = read_json_object(required["build_request"], label="build request")
    return CandidateCheckpointIdentity(
        build_request_sha256=canonical_json_sha256(request),
        contracts_sha256=canonical_json_sha256(
            [contracts[skill_id].to_dict() for skill_id in sorted(contracts)]
        ),
        bm25_sha256=file_sha256(required["bm25"]),
        embedding_metadata_sha256=file_sha256(required["embedding_metadata"]),
        embedding_matrix_sha256=file_sha256(required["embedding_matrix"]),
    )


def _allowed_relation_cache_orphans(config: BuildConfig) -> frozenset[str]:
    if config.graph is GraphKind.G_SR:
        return frozenset()
    if config.cache_snapshot is None:
        raise ResumeError("G_SB relation cache requires its parent snapshot")
    path = config.cache_snapshot / "cache" / "relation_decisions.json"
    if path.is_symlink() or not path.is_file():
        raise ResumeError("G_SB relation cache snapshot is missing or unsafe")
    payload = read_json_object(path, label="G_SB parent relation cache")
    if any(not isinstance(value, dict) for value in payload.values()):
        raise ResumeError("G_SB parent relation cache must map keys to objects")
    return frozenset(payload)


def _recover_ready_publication(
    config: BuildConfig,
    prepared: PreparedCorpus,
    work: Path,
    final: Path,
    validator: FormalValidator,
    protocol: BuildProtocol,
) -> dict[str, Any]:
    generic = validate_graph_contents(
        work,
        prepared=prepared,
        build_id=config.build_id,
        protocol=protocol,
    )
    validator(work, config, prepared)
    summary = read_json_object(work / "reports" / "build_summary.json", label="build summary")
    summary["validation"] = generic
    atomic_write_json(work / "reports" / "build_summary.json", summary)
    _freeze_workspace(work)
    _publish_workspace(work, final)
    return summary


def _formal_validator(
    workspace: Path,
    config: BuildConfig | PublishedBuildConfig,
    prepared: PreparedCorpus,
) -> Any:
    if config.graph is GraphKind.G_SB:
        from skillfabric_experiments.skillsbench.corpus import load_corpus_manifest
        from skillfabric_experiments.skillsbench.graph import validate_graph_workspace

        return validate_graph_workspace(
            workspace,
            config.build_id,
            load_corpus_manifest(prepared.root / "corpus.json"),
        )
    from skillfabric_experiments.skillrouter.graph import validate_graph_workspace
    from skillfabric_experiments.skillrouter.identity import load_identity_map

    identities = load_identity_map(config.corpus_root)
    return validate_graph_workspace(workspace, identities)


def _report_dict(report: Any) -> Any:
    to_dict = getattr(report, "to_dict", None)
    return to_dict() if callable(to_dict) else report


def _write_state(
    root: Path,
    config: BuildConfig,
    *,
    state: str,
    stage: str,
) -> None:
    atomic_write_json(
        root / "build_state.json",
        {"state": state, "stage": stage, "build_id": config.build_id},
    )


def _write_failure(root: Path, config: BuildConfig, error: Exception) -> None:
    root.mkdir(parents=True, exist_ok=True)
    payload = {
        "state": "failed",
        "failed_stage": _current_stage(root),
        "build_id": config.build_id,
        "error_type": type(error).__name__,
        "error": _safe_error(error),
    }
    atomic_write_json(root / "build_state.json", payload)
    atomic_write_json(root / "status.json", payload)


def _current_stage(root: Path) -> str:
    try:
        state = read_json_object(root / "build_state.json", label="build state")
    except (FileNotFoundError, ValueError):
        return "initialization"
    stage = state.get("stage")
    return stage if isinstance(stage, str) and stage else "initialization"


def _safe_error(error: Exception, *, limit: int = 500) -> str:
    text = " ".join(str(error).split())
    text = re.sub(r"(?i)\bsk-[a-z0-9._-]+", "[redacted]", text)
    text = re.sub(
        r"(?i)\bbearer\s+[a-z0-9._~+/-]+",
        "Bearer [redacted]",
        text,
    )
    text = re.sub(
        r"(?i)\b(api[_-]?key|token|authorization)\s*[:=]\s*\S+",
        r"\1=[redacted]",
        text,
    )
    return text[:limit]


def _freeze_workspace(root: Path) -> None:
    runs = root / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    for path in sorted(root.rglob("*"), reverse=True):
        if path == runs or runs in path.parents:
            continue
        if path.is_file():
            path.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        elif path.is_dir():
            path.chmod(
                stat.S_IRUSR
                | stat.S_IXUSR
                | stat.S_IRGRP
                | stat.S_IXGRP
                | stat.S_IROTH
                | stat.S_IXOTH
            )
    runs.chmod(stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)


def _make_workspace_writable(root: Path) -> None:
    if not root.exists():
        return
    for path in (root, *root.rglob("*")):
        if path.is_symlink():
            continue
        if path.is_dir():
            path.chmod(path.stat().st_mode | stat.S_IWUSR | stat.S_IXUSR)
        elif path.is_file():
            path.chmod(path.stat().st_mode | stat.S_IWUSR)


def _discard_build_workspace(path: Path, *, label: str) -> None:
    if path.is_symlink():
        raise ResumeError(f"{label} may not be a symlink")
    if not path.exists():
        return
    if not path.is_dir():
        raise ResumeError(f"{label} must be a directory")
    _existing_nonsymlink_ancestor(path, label=label)
    _make_workspace_writable(path)
    shutil.rmtree(path)


def _publish_workspace(work: Path, final: Path) -> None:
    if final.exists() or final.is_symlink():
        raise ResumeError("final graph workspace appeared during publication")
    final.parent.mkdir(parents=True, exist_ok=True)
    if work.stat().st_dev != final.parent.stat().st_dev:
        raise ResumeError("working and final graph roots must be on the same filesystem")
    work.replace(final)


def _validate_publication_filesystem(work: Path, final: Path) -> None:
    """Reject a build that cannot finish with one atomic directory rename."""

    work_ancestor = _existing_nonsymlink_ancestor(work.parent, label="working graph root")
    final_ancestor = _existing_nonsymlink_ancestor(final.parent, label="final graph root")
    if work_ancestor.stat().st_dev != final_ancestor.stat().st_dev:
        raise ResumeError("working and final graph roots must be on the same filesystem")


def _existing_nonsymlink_ancestor(path: Path, *, label: str) -> Path:
    candidate = path.absolute()
    while not candidate.exists() and not candidate.is_symlink():
        parent = candidate.parent
        if parent == candidate:
            raise ResumeError(f"{label} has no existing ancestor")
        candidate = parent
    for component in (candidate, *candidate.parents):
        if component.is_symlink():
            raise ResumeError(f"{label} may not traverse a symlink: {component}")
    if not candidate.is_dir():
        raise ResumeError(f"{label} ancestor must be a directory: {candidate}")
    return candidate


__all__ = [
    "DEFAULT_STAGES",
    "BuildConfig",
    "BuildDependencies",
    "BuildResult",
    "BuildStages",
    "PublishedBuildConfig",
    "ResumeError",
    "run_build",
    "validate_published_workspace",
]

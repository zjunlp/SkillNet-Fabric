from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from skillfabric_experiments.core.settings import ConfigView
from skillfabric_experiments.core.values import require_safe_component, resolve_path


@dataclass(frozen=True, slots=True)
class GraphBuildSettings:
    graph: str
    build_id: str
    parent_build_id: str | None
    cache_snapshot: Path | None
    publish_cache_snapshot: bool
    resume: bool
    rebuild: bool
    corpus_root: Path
    manifest_root: Path
    graph_root: Path
    work_root: Path
    snapshot_root: Path
    env_file: Path
    builder_model: str
    provider_model: str
    reasoning_effort: str
    candidate_top_k: int
    relation_max_pairs: int
    relation_max_prompt_tokens: int
    embedding_model: str
    embedding_dimension: int
    embedding_batch_size: int
    embedding_concurrency: int
    embedding_timeout_seconds: float
    embedding_max_retries: int
    contract_llm_concurrency: int
    relation_llm_concurrency: int
    cycle_llm_concurrency: int
    llm_timeout_seconds: float
    llm_max_retries: int
    llm_retry_backoff_seconds: float
    llm_rate_limit_per_minute: float
    llm_progress_every: int
    llm_checkpoint_interval: int
    llm_circuit_breaker_threshold: int
    faiss_threads: int
    faiss_query_batch_rows: int
    bm25_workers: int
    resource_min_available_memory_gib: float

    @classmethod
    def from_profile(
        cls,
        profile: Mapping[str, Any],
        *,
        experiment_root: str | Path,
        build_id: str,
        parent_build_id: str | None = None,
        cache_snapshot: str | Path | None = None,
        resume: bool = False,
        rebuild: bool = False,
    ) -> GraphBuildSettings:
        root = resolve_path(experiment_root, "experiment root")
        config = ConfigView(profile)
        graph = config.section("graph")
        builder = config.section("builder")
        embedding = config.section("embedding")
        runtime = config.section("runtime")
        paths = config.section("paths")
        snapshot_root = paths.path("snapshot_root", base=root)
        graph_id = graph.text("id")
        if graph_id not in {"G_SR", "G_SB"}:
            raise ValueError("graph.id must be G_SR or G_SB")
        resolved_build_id = require_safe_component(build_id, "build_id")
        if not isinstance(resume, bool) or not isinstance(rebuild, bool):
            raise ValueError("resume and rebuild must be booleans")
        if resume and rebuild:
            raise ValueError("resume and rebuild are mutually exclusive")
        requires_parent = graph.boolean("requires_parent")
        if requires_parent:
            if parent_build_id is None:
                raise ValueError("this graph requires a parent build")
            resolved_parent = require_safe_component(
                parent_build_id,
                "parent_build_id",
            )
            resolved_snapshot = (
                snapshot_root / "G_SR" / resolved_parent
                if cache_snapshot is None
                else resolve_path(
                    cache_snapshot,
                    "cache snapshot",
                    base=root,
                )
            )
        else:
            if parent_build_id is not None or cache_snapshot is not None:
                raise ValueError("this graph does not accept parent build inputs")
            resolved_parent = None
            resolved_snapshot = None

        return cls(
            graph=graph_id,
            build_id=resolved_build_id,
            parent_build_id=resolved_parent,
            cache_snapshot=resolved_snapshot,
            publish_cache_snapshot=graph.boolean("publish_cache_snapshot"),
            resume=resume,
            rebuild=rebuild,
            corpus_root=paths.path("corpus_root", base=root),
            manifest_root=paths.path("manifest_root", base=root),
            graph_root=paths.path("graph_root", base=root),
            work_root=paths.path("work_root", base=root),
            snapshot_root=snapshot_root,
            env_file=paths.path("env_file", base=root),
            builder_model=builder.text("model"),
            provider_model=builder.text("provider_model"),
            reasoning_effort=builder.text("reasoning_effort"),
            candidate_top_k=builder.integer("candidate_top_k", minimum=1),
            relation_max_pairs=builder.integer(
                "relation_max_pairs",
                minimum=1,
            ),
            relation_max_prompt_tokens=builder.integer(
                "relation_max_prompt_tokens",
                minimum=1,
            ),
            embedding_model=embedding.text("model"),
            embedding_dimension=embedding.integer("dimension", minimum=1),
            embedding_batch_size=embedding.integer(
                "batch_size",
                minimum=1,
            ),
            embedding_concurrency=embedding.integer(
                "concurrency",
                minimum=1,
            ),
            embedding_timeout_seconds=embedding.number(
                "timeout_seconds",
                minimum=0,
            ),
            embedding_max_retries=embedding.integer(
                "max_retries",
                minimum=0,
            ),
            contract_llm_concurrency=runtime.integer(
                "contract_llm_concurrency",
                minimum=1,
            ),
            relation_llm_concurrency=runtime.integer(
                "relation_llm_concurrency",
                minimum=1,
            ),
            cycle_llm_concurrency=runtime.integer(
                "cycle_llm_concurrency",
                minimum=1,
            ),
            llm_timeout_seconds=runtime.number(
                "llm_timeout_seconds",
                minimum=0,
            ),
            llm_max_retries=runtime.integer(
                "llm_max_retries",
                minimum=0,
            ),
            llm_retry_backoff_seconds=runtime.number(
                "llm_retry_backoff_seconds",
                minimum=0,
            ),
            llm_rate_limit_per_minute=runtime.number(
                "llm_rate_limit_per_minute",
                minimum=0,
            ),
            llm_progress_every=runtime.integer(
                "llm_progress_every",
                minimum=1,
            ),
            llm_checkpoint_interval=runtime.integer(
                "llm_checkpoint_interval",
                minimum=1,
            ),
            llm_circuit_breaker_threshold=runtime.integer(
                "llm_circuit_breaker_threshold",
                minimum=1,
            ),
            faiss_threads=runtime.integer("faiss_threads", minimum=1),
            faiss_query_batch_rows=runtime.integer(
                "faiss_query_batch_rows",
                minimum=1,
            ),
            bm25_workers=runtime.integer("bm25_workers", minimum=1),
            resource_min_available_memory_gib=runtime.number(
                "resource_min_available_memory_gib",
                minimum=0,
            ),
        )

    @property
    def final_workspace(self) -> Path:
        return self.graph_root / self.graph

    @property
    def working_workspace(self) -> Path:
        return self.work_root / self.graph / self.build_id

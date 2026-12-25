"""SkillFabric facade with experiment-owned embedding retrieval."""

from __future__ import annotations

import json
from threading import Lock
from typing import Any

from skillfabric import SkillFabric
from skillfabric.indexing.embeddings import EmbeddingProvider
from skillfabric.router.config import RouterConfig, RouterSdkRuntime
from skillfabric.router.expansion import expand_semantic_candidates
from skillfabric.router.models import (
    RouterBundle,
    RouterBundleConfig,
    RouteResult,
    RouterSkillCandidate,
)
from skillfabric.router.traces import _create_trace_dir, _new_trace_id
from skillfabric.runtime.defaults import default_router_options
from skillfabric.storage import Workspace, atomic_write_text
from skillfabric.wiki.explorer.agent import WikiExplorerConfig, explore_task_wiki
from skillfabric.wiki.explorer.backends.base import WikiExplorerBackend
from skillfabric.wiki.explorer.validation import route_from_skill_package
from skillfabric.wiki.loader import WikiSource, load_wiki_source
from skillfabric.wiki.task_wiki import materialize_task_wiki

from skillfabric_experiments.core.retrieval import retrieve_seed_candidates

_SOURCE_ARTIFACTS = (
    "status.json",
    "graph/graph.json",
    "graph/registry.jsonl",
    "graph/contracts.jsonl",
)
_SOURCE_CACHE: dict[tuple[str, tuple[tuple[str, int, int, int, int], ...]], WikiSource] = {}
_SOURCE_CACHE_LOCK = Lock()


class ExperimentFabric(SkillFabric):
    """Route queries with experiment-specific retrieval and selection limits."""

    augment_similar = False

    def route(
        self,
        query: str,
        *,
        explorer_backend: WikiExplorerBackend | None = None,
        **overrides: Any,
    ) -> RouteResult:
        defaults = default_router_options()
        sdk_runtime = overrides.pop("sdk_runtime", None)
        embedding_provider = overrides.pop("embedding_provider", None)
        required_selected_skills = overrides.pop("required_selected_skills", None)
        config = RouterConfig(
            workspace=self.workspace.root,
            query=query,
            env_file=overrides.pop("env_file", self.env_file),
            max_selected_skills=overrides.pop(
                "max_selected_skills",
                defaults.max_selected_skills,
            ),
            seed_limit=overrides.pop("seed_limit", defaults.seed_limit),
            expanded_limit=overrides.pop("expanded_limit", defaults.expanded_limit),
            max_depth=overrides.pop("max_depth", defaults.max_depth),
            trace_id=overrides.pop("trace_id", None),
            explorer_model=overrides.pop("explorer_model", None),
            explorer_reasoning_effort=overrides.pop("explorer_reasoning_effort", None),
            explorer_max_turns=overrides.pop(
                "explorer_max_turns",
                defaults.explorer_max_turns,
            ),
            explorer_load_timeout_ms=overrides.pop(
                "explorer_load_timeout_ms",
                defaults.explorer_load_timeout_ms,
            ),
            explorer_timeout_seconds=overrides.pop(
                "explorer_timeout_seconds",
                defaults.explorer_timeout_seconds,
            ),
            explorer_max_attempts=overrides.pop(
                "explorer_max_attempts",
                defaults.explorer_max_attempts,
            ),
            explorer_retry_delay_seconds=overrides.pop(
                "explorer_retry_delay_seconds",
                defaults.explorer_retry_delay_seconds,
            ),
        )
        if overrides:
            raise TypeError(f"unsupported route option(s): {', '.join(sorted(overrides))}")
        return _route_task(
            config,
            sdk_runtime=sdk_runtime,
            embedding_provider=embedding_provider,
            explorer_backend=explorer_backend,
            required_selected_skills=required_selected_skills,
            augment_similar=self.augment_similar,
        )


class AgentSkillOSFabric(ExperimentFabric):
    """Make similar skills selectable after graph expansion."""

    augment_similar = True


def _route_task(
    config: RouterConfig,
    *,
    sdk_runtime: RouterSdkRuntime | None,
    embedding_provider: EmbeddingProvider | None,
    explorer_backend: WikiExplorerBackend | None,
    required_selected_skills: int | None = None,
    augment_similar: bool = False,
) -> RouteResult:
    if sdk_runtime is not None and explorer_backend is not None:
        raise TypeError("sdk_runtime and explorer_backend cannot be used together")
    if not isinstance(config.query, str) or not config.query.strip():
        raise ValueError("route query must be a non-empty string")
    workspace = Workspace(config.workspace)
    workspace.ensure()
    trace_id = config.trace_id or _new_trace_id(config.query)
    trace_dir = _create_trace_dir(workspace.runs_dir, trace_id)
    atomic_write_text(
        trace_dir / "query.json",
        json.dumps({"query": config.query}, ensure_ascii=False, indent=2) + "\n",
    )
    source = _load_cached_wiki_source(workspace)
    bundle = _build_router_bundle(
        config, workspace, embedding_provider, source=source, augment_similar=augment_similar
    )
    if augment_similar:
        bundle = selection_bundle(bundle)
    task_wiki = materialize_task_wiki(
        workspace,
        bundle,
        trace_dir=trace_dir,
        wiki_source=source,
    )
    explorer_run = explore_task_wiki(
        WikiExplorerConfig(
            env_file=config.env_file,
            max_selected_skills=config.max_selected_skills,
            model=config.explorer_model,
            reasoning_effort=config.explorer_reasoning_effort,
            max_turns=config.explorer_max_turns,
            load_timeout_ms=config.explorer_load_timeout_ms,
            execution_timeout_seconds=config.explorer_timeout_seconds,
            max_attempts=config.explorer_max_attempts,
            retry_delay_seconds=config.explorer_retry_delay_seconds,
        ),
        query=config.query,
        task_wiki_root=task_wiki.root,
        trace_dir=trace_dir,
        sdk_runtime=sdk_runtime,
        backend=explorer_backend,
    )
    validation = explorer_run.validation
    if not validation.valid:
        raise ValueError("; ".join(validation.errors) or "invalid SkillPackage")
    if required_selected_skills is not None:
        if (
            isinstance(required_selected_skills, bool)
            or not isinstance(required_selected_skills, int)
            or required_selected_skills < 0
            or required_selected_skills > config.max_selected_skills
        ):
            raise ValueError(
                "required_selected_skills must be a non-negative integer no greater than "
                "max_selected_skills"
            )
        selected_count = len(explorer_run.package.selected_skills)
        if selected_count != required_selected_skills:
            raise ValueError(
                f"selected skill count {selected_count} does not match "
                f"required_selected_skills={required_selected_skills}"
            )
    result = route_from_skill_package(explorer_run.package, bundle)
    atomic_write_text(
        trace_dir / "route.json",
        json.dumps(result.to_dict(), ensure_ascii=False, indent=2) + "\n",
    )
    return result


def _build_router_bundle(
    config: RouterConfig,
    workspace: Workspace,
    embedding_provider: EmbeddingProvider | None,
    *,
    source: WikiSource | None = None,
    augment_similar: bool = False,
) -> RouterBundle:
    if source is None:
        source = _load_cached_wiki_source(workspace)
    seeds = retrieve_seed_candidates(
        workspace,
        config.query,
        source.skills,
        limit=config.seed_limit,
        env_file=config.env_file,
        embedding_provider=embedding_provider,
    )
    expanded = expand_semantic_candidates(
        seeds,
        source.core_edges,
        source.skills,
        max_depth=config.max_depth,
        limit=config.expanded_limit,
        augment_similar=augment_similar,
    )
    context_ids = {candidate.skill_id for candidate in expanded.candidates}
    context_ids.update(alternative.skill_id for alternative in expanded.alternatives)
    graph_edges = tuple(
        sorted(
            (
                edge
                for edge in source.core_edges
                if edge.source in context_ids
                and edge.target in context_ids
                and not (augment_similar and edge.type == "similar_to")
            ),
            key=lambda edge: (edge.type, edge.source, edge.target),
        )
    )
    return RouterBundle(
        query=config.query,
        selected_skills=expanded.candidates,
        graph_edges=graph_edges,
        alternatives=expanded.alternatives,
    )


def clear_workspace_source_cache() -> None:
    """Clear process-local graph source snapshots between isolated workspaces."""

    with _SOURCE_CACHE_LOCK:
        _SOURCE_CACHE.clear()


def _load_cached_wiki_source(workspace: Workspace) -> WikiSource:
    with _SOURCE_CACHE_LOCK:
        key = _workspace_source_cache_key(workspace)
        cached = _SOURCE_CACHE.get(key)
        if cached is not None:
            return cached
        source = load_wiki_source(workspace)
        if _workspace_source_cache_key(workspace) != key:
            raise RuntimeError("workspace artifacts changed during WikiSource loading")
        _SOURCE_CACHE.clear()
        _SOURCE_CACHE[key] = source
        return source


def _workspace_source_cache_key(
    workspace: Workspace,
) -> tuple[str, tuple[tuple[str, int, int, int, int], ...]]:
    root = workspace.root.resolve()
    identities: list[tuple[str, int, int, int, int]] = []
    for relative in _SOURCE_ARTIFACTS:
        path = root / relative
        try:
            identity = path.stat()
        except FileNotFoundError:
            return str(root), ()
        identities.append(
            (
                relative,
                identity.st_dev,
                identity.st_ino,
                identity.st_size,
                identity.st_mtime_ns,
            )
        )
    return str(root), tuple(identities)


def build_router_bundle(
    config: RouterBundleConfig,
    *,
    embedding_provider: EmbeddingProvider | None = None,
    augment_similar: bool = False,
) -> RouterBundle:
    """Build a query-local bundle from the canonical binary graph store."""

    if not isinstance(config, RouterBundleConfig):
        raise TypeError("config must be a RouterBundleConfig")
    router_config = RouterConfig(
        workspace=config.workspace,
        query=config.query,
        env_file=config.env_file,
        seed_limit=config.seed_limit,
        expanded_limit=config.expanded_limit,
        max_depth=config.max_depth,
    )
    return _build_router_bundle(
        router_config,
        Workspace(config.workspace),
        embedding_provider,
        augment_similar=augment_similar,
    )


def selection_bundle(bundle: RouterBundle) -> RouterBundle:
    """Append unseen alternatives to the selectable skills in bundle order."""

    selected = list(bundle.selected_skills)
    seen = {candidate.skill_id for candidate in selected}
    for alternative in bundle.alternatives:
        if alternative.skill_id in seen:
            continue
        selected.append(
            RouterSkillCandidate(
                skill_id=alternative.skill_id,
                name=alternative.name,
                score=0.0,
            )
        )
        seen.add(alternative.skill_id)
    return RouterBundle(
        query=bundle.query,
        selected_skills=tuple(selected),
        graph_edges=bundle.graph_edges,
        alternatives=bundle.alternatives,
    )


__all__ = [
    "AgentSkillOSFabric",
    "ExperimentFabric",
    "build_router_bundle",
    "clear_workspace_source_cache",
    "selection_bundle",
]

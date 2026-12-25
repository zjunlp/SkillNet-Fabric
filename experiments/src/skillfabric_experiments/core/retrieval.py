"""Experiment retrieval over the canonical binary graph embedding store."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import numpy as np
from skillfabric.indexing.bm25 import search_bm25
from skillfabric.indexing.embeddings import (
    EmbeddingProvider,
    embed_query,
    embedding_provider_for_model,
)
from skillfabric.indexing.ranking import reciprocal_rank_fusion
from skillfabric.registry.models import SkillNode
from skillfabric.router.models import RouterSkillCandidate
from skillfabric.router.retrieval import (
    RouterRetrievalError,
)
from skillfabric.storage import Workspace

from skillfabric_experiments.graph_build.large_scale.embedding_store import (
    load_binary_embedding_store,
)

_INDEX_CACHE: dict[str, _BinarySkillIndex] = {}
_INDEX_LOCK = Lock()


@dataclass(frozen=True, slots=True)
class _BinarySkillIndex:
    model_id: str
    dimension: int
    skill_ids: tuple[str, ...]
    vectors: np.ndarray


def retrieve_seed_candidates(
    workspace: Workspace,
    query: str,
    skills: dict[str, SkillNode],
    *,
    limit: int,
    env_file: str | Path | None,
    embedding_provider: EmbeddingProvider | None = None,
) -> list[RouterSkillCandidate]:
    """Retrieve exact seeds from one validated binary embedding store."""

    embedding_path = workspace.graph_dir / "embeddings.json"
    if not query.strip():
        raise ValueError("route query must not be empty")
    if limit <= 0:
        return []

    index = _load_binary_skill_index(str(embedding_path.resolve()))
    if set(index.skill_ids) != set(skills):
        raise RouterRetrievalError(
            "skill embedding ids differ from the registry; rebuild the workspace"
        )
    provider = embedding_provider or embedding_provider_for_model(
        index.model_id,
        dimension=index.dimension,
        env_path=env_file,
    )
    query_vector = np.asarray(embed_query(provider, query), dtype=np.float64)
    if query_vector.shape != (index.dimension,) or not np.isfinite(query_vector).all():
        raise RouterRetrievalError(f"query embedding must contain {index.dimension} finite values")
    query_norm = float(np.linalg.norm(query_vector))
    if query_norm <= 0:
        raise RouterRetrievalError("query embedding must have non-zero norm")
    scores = np.einsum(
        "ij,j->i",
        index.vectors,
        query_vector / query_norm,
        optimize=False,
    )
    embedding_order = [
        skill_id
        for skill_id, _score in sorted(
            zip(index.skill_ids, scores.tolist(), strict=True),
            key=lambda item: (-item[1], item[0]),
        )
    ]
    bm25_hits = search_bm25(
        workspace.graph_dir / "bm25.sqlite",
        query,
        limit=len(skills),
    )
    fused = reciprocal_rank_fusion(
        {
            "bm25": [hit.skill_id for hit in bm25_hits],
            "embedding": embedding_order,
        }
    )
    return [
        RouterSkillCandidate(
            skill_id=row.skill_id,
            name=skills[row.skill_id].name,
            score=row.score,
            is_seed=True,
            retrieval_ranks=row.ranks,
        )
        for row in fused[:limit]
    ]


def binary_embedding_identity(path: str | Path) -> tuple[str, int, tuple[str, ...]]:
    """Return validated model, dimension, and routable Skill ids."""

    index = _load_binary_skill_index(str(Path(path).resolve()))
    return index.model_id, index.dimension, index.skill_ids


def clear_embedding_cache() -> None:
    """Clear immutable embedding indexes between isolated test or run contexts."""

    with _INDEX_LOCK:
        _INDEX_CACHE.clear()


def _load_binary_skill_index(path: str) -> _BinarySkillIndex:
    with _INDEX_LOCK:
        cached = _INDEX_CACHE.get(path)
        if cached is not None:
            return cached
        index = _build_binary_skill_index(path)
        _INDEX_CACHE[path] = index
        return index


def _build_binary_skill_index(path: str) -> _BinarySkillIndex:
    store = load_binary_embedding_store(path)
    skill_rows = [row for row in store.rows if row.kind == "skill"]
    skill_ids = tuple(row.skill_id for row in skill_rows)
    if not skill_ids or len(skill_ids) != len(set(skill_ids)):
        raise ValueError("binary embedding store must contain unique routable Skill rows")
    row_indexes = np.fromiter((row.row for row in skill_rows), dtype=np.int64)
    vectors = np.asarray(store.matrix[row_indexes], dtype=np.float64)
    norms = np.linalg.norm(vectors, axis=1)
    if not np.isfinite(vectors).all() or not np.isfinite(norms).all() or np.any(norms <= 0):
        raise ValueError("binary Skill embeddings must be finite and non-zero")
    vectors /= norms[:, None]
    vectors.setflags(write=False)
    if vectors.shape != (len(skill_ids), store.dimension):
        raise ValueError("binary Skill embedding matrix has the wrong shape")
    return _BinarySkillIndex(
        model_id=store.model_id,
        dimension=store.dimension,
        skill_ids=skill_ids,
        vectors=vectors,
    )


__all__ = [
    "binary_embedding_identity",
    "clear_embedding_cache",
    "retrieve_seed_candidates",
]

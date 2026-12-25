"""Exact large-scale candidate retrieval with reused indexes and binary vectors."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from skillfabric.graph.contracts.models import SkillContract
from skillfabric.graph.semantic.candidates import (
    CandidateRetrievalError,
    _add_explicit_reference_hits,
    _append_hit,
    _candidate_pairs,
    _embedding_specs,
    _exact_field_key,
    _provider_dimension,
    _select_candidate_hits,
    _validate_top_k,
)
from skillfabric.graph.semantic.models import (
    CandidateHit,
    CandidateRetrievalResult,
)
from skillfabric.indexing.bm25 import search_bm25
from skillfabric.indexing.canonical import compact_contract_text
from skillfabric.indexing.embeddings import EmbeddingProvider
from skillfabric.registry.models import SkillNode

from skillfabric_experiments.core.artifacts import atomic_write_json, read_json_object
from skillfabric_experiments.graph_build.large_scale.embedding_store import (
    BinaryEmbeddingStore,
    BinaryEmbeddingStoreError,
    BinaryEmbeddingStoreWriter,
    EmbeddingMetadataRow,
    load_binary_embedding_store,
)

DEFAULT_FAISS_THREADS = 64
DEFAULT_BM25_WORKERS = 64
DEFAULT_FAISS_QUERY_BATCH_ROWS = 4096
DEFAULT_FAISS_RESULT_BUDGET_BYTES = 1024**3
DEFAULT_EXACT_HIT_BUDGET_BYTES = 24 * 1024**3
_FAISS_RESULT_BYTES_PER_HIT = 12
_ESTIMATED_EXACT_HIT_BYTES = 512


def retrieve_candidate_pairs_large_scale(
    contracts: dict[str, SkillContract],
    skills: list[SkillNode],
    *,
    provider: EmbeddingProvider,
    bm25_path: str | Path,
    store_path: str | Path,
    candidate_top_k: int = 8,
    faiss_threads: int = DEFAULT_FAISS_THREADS,
    bm25_workers: int = DEFAULT_BM25_WORKERS,
    faiss_query_batch_rows: int = DEFAULT_FAISS_QUERY_BATCH_ROWS,
    faiss_result_budget_bytes: int = DEFAULT_FAISS_RESULT_BUDGET_BYTES,
    exact_hit_budget_bytes: int = DEFAULT_EXACT_HIT_BUDGET_BYTES,
    scale_report_path: str | Path | None = None,
) -> CandidateRetrievalResult:
    """Return product-equivalent candidates using exact batched CPU retrieval."""

    _validate_top_k(candidate_top_k, name="candidate_top_k")
    _positive_int(faiss_threads, label="faiss_threads")
    _positive_int(bm25_workers, label="bm25_workers")
    _positive_int(faiss_query_batch_rows, label="faiss_query_batch_rows")
    _positive_int(faiss_result_budget_bytes, label="faiss_result_budget_bytes")
    _positive_int(exact_hit_budget_bytes, label="exact_hit_budget_bytes")
    ordered_skills = _validated_ordered_skills(contracts, skills)
    semantic_skills = [
        skill for skill in ordered_skills if contracts[skill.id].source_status == "available"
    ]
    semantic_skill_ids = [skill.id for skill in semantic_skills]
    semantic_skill_id_set = set(semantic_skill_ids)
    empty_source_count = len(ordered_skills) - len(semantic_skills)
    embedding_specs = _embedding_specs(contracts, ordered_skills)
    semantic_specs = [spec for spec in embedding_specs if spec.skill_id in semantic_skill_id_set]
    embedding_dimension = _provider_dimension(provider)
    scale = _candidate_scale_report(
        semantic_specs,
        embedding_dimension=embedding_dimension,
        top_k=candidate_top_k,
        query_batch_rows=faiss_query_batch_rows,
        result_budget_bytes=faiss_result_budget_bytes,
        exact_hit_budget_bytes=exact_hit_budget_bytes,
    )
    scale["embedding_record_count"] = len(embedding_specs)
    scale["estimated_embedding_matrix_bytes"] = len(embedding_specs) * embedding_dimension * 4
    scale["empty_source_contract_count"] = empty_source_count
    if scale_report_path is not None:
        atomic_write_json(Path(scale_report_path), scale)
    if scale["estimated_exact_hit_bytes"] > exact_hit_budget_bytes:
        raise CandidateRetrievalError(
            "exact-field temporary hits exceed the fixed memory budget: "
            f"field={scale['max_exact_field']} "
            f"field_cross_pairs={scale['max_exact_field_cross_pair_count']} "
            f"total_cross_pairs={scale['exact_cross_pair_count']} "
            f"estimated_bytes={scale['estimated_exact_hit_bytes']} "
            f"budget_bytes={exact_hit_budget_bytes}"
        )
    store, cache_hits, embedded_count = _build_binary_embeddings(
        embedding_specs,
        provider=provider,
        store_path=Path(store_path),
    )
    row_by_key = store.row_by_key
    hits: dict[tuple[str, str], list[CandidateHit]] = defaultdict(list)
    _add_handoff_hits_exact(
        hits,
        semantic_specs,
        store,
        row_by_key,
        top_k=candidate_top_k,
        faiss_threads=faiss_threads,
        query_batch_rows=faiss_query_batch_rows,
        result_budget_bytes=faiss_result_budget_bytes,
    )
    _add_similarity_hits_exact(
        hits,
        semantic_specs,
        store,
        row_by_key,
        top_k=candidate_top_k,
        faiss_threads=faiss_threads,
        query_batch_rows=faiss_query_batch_rows,
        result_budget_bytes=faiss_result_budget_bytes,
    )
    _add_lexical_hits_parallel(
        hits,
        contracts,
        semantic_skills,
        bm25_path=Path(bm25_path),
        top_k=candidate_top_k,
        workers=bm25_workers,
    )
    _add_explicit_reference_hits(hits, semantic_skills)

    selected_hits = _select_candidate_hits(
        hits,
        skill_ids=semantic_skill_ids,
        top_k=candidate_top_k,
    )
    pairs = tuple(_candidate_pairs(selected_hits))
    channel_counts = {
        channel: sum(1 for pair in pairs if channel in pair.channels)
        for channel in ("handoff", "explicit_reference", "similarity", "lexical")
    }
    metrics: dict[str, int | float | str] = {
        "model_id": str(provider.model_id),
        "dimension": store.dimension,
        "embedded_record_count": len(store.rows),
        "new_embedding_count": embedded_count,
        "cache_hit_count": cache_hits,
        "candidate_pair_count": len(pairs),
        "handoff_pair_count": channel_counts["handoff"],
        "explicit_reference_pair_count": channel_counts["explicit_reference"],
        "similarity_pair_count": channel_counts["similarity"],
        "lexical_pair_count": channel_counts["lexical"],
        "empty_source_contract_count": empty_source_count,
    }
    return CandidateRetrievalResult(pairs=pairs, metrics=metrics)


def repair_route_only_embedding_extension_large_scale(
    contracts: dict[str, SkillContract],
    skills: list[SkillNode],
    *,
    provider: EmbeddingProvider,
    store_path: str | Path,
    scale_report_path: str | Path,
    before_publish: Callable[[Path, Path], None] | None = None,
) -> tuple[BinaryEmbeddingStore, int, int, frozenset[str]]:
    """Extend a partial semantic store with empty-source routing vectors."""

    ordered_skills = _validated_ordered_skills(contracts, skills)
    semantic_skill_ids = {
        skill.id for skill in ordered_skills if contracts[skill.id].source_status == "available"
    }
    route_only_skill_ids = frozenset(
        skill.id for skill in ordered_skills if skill.id not in semantic_skill_ids
    )
    embedding_specs = _embedding_specs(contracts, ordered_skills)
    semantic_specs = [spec for spec in embedding_specs if spec.skill_id in semantic_skill_ids]
    path = Path(store_path)
    dimension = _provider_dimension(provider)
    try:
        existing = load_binary_embedding_store(
            path,
            expected_model_id=str(provider.model_id),
            expected_dimension=dimension,
        )
    except BinaryEmbeddingStoreError as exc:
        raise CandidateRetrievalError(f"invalid binary embedding store: {exc}") from exc
    semantic_rows = _metadata_rows_for_specs(semantic_specs)
    complete_rows = _metadata_rows_for_specs(embedding_specs)
    if existing.rows not in {semantic_rows, complete_rows}:
        raise CandidateRetrievalError(
            "embedding store is not an exact semantic-only or routable closure"
        )

    store, cache_hits, embedded_count = _build_binary_embeddings(
        embedding_specs,
        provider=provider,
        store_path=path,
        before_publish=before_publish,
    )
    routed_skill_ids = [row.skill_id for row in store.rows if row.kind == "skill"]
    expected_skill_ids = {skill.id for skill in ordered_skills}
    if (
        len(routed_skill_ids) != len(set(routed_skill_ids))
        or set(routed_skill_ids) != expected_skill_ids
        or cache_hits != len(existing.rows)
        or embedded_count not in {0, len(route_only_skill_ids)}
    ):
        raise CandidateRetrievalError(
            "route-only embedding extension did not produce the expected closure"
        )

    scale_path = Path(scale_report_path)
    scale = read_json_object(scale_path, label="candidate scale report")
    scale["embedding_record_count"] = len(store.rows)
    scale["estimated_embedding_matrix_bytes"] = len(store.rows) * store.dimension * 4
    scale["empty_source_contract_count"] = len(route_only_skill_ids)
    atomic_write_json(scale_path, scale)
    return store, cache_hits, embedded_count, route_only_skill_ids


def _build_binary_embeddings(
    specs: list[Any],
    *,
    provider: EmbeddingProvider,
    store_path: Path,
    before_publish: Callable[[Path, Path], None] | None = None,
) -> tuple[BinaryEmbeddingStore, int, int]:
    dimension = _provider_dimension(provider)
    cached: BinaryEmbeddingStore | None = None
    if store_path.exists() or store_path.is_symlink():
        try:
            cached = load_binary_embedding_store(
                store_path,
                expected_model_id=str(provider.model_id),
                expected_dimension=dimension,
            )
        except BinaryEmbeddingStoreError as exc:
            raise CandidateRetrievalError(f"invalid binary embedding store: {exc}") from exc
    cached_rows = {} if cached is None else {row.key: row for row in cached.rows}
    expected_rows = _metadata_rows_for_specs(specs)
    cached_source_rows: list[int | None] = []
    cache_hits = 0
    for spec in specs:
        old = cached_rows.get(spec.key)
        if old is not None and (
            old.skill_id,
            old.kind,
            old.field_name,
            old.text_hash,
        ) == (
            spec.skill_id,
            spec.kind,
            spec.field_name,
            spec.text_hash,
        ):
            cached_source_rows.append(old.row)
            cache_hits += 1
        else:
            cached_source_rows.append(None)
    exact_store = (
        cached is not None
        and cache_hits == len(specs)
        and len(cached.rows) == len(specs)
        and all(old == new for old, new in zip(cached.rows, expected_rows, strict=True))
    )
    if exact_store:
        return cached, cache_hits, 0

    window = _embedding_window(provider)
    with BinaryEmbeddingStoreWriter(
        store_path,
        model_id=str(provider.model_id),
        dimension=dimension,
        rows=expected_rows,
    ) as writer:
        start = 0
        while start < len(specs):
            cached_run = cached_source_rows[start] is not None
            stop = start + 1
            while stop < len(specs) and (cached_source_rows[stop] is not None) == cached_run:
                stop += 1
            for chunk_start in range(start, stop, window):
                chunk_stop = min(stop, chunk_start + window)
                if cached_run:
                    assert cached is not None
                    source_rows = [
                        cached_source_rows[index] for index in range(chunk_start, chunk_stop)
                    ]
                    if any(row is None for row in source_rows):
                        raise CandidateRetrievalError("internal cached embedding row mismatch")
                    values = cached.matrix[np.asarray(source_rows, dtype=np.int64)]
                else:
                    values = _embed_many(
                        provider,
                        [specs[index].text for index in range(chunk_start, chunk_stop)],
                    )
                writer.write_rows(chunk_start, values)
            start = stop
        writer.publish(before_replace=before_publish)
    try:
        store = load_binary_embedding_store(
            store_path,
            expected_model_id=str(provider.model_id),
            expected_dimension=dimension,
        )
    except BinaryEmbeddingStoreError as exc:
        raise CandidateRetrievalError(
            f"published binary embedding store is invalid: {exc}"
        ) from exc
    return store, cache_hits, len(specs) - cache_hits


def _metadata_rows_for_specs(specs: list[Any]) -> tuple[EmbeddingMetadataRow, ...]:
    return tuple(
        EmbeddingMetadataRow(
            row=index,
            key=spec.key,
            skill_id=spec.skill_id,
            kind=spec.kind,
            field_name=spec.field_name,
            text_hash=spec.text_hash,
        )
        for index, spec in enumerate(specs)
    )


def _embedding_window(provider: EmbeddingProvider) -> int:
    batch_size = getattr(provider, "batch_size", 64)
    concurrency = getattr(provider, "concurrency", 1)
    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size < 1
        or isinstance(concurrency, bool)
        or not isinstance(concurrency, int)
        or concurrency < 1
    ):
        raise CandidateRetrievalError("embedding provider batching must use positive integers")
    return batch_size * concurrency * 4


def _embed_many(provider: EmbeddingProvider, texts: list[str]) -> np.ndarray:
    embed_many = getattr(provider, "embed_many", None)
    if callable(embed_many):
        vectors = embed_many(texts)
    else:
        vectors = [provider.embed(text) for text in texts]
    try:
        matrix = np.asarray(vectors, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise CandidateRetrievalError("embedding provider returned invalid vectors") from exc
    if matrix.ndim != 2 or matrix.shape[0] != len(texts):
        raise CandidateRetrievalError(
            f"embedding provider returned {matrix.shape[0] if matrix.ndim else 0} "
            f"vectors for {len(texts)} texts"
        )
    return matrix


class _ExactFaissIndex:
    def __init__(self, vectors: np.ndarray, *, threads: int) -> None:
        try:
            import faiss
        except ImportError as exc:
            raise CandidateRetrievalError("large-scale retrieval requires faiss-cpu") from exc
        matrix = np.ascontiguousarray(vectors, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
            raise CandidateRetrievalError("FAISS index requires a non-empty two-dimensional matrix")
        faiss.omp_set_num_threads(threads)
        faiss.normalize_L2(matrix)
        self._faiss = faiss
        self._size = matrix.shape[0]
        self._dimension = matrix.shape[1]
        self._index = faiss.IndexFlatIP(self._dimension)
        self._index.add(matrix)

    def search(
        self,
        queries: np.ndarray,
        *,
        search_k: int,
        query_batch_rows: int = DEFAULT_FAISS_QUERY_BATCH_ROWS,
        result_budget_bytes: int = DEFAULT_FAISS_RESULT_BUDGET_BYTES,
    ) -> list[list[tuple[int, float]]]:
        if search_k <= 0:
            return [[] for _ in range(len(queries))]
        matrix = np.asarray(queries)
        if matrix.ndim != 2 or matrix.shape[1] != self._dimension:
            raise CandidateRetrievalError("FAISS query matrix has an invalid shape")
        rows: list[list[tuple[int, float]]] = []
        for _position, neighbors in self.iter_search_rows(
            matrix,
            np.arange(len(matrix), dtype=np.int64),
            search_k=search_k,
            query_batch_rows=query_batch_rows,
            result_budget_bytes=result_budget_bytes,
        ):
            rows.append(neighbors)
        return rows

    def iter_search_rows(
        self,
        vectors: np.ndarray,
        row_indices: np.ndarray,
        *,
        search_k: int,
        query_batch_rows: int,
        result_budget_bytes: int,
    ) -> Any:
        effective_k = min(search_k, self._size)
        if effective_k <= 0:
            for position in range(len(row_indices)):
                yield position, []
            return
        bytes_per_query = effective_k * _FAISS_RESULT_BYTES_PER_HIT
        if bytes_per_query > result_budget_bytes:
            raise CandidateRetrievalError(
                "single FAISS query exceeds result budget: "
                f"search_k={effective_k} bytes={bytes_per_query} "
                f"budget_bytes={result_budget_bytes}"
            )
        batch_rows = min(query_batch_rows, result_budget_bytes // bytes_per_query)
        if batch_rows < 1:
            raise CandidateRetrievalError("FAISS result budget cannot hold one query")
        for start in range(0, len(row_indices), batch_rows):
            stop = min(len(row_indices), start + batch_rows)
            matrix = np.array(
                vectors[row_indices[start:stop]],
                dtype=np.float32,
                order="C",
                copy=True,
            )
            if matrix.ndim != 2 or matrix.shape[1] != self._dimension:
                raise CandidateRetrievalError("FAISS query matrix has an invalid shape")
            self._faiss.normalize_L2(matrix)
            scores, indices = self._index.search(matrix, effective_k)
            for offset, (score_row, index_row) in enumerate(zip(scores, indices, strict=True)):
                neighbors = [
                    (int(index), float(score))
                    for index, score in zip(index_row, score_row, strict=True)
                    if int(index) >= 0
                ]
                yield start + offset, neighbors


def _add_handoff_hits_exact(
    hits: dict[tuple[str, str], list[CandidateHit]],
    specs: list[Any],
    store: BinaryEmbeddingStore,
    row_by_key: dict[str, int],
    *,
    top_k: int,
    faiss_threads: int,
    query_batch_rows: int,
    result_budget_bytes: int,
) -> None:
    if top_k <= 0:
        return
    requirements = [spec for spec in specs if spec.kind == "requires"]
    products = [spec for spec in specs if spec.kind == "produces"]
    if not requirements or not products:
        return
    requirement_rows = np.asarray([row_by_key[spec.key] for spec in requirements], dtype=np.int64)
    product_rows = np.asarray([row_by_key[spec.key] for spec in products], dtype=np.int64)
    index = _ExactFaissIndex(store.matrix[requirement_rows], threads=faiss_threads)
    same_skill_counts: dict[str, int] = defaultdict(int)
    requirements_by_name: dict[str, list[Any]] = defaultdict(list)
    for spec in requirements:
        same_skill_counts[spec.skill_id] += 1
        requirements_by_name[_exact_field_key(spec.field_name)].append(spec)
    max_fields_per_skill = max(same_skill_counts.values())
    exact_skill_ids_by_product: list[set[str]] = []
    search_sizes: list[int] = []
    for product in products:
        exact_skill_ids: set[str] = set()
        for requirement in requirements_by_name[_exact_field_key(product.field_name)]:
            if requirement.skill_id == product.skill_id or requirement.skill_id in exact_skill_ids:
                continue
            exact_skill_ids.add(requirement.skill_id)
            _append_hit(
                hits,
                CandidateHit(
                    channel="handoff",
                    query_skill=product.skill_id,
                    matched_skill=requirement.skill_id,
                    rank=1,
                    query_field=f"produces:{product.field_name}",
                    matched_field=f"requires:{requirement.field_name}",
                    evidence=product.evidence + requirement.evidence,
                ),
            )
        exact_skill_ids_by_product.append(exact_skill_ids)
        search_sizes.append(
            min(
                len(requirements),
                same_skill_counts[product.skill_id]
                + ((top_k + len(exact_skill_ids)) * max_fields_per_skill),
            )
        )
    products_by_search_k: dict[int, list[int]] = defaultdict(list)
    for product_index, search_k in enumerate(search_sizes):
        products_by_search_k[search_k].append(product_index)
    for search_k, product_indices in sorted(products_by_search_k.items()):
        query_rows = product_rows[np.asarray(product_indices, dtype=np.int64)]
        for group_position, neighbors in index.iter_search_rows(
            store.matrix,
            query_rows,
            search_k=search_k,
            query_batch_rows=query_batch_rows,
            result_budget_bytes=result_budget_bytes,
        ):
            product_index = product_indices[group_position]
            product = products[product_index]
            exact_skill_ids = exact_skill_ids_by_product[product_index]
            _append_handoff_neighbors(
                hits,
                product,
                requirements,
                exact_skill_ids,
                search_k,
                neighbors,
                top_k=top_k,
            )


def _append_handoff_neighbors(
    hits: dict[tuple[str, str], list[CandidateHit]],
    product: Any,
    requirements: list[Any],
    exact_skill_ids: set[str],
    search_k: int,
    neighbors: list[tuple[int, float]],
    *,
    top_k: int,
) -> None:
    matched_skills = set(exact_skill_ids)
    approximate_rank = 0
    for requirement_index, _score in neighbors[:search_k]:
        requirement = requirements[requirement_index]
        if requirement.skill_id == product.skill_id or requirement.skill_id in matched_skills:
            continue
        matched_skills.add(requirement.skill_id)
        approximate_rank += 1
        _append_hit(
            hits,
            CandidateHit(
                channel="handoff",
                query_skill=product.skill_id,
                matched_skill=requirement.skill_id,
                rank=approximate_rank,
                query_field=f"produces:{product.field_name}",
                matched_field=f"requires:{requirement.field_name}",
                evidence=product.evidence + requirement.evidence,
            ),
        )
        if approximate_rank >= top_k:
            break


def _add_similarity_hits_exact(
    hits: dict[tuple[str, str], list[CandidateHit]],
    specs: list[Any],
    store: BinaryEmbeddingStore,
    row_by_key: dict[str, int],
    *,
    top_k: int,
    faiss_threads: int,
    query_batch_rows: int,
    result_budget_bytes: int,
) -> None:
    if top_k <= 0:
        return
    documents = [spec for spec in specs if spec.kind == "skill"]
    if len(documents) < 2:
        return
    rows = np.asarray([row_by_key[spec.key] for spec in documents], dtype=np.int64)
    vectors = store.matrix[rows]
    index = _ExactFaissIndex(vectors, threads=faiss_threads)
    row_indices = np.arange(len(documents), dtype=np.int64)
    for source_index, neighbors in index.iter_search_rows(
        vectors,
        row_indices,
        search_k=min(len(documents), top_k + 1),
        query_batch_rows=query_batch_rows,
        result_budget_bytes=result_budget_bytes,
    ):
        source = documents[source_index]
        rank = 0
        for target_index, _score in neighbors:
            target = documents[target_index]
            if target.skill_id == source.skill_id:
                continue
            rank += 1
            _append_hit(
                hits,
                CandidateHit(
                    channel="similarity",
                    query_skill=source.skill_id,
                    matched_skill=target.skill_id,
                    rank=rank,
                    evidence=source.evidence + target.evidence,
                ),
            )
            if rank >= top_k:
                break


def _add_lexical_hits_parallel(
    hits: dict[tuple[str, str], list[CandidateHit]],
    contracts: dict[str, SkillContract],
    skills: list[SkillNode],
    *,
    bm25_path: Path,
    top_k: int,
    workers: int,
) -> None:
    if top_k <= 0 or not skills:
        return
    eligible_ids = {skill.id for skill in skills}
    excluded_count = len(contracts) - len(skills)
    search_limit = min(len(contracts), top_k + 1 + excluded_count)

    def search(skill: SkillNode) -> tuple[SkillNode, list[Any]]:
        query = compact_contract_text(skill, contracts[skill.id])
        return skill, search_bm25(bm25_path, query, limit=search_limit)

    with ThreadPoolExecutor(max_workers=min(workers, len(skills))) as executor:
        results = executor.map(search, skills)
        for skill, skill_results in results:
            rank = 0
            for result in skill_results:
                if result.skill_id == skill.id or result.skill_id not in eligible_ids:
                    continue
                rank += 1
                _append_hit(
                    hits,
                    CandidateHit(
                        channel="lexical",
                        query_skill=skill.id,
                        matched_skill=result.skill_id,
                        rank=rank,
                        evidence=(
                            contracts[skill.id].evidence + contracts[result.skill_id].evidence
                        ),
                    ),
                )
                if rank >= top_k:
                    break


def _validated_ordered_skills(
    contracts: dict[str, SkillContract],
    skills: list[SkillNode],
) -> list[SkillNode]:
    ordered_skills = sorted(skills, key=lambda skill: skill.id)
    skill_ids = [skill.id for skill in ordered_skills]
    if len(skill_ids) != len(set(skill_ids)):
        raise CandidateRetrievalError("skill ids must be unique")
    if set(contracts) != set(skill_ids):
        missing = sorted(set(skill_ids) - set(contracts))
        extra = sorted(set(contracts) - set(skill_ids))
        raise CandidateRetrievalError(
            f"contract ids must exactly match skill ids; missing={missing}, extra={extra}"
        )
    for skill in ordered_skills:
        contract = contracts[skill.id]
        if contract.skill_id != skill.id or contract.content_hash != skill.content_hash:
            raise CandidateRetrievalError(f"contract identity does not match {skill.id}")
    return ordered_skills


def _positive_int(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise CandidateRetrievalError(f"{label} must be a positive integer")


def _candidate_scale_report(
    specs: list[Any],
    *,
    embedding_dimension: int,
    top_k: int,
    query_batch_rows: int,
    result_budget_bytes: int,
    exact_hit_budget_bytes: int,
) -> dict[str, Any]:
    requirements = [spec for spec in specs if spec.kind == "requires"]
    products = [spec for spec in specs if spec.kind == "produces"]
    documents = [spec for spec in specs if spec.kind == "skill"]
    requirements_by_name: dict[str, set[str]] = defaultdict(set)
    products_by_name: dict[str, set[str]] = defaultdict(set)
    product_record_counts_by_name: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    requirement_records_per_skill: dict[str, int] = defaultdict(int)
    for spec in requirements:
        requirements_by_name[_exact_field_key(spec.field_name)].add(spec.skill_id)
        requirement_records_per_skill[spec.skill_id] += 1
    for spec in products:
        field_name = _exact_field_key(spec.field_name)
        products_by_name[field_name].add(spec.skill_id)
        product_record_counts_by_name[field_name][spec.skill_id] += 1

    exact_cross_pairs = 0
    max_exact_field = ""
    max_exact_field_pairs = 0
    for field_name in sorted(set(requirements_by_name) | set(products_by_name)):
        requirement_ids = requirements_by_name[field_name]
        product_counts = product_record_counts_by_name[field_name]
        field_pairs = sum(
            count * (len(requirement_ids) - (product_id in requirement_ids))
            for product_id, count in product_counts.items()
        )
        exact_cross_pairs += field_pairs
        if field_pairs > max_exact_field_pairs:
            max_exact_field = field_name
            max_exact_field_pairs = field_pairs

    max_fields_per_skill = max(requirement_records_per_skill.values(), default=0)
    max_handoff_search_k = 0
    for product in products:
        exact_matches = len(requirements_by_name[_exact_field_key(product.field_name)])
        exact_matches -= (
            product.skill_id in requirements_by_name[_exact_field_key(product.field_name)]
        )
        search_k = min(
            len(requirements),
            requirement_records_per_skill[product.skill_id]
            + ((top_k + exact_matches) * max_fields_per_skill),
        )
        max_handoff_search_k = max(max_handoff_search_k, search_k)
    max_search_k = max(
        max_handoff_search_k,
        min(len(documents), top_k + 1) if len(documents) >= 2 else 0,
    )
    return {
        "schema_version": 1,
        "requires_count": len(requirements),
        "produces_count": len(products),
        "embedding_record_count": len(specs),
        "exact_field_group_count": len(set(requirements_by_name) | set(products_by_name)),
        "max_requirement_field_fanout": max(
            (len(values) for values in requirements_by_name.values()), default=0
        ),
        "max_product_field_fanout": max(
            (len(values) for values in products_by_name.values()), default=0
        ),
        "max_exact_field": max_exact_field,
        "max_exact_field_cross_pair_count": max_exact_field_pairs,
        "exact_cross_pair_count": exact_cross_pairs,
        "estimated_exact_hit_bytes": exact_cross_pairs * _ESTIMATED_EXACT_HIT_BYTES,
        "estimated_embedding_matrix_bytes": len(specs) * embedding_dimension * 4,
        "max_query_search_k": max_search_k,
        "max_query_result_bytes": max_search_k * _FAISS_RESULT_BYTES_PER_HIT,
        "faiss_query_batch_rows": query_batch_rows,
        "faiss_result_budget_bytes": result_budget_bytes,
        "exact_hit_budget_bytes": exact_hit_budget_bytes,
    }


__all__ = [
    "DEFAULT_BM25_WORKERS",
    "DEFAULT_FAISS_QUERY_BATCH_ROWS",
    "DEFAULT_FAISS_THREADS",
    "repair_route_only_embedding_extension_large_scale",
    "retrieve_candidate_pairs_large_scale",
]

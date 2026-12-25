from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from skillfabric.graph.contracts.models import ContractField, SkillContract
from skillfabric.graph.models import EvidenceRef
from skillfabric.graph.semantic.candidates import (
    CandidateRetrievalError,
    retrieve_candidate_pairs,
)
from skillfabric.indexing.bm25 import build_bm25_index
from skillfabric.registry.models import SkillNode

import skillfabric_experiments.graph_build.large_scale.candidates as candidates_module
from skillfabric_experiments.graph_build.large_scale.candidates import (
    _ExactFaissIndex,
    retrieve_candidate_pairs_large_scale,
)


class DeterministicProvider:
    model_id = "fixture-embedding"
    dimension = 8
    batch_size = 2
    concurrency = 2

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [_vector(text, self.dimension) for text in texts]


def _vector(text: str, dimension: int) -> list[float]:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return [(digest[index] + 1) / 256.0 for index in range(dimension)]


def _fixture() -> tuple[list[SkillNode], dict[str, SkillContract]]:
    definitions = [
        ("alpha", "Transform source data into a normalized table.", "source data", "table"),
        ("beta", "Analyze a normalized table and produce a report.", "table", "report"),
        ("gamma", "Convert raw records into a clean dataset.", "raw records", "clean dataset"),
        ("delta", "Review a report and produce approval notes.", "report", "approval notes"),
        ("epsilon", "Generate an unrelated presentation.", "outline", "slides"),
    ]
    skills: list[SkillNode] = []
    contracts: dict[str, SkillContract] = {}
    for name, description, required, produced in definitions:
        skill_id = f"skill:{name}"
        raw_text = f"# {name}\n{description}\nRequires {required}.\nProduces {produced}.\n"
        skill = SkillNode(
            id=skill_id,
            type="skill",
            name=name,
            description=description,
            content_hash=f"hash-{name}",
            raw_text=raw_text,
        )
        evidence = (EvidenceRef(skill=skill_id, line=2, text=description),)
        contracts[skill_id] = SkillContract(
            skill_id=skill_id,
            content_hash=skill.content_hash,
            capability=description,
            when_to_use=f"Use {name} for this operation.",
            requires=(
                ContractField(
                    name=required,
                    description=f"Consumes {required}.",
                    evidence=(
                        EvidenceRef(
                            skill=skill_id,
                            line=3,
                            text=f"Requires {required}.",
                        ),
                    ),
                ),
            ),
            produces=(
                ContractField(
                    name=produced,
                    description=f"Returns {produced}.",
                    evidence=(
                        EvidenceRef(
                            skill=skill_id,
                            line=4,
                            text=f"Produces {produced}.",
                        ),
                    ),
                ),
            ),
            tools=(),
            evidence=evidence,
        )
        skills.append(skill)
    return list(reversed(skills)), contracts


def test_large_scale_candidates_match_product_backend_exactly(tmp_path: Path) -> None:
    skills, contracts = _fixture()
    bm25_path = tmp_path / "bm25.sqlite"
    build_bm25_index(skills, bm25_path, contracts=contracts)
    reference_provider = DeterministicProvider()
    optimized_provider = DeterministicProvider()

    reference = retrieve_candidate_pairs(
        contracts,
        skills,
        provider=reference_provider,
        bm25_path=bm25_path,
        store_path=tmp_path / "legacy.json",
        candidate_top_k=3,
    )
    optimized = retrieve_candidate_pairs_large_scale(
        contracts,
        skills,
        provider=optimized_provider,
        bm25_path=bm25_path,
        store_path=tmp_path / "embeddings.json",
        candidate_top_k=3,
        faiss_threads=2,
        bm25_workers=2,
    )

    assert [pair.to_dict() for pair in optimized.pairs] == [
        pair.to_dict() for pair in reference.pairs
    ]
    optimized_metrics = dict(optimized.metrics)
    assert optimized_metrics.pop("empty_source_contract_count") == 0
    assert optimized_metrics == reference.metrics
    metadata = json.loads((tmp_path / "embeddings.json").read_text(encoding="utf-8"))
    assert all("vector" not in row for row in metadata["records"])


def test_large_scale_candidates_reuse_complete_binary_store_without_embedding(
    tmp_path: Path,
) -> None:
    skills, contracts = _fixture()
    bm25_path = tmp_path / "bm25.sqlite"
    store_path = tmp_path / "embeddings.json"
    build_bm25_index(skills, bm25_path, contracts=contracts)
    initial_provider = DeterministicProvider()
    first = retrieve_candidate_pairs_large_scale(
        contracts,
        skills,
        provider=initial_provider,
        bm25_path=bm25_path,
        store_path=store_path,
        candidate_top_k=3,
        faiss_threads=2,
        bm25_workers=2,
    )
    resumed_provider = DeterministicProvider()
    second = retrieve_candidate_pairs_large_scale(
        contracts,
        skills,
        provider=resumed_provider,
        bm25_path=bm25_path,
        store_path=store_path,
        candidate_top_k=3,
        faiss_threads=2,
        bm25_workers=2,
    )

    assert initial_provider.calls
    assert resumed_provider.calls == []
    assert [pair.to_dict() for pair in second.pairs] == [pair.to_dict() for pair in first.pairs]
    assert second.metrics["cache_hit_count"] == second.metrics["embedded_record_count"]
    assert second.metrics["new_embedding_count"] == 0


def test_empty_source_contracts_are_routable_without_semantic_candidates(
    tmp_path: Path,
) -> None:
    skills, contracts = _fixture()
    empty = SkillNode(
        id="skill:empty",
        type="skill",
        name="empty",
        description="Official package with no source body.",
        content_hash="empty-hash",
        raw_text="",
    )
    skills.append(empty)
    contracts[empty.id] = SkillContract.from_empty_source(empty)
    bm25_path = tmp_path / "bm25.sqlite"
    store_path = tmp_path / "embeddings.json"
    scale_report_path = tmp_path / "candidate_scale.json"
    build_bm25_index(skills, bm25_path, contracts=contracts)

    result = retrieve_candidate_pairs_large_scale(
        contracts,
        skills,
        provider=DeterministicProvider(),
        bm25_path=bm25_path,
        store_path=store_path,
        scale_report_path=scale_report_path,
        candidate_top_k=3,
        faiss_threads=2,
        bm25_workers=2,
    )

    assert result.metrics["empty_source_contract_count"] == 1
    assert all(empty.id not in pair.key for pair in result.pairs)
    metadata = json.loads(store_path.read_text(encoding="utf-8"))
    skill_rows = [row for row in metadata["records"] if row["kind"] == "skill"]
    assert {row["skill_id"] for row in skill_rows} == {skill.id for skill in skills}
    assert [row["skill_id"] for row in skill_rows].count(empty.id) == 1
    scale_report = json.loads(scale_report_path.read_text(encoding="utf-8"))
    assert scale_report["embedding_record_count"] == len(metadata["records"])
    assert scale_report["estimated_embedding_matrix_bytes"] == (
        len(metadata["records"]) * DeterministicProvider.dimension * 4
    )


def test_empty_source_skill_repairs_semantic_only_embedding_cache(tmp_path: Path) -> None:
    skills, contracts = _fixture()
    empty = SkillNode(
        id="skill:empty",
        type="skill",
        name="empty",
        description="Official package with no source body.",
        content_hash="empty-hash",
        raw_text="",
    )
    available_contracts = dict(contracts)
    skills.append(empty)
    contracts[empty.id] = SkillContract.from_empty_source(empty)
    bm25_path = tmp_path / "bm25.sqlite"
    store_path = tmp_path / "embeddings.json"
    scale_report_path = tmp_path / "candidate_scale.json"
    build_bm25_index(skills[:-1], bm25_path, contracts=available_contracts)
    initial = retrieve_candidate_pairs_large_scale(
        available_contracts,
        skills[:-1],
        provider=DeterministicProvider(),
        bm25_path=bm25_path,
        store_path=store_path,
        scale_report_path=scale_report_path,
        candidate_top_k=3,
        faiss_threads=2,
        bm25_workers=2,
    )
    cached_record_count = initial.metrics["embedded_record_count"]
    build_bm25_index(skills, bm25_path, contracts=contracts)
    resumed_provider = DeterministicProvider()

    store, cache_hits, new_embeddings, route_only_skill_ids = (
        candidates_module.repair_route_only_embedding_extension_large_scale(
            contracts,
            skills,
            provider=resumed_provider,
            store_path=store_path,
            scale_report_path=scale_report_path,
        )
    )

    assert all(empty.id not in pair.key for pair in initial.pairs)
    assert cache_hits == cached_record_count
    assert new_embeddings == 1
    assert route_only_skill_ids == frozenset({empty.id})
    assert sum(len(batch) for batch in resumed_provider.calls) == 1
    assert {row.skill_id for row in store.rows if row.kind == "skill"} == {
        skill.id for skill in skills
    }
    scale_report = json.loads(scale_report_path.read_text(encoding="utf-8"))
    assert scale_report["embedding_record_count"] == len(store.rows)
    assert scale_report["estimated_embedding_matrix_bytes"] == (
        len(store.rows) * store.dimension * 4
    )

    resumed = retrieve_candidate_pairs_large_scale(
        contracts,
        skills,
        provider=DeterministicProvider(),
        bm25_path=bm25_path,
        store_path=store_path,
        scale_report_path=scale_report_path,
        candidate_top_k=3,
        faiss_threads=2,
        bm25_workers=2,
    )

    assert [pair.to_dict() for pair in resumed.pairs] == [pair.to_dict() for pair in initial.pairs]
    metadata = json.loads(store_path.read_text(encoding="utf-8"))
    skill_rows = [row for row in metadata["records"] if row["kind"] == "skill"]
    assert {row["skill_id"] for row in skill_rows} == {skill.id for skill in skills}


def test_large_scale_candidates_reject_misaligned_binary_cache_metadata(
    tmp_path: Path,
) -> None:
    skills, contracts = _fixture()
    bm25_path = tmp_path / "bm25.sqlite"
    store_path = tmp_path / "embeddings.json"
    build_bm25_index(skills, bm25_path, contracts=contracts)
    retrieve_candidate_pairs_large_scale(
        contracts,
        skills,
        provider=DeterministicProvider(),
        bm25_path=bm25_path,
        store_path=store_path,
        candidate_top_k=3,
        faiss_threads=2,
        bm25_workers=2,
    )
    metadata = json.loads(store_path.read_text(encoding="utf-8"))
    metadata["records"][0]["skill_id"] = "skill:misaligned"
    store_path.write_text(json.dumps(metadata), encoding="utf-8")
    resumed_provider = DeterministicProvider()

    result = retrieve_candidate_pairs_large_scale(
        contracts,
        skills,
        provider=resumed_provider,
        bm25_path=bm25_path,
        store_path=store_path,
        candidate_top_k=3,
        faiss_threads=2,
        bm25_workers=2,
    )

    assert resumed_provider.calls
    assert result.metrics["cache_hit_count"] == result.metrics["embedded_record_count"] - 1
    repaired = json.loads(store_path.read_text(encoding="utf-8"))
    assert repaired["records"][0]["skill_id"] != "skill:misaligned"


def test_exact_faiss_chunking_preserves_tie_order() -> None:
    vectors = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    queries = np.tile(vectors, (7, 1))

    unchunked = _ExactFaissIndex(vectors, threads=2).search(
        queries,
        search_k=4,
        query_batch_rows=len(queries),
        result_budget_bytes=1024 * 1024,
    )
    chunked = _ExactFaissIndex(vectors, threads=2).search(
        queries,
        search_k=4,
        query_batch_rows=3,
        result_budget_bytes=1024 * 1024,
    )

    assert chunked == unchunked


def test_exact_faiss_automatically_reduces_query_batch_for_result_budget() -> None:
    vectors = np.eye(6, dtype=np.float32)
    index = _ExactFaissIndex(vectors, threads=2)
    calls: list[int] = []
    delegate = index._index

    class RecordingIndex:
        def search(self, matrix: np.ndarray, search_k: int) -> tuple[np.ndarray, np.ndarray]:
            calls.append(len(matrix))
            return delegate.search(matrix, search_k)

    index._index = RecordingIndex()
    index.search(
        vectors,
        search_k=6,
        query_batch_rows=4096,
        result_budget_bytes=6 * 12 * 2,
    )

    assert calls == [2, 2, 2]


def test_exact_faiss_rejects_one_query_that_exceeds_result_budget() -> None:
    vectors = np.eye(6, dtype=np.float32)

    with pytest.raises(CandidateRetrievalError, match="single FAISS query"):
        _ExactFaissIndex(vectors, threads=2).search(
            vectors[:1],
            search_k=6,
            query_batch_rows=4096,
            result_budget_bytes=(6 * 12) - 1,
        )


def test_candidate_scale_guard_reports_exact_fanout_before_embedding(tmp_path: Path) -> None:
    skills, contracts = _fixture()
    bm25_path = tmp_path / "bm25.sqlite"
    report_path = tmp_path / "reports" / "candidate_scale.json"
    build_bm25_index(skills, bm25_path, contracts=contracts)
    provider = DeterministicProvider()

    with pytest.raises(CandidateRetrievalError, match="exact-field temporary hits"):
        retrieve_candidate_pairs_large_scale(
            contracts,
            skills,
            provider=provider,
            bm25_path=bm25_path,
            store_path=tmp_path / "embeddings.json",
            scale_report_path=report_path,
            exact_hit_budget_bytes=1,
            candidate_top_k=3,
            faiss_threads=2,
            bm25_workers=2,
        )

    assert provider.calls == []
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["requires_count"] == len(skills)
    assert report["produces_count"] == len(skills)
    assert report["exact_cross_pair_count"] > 0
    assert report["estimated_exact_hit_bytes"] > report["exact_hit_budget_bytes"]


def test_candidate_scale_counts_duplicate_product_records_in_temporary_hits(
    tmp_path: Path,
) -> None:
    skills, contracts = _fixture()
    alpha = contracts["skill:alpha"]
    contracts["skill:alpha"] = replace(
        alpha,
        produces=(*alpha.produces, alpha.produces[0]),
    )
    bm25_path = tmp_path / "bm25.sqlite"
    report_path = tmp_path / "reports" / "candidate_scale.json"
    build_bm25_index(skills, bm25_path, contracts=contracts)
    provider = DeterministicProvider()

    with pytest.raises(CandidateRetrievalError, match="exact-field temporary hits"):
        retrieve_candidate_pairs_large_scale(
            contracts,
            skills,
            provider=provider,
            bm25_path=bm25_path,
            store_path=tmp_path / "embeddings.json",
            scale_report_path=report_path,
            exact_hit_budget_bytes=1,
            candidate_top_k=3,
            faiss_threads=2,
            bm25_workers=2,
        )

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["exact_cross_pair_count"] == 3
    assert provider.calls == []

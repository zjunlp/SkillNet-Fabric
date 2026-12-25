from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from skillfabric.graph.models import EvidenceRef
from skillfabric.graph.semantic.models import (
    CandidateHit,
    CandidatePair,
    CandidateRetrievalResult,
)

import skillfabric_experiments.graph_build.large_scale.candidate_checkpoint as checkpoint_module
from skillfabric_experiments.graph_build.large_scale.candidate_checkpoint import (
    CANDIDATE_ALGORITHM_ID,
    CandidateCheckpointError,
    CandidateCheckpointIdentity,
    discard_uncommitted_candidate_checkpoint,
    load_candidate_checkpoint,
    write_candidate_checkpoint,
)


def _digest(character: str) -> str:
    return "sha256:" + character * 64


def _identity() -> CandidateCheckpointIdentity:
    return CandidateCheckpointIdentity(
        build_request_sha256=_digest("1"),
        contracts_sha256=_digest("2"),
        bm25_sha256=_digest("3"),
        embedding_metadata_sha256=_digest("4"),
        embedding_matrix_sha256=_digest("5"),
    )


def _retrieval() -> CandidateRetrievalResult:
    pair = CandidatePair(
        skill_a="skill:a",
        skill_b="skill:b",
        hits=(
            CandidateHit(
                channel="handoff",
                query_skill="skill:a",
                matched_skill="skill:b",
                rank=1,
                query_field="produces:artifact",
                matched_field="requires:artifact",
                evidence=(
                    EvidenceRef(skill="skill:a", line=2, text="Produces an artifact."),
                    EvidenceRef(skill="skill:b", line=3, text="Requires an artifact."),
                ),
            ),
            CandidateHit(
                channel="lexical",
                query_skill="skill:b",
                matched_skill="skill:a",
                rank=4,
            ),
        ),
    )
    return CandidateRetrievalResult(
        pairs=(pair,),
        metrics={
            "model_id": "openai/bge-m3",
            "dimension": 1024,
            "candidate_pair_count": 1,
        },
    )


def _retrieval_with_embedding_metrics(
    *,
    embedded_record_count: int,
    cache_hit_count: int,
    new_embedding_count: int,
) -> CandidateRetrievalResult:
    retrieval = _retrieval()
    return CandidateRetrievalResult(
        pairs=retrieval.pairs,
        metrics={
            **retrieval.metrics,
            "embedded_record_count": embedded_record_count,
            "cache_hit_count": cache_hit_count,
            "new_embedding_count": new_embedding_count,
            "empty_source_contract_count": 1,
        },
    )


def test_candidate_checkpoint_round_trips_complete_pair_payload(tmp_path: Path) -> None:
    retrieval = _retrieval()

    manifest = write_candidate_checkpoint(
        tmp_path,
        retrieval=retrieval,
        identity=_identity(),
    )
    loaded = load_candidate_checkpoint(tmp_path, identity=_identity())

    assert loaded == retrieval
    assert manifest["algorithm_id"] == CANDIDATE_ALGORITHM_ID
    assert manifest["pairs"]["pair_count"] == 1
    assert manifest["pairs"]["sha256"].startswith("sha256:")


def test_candidate_checkpoint_rejects_tampered_rows(tmp_path: Path) -> None:
    write_candidate_checkpoint(
        tmp_path,
        retrieval=_retrieval(),
        identity=_identity(),
    )
    rows = tmp_path / "candidate_pairs.jsonl"
    rows.write_text(rows.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    with pytest.raises(CandidateCheckpointError, match="integrity"):
        load_candidate_checkpoint(tmp_path, identity=_identity())


def test_candidate_checkpoint_rejects_input_drift(tmp_path: Path) -> None:
    identity = _identity()
    write_candidate_checkpoint(
        tmp_path,
        retrieval=_retrieval(),
        identity=identity,
    )

    with pytest.raises(CandidateCheckpointError, match="identity"):
        load_candidate_checkpoint(
            tmp_path,
            identity=replace(identity, contracts_sha256=_digest("9")),
        )


@pytest.mark.parametrize(
    ("cache_hit_count", "new_embedding_count"),
    [(10, 1), (11, 0)],
)
def test_candidate_checkpoint_rebinds_route_only_embedding_extension(
    tmp_path: Path,
    cache_hit_count: int,
    new_embedding_count: int,
) -> None:
    identity = _identity()
    replacement = replace(
        identity,
        embedding_metadata_sha256=_digest("6"),
        embedding_matrix_sha256=_digest("7"),
    )
    initial = _retrieval_with_embedding_metrics(
        embedded_record_count=10,
        cache_hit_count=10,
        new_embedding_count=0,
    )
    repaired = _retrieval_with_embedding_metrics(
        embedded_record_count=11,
        cache_hit_count=cache_hit_count,
        new_embedding_count=new_embedding_count,
    )
    write_candidate_checkpoint(tmp_path, retrieval=initial, identity=identity)

    manifest = checkpoint_module.rebind_route_only_embedding_extension(
        tmp_path,
        current_identity=identity,
        replacement_identity=replacement,
        retrieval=repaired,
        added_skill_ids=frozenset({"skill:empty"}),
    )

    assert manifest["inputs"] == replacement.to_dict()
    assert manifest["retrieval_metrics"] == repaired.metrics
    assert load_candidate_checkpoint(tmp_path, identity=replacement) == repaired
    with pytest.raises(CandidateCheckpointError, match="identity"):
        load_candidate_checkpoint(tmp_path, identity=identity)


@pytest.mark.parametrize(
    ("replacement", "added_skill_ids", "error"),
    [
        (
            replace(
                _identity(),
                contracts_sha256=_digest("9"),
                embedding_metadata_sha256=_digest("6"),
                embedding_matrix_sha256=_digest("7"),
            ),
            frozenset({"skill:empty"}),
            "non-embedding",
        ),
        (
            replace(
                _identity(),
                embedding_metadata_sha256=_digest("6"),
                embedding_matrix_sha256=_digest("7"),
            ),
            frozenset({"skill:a"}),
            "candidate pair",
        ),
    ],
)
def test_candidate_checkpoint_rebind_rejects_unsafe_extension(
    tmp_path: Path,
    replacement: CandidateCheckpointIdentity,
    added_skill_ids: frozenset[str],
    error: str,
) -> None:
    identity = _identity()
    initial = _retrieval_with_embedding_metrics(
        embedded_record_count=10,
        cache_hit_count=10,
        new_embedding_count=0,
    )
    repaired = _retrieval_with_embedding_metrics(
        embedded_record_count=11,
        cache_hit_count=10,
        new_embedding_count=1,
    )
    write_candidate_checkpoint(tmp_path, retrieval=initial, identity=identity)

    with pytest.raises(CandidateCheckpointError, match=error):
        checkpoint_module.rebind_route_only_embedding_extension(
            tmp_path,
            current_identity=identity,
            replacement_identity=replacement,
            retrieval=repaired,
            added_skill_ids=added_skill_ids,
        )

    assert load_candidate_checkpoint(tmp_path, identity=identity) == initial


def test_candidate_checkpoint_rejects_noncanonical_hits_before_writing(tmp_path: Path) -> None:
    canonical = _retrieval()
    pair = canonical.pairs[0]
    retrieval = CandidateRetrievalResult(
        pairs=(
            CandidatePair(
                skill_a=pair.skill_a,
                skill_b=pair.skill_b,
                hits=tuple(reversed(pair.hits)),
            ),
        ),
        metrics=canonical.metrics,
    )

    with pytest.raises(CandidateCheckpointError, match="canonical"):
        write_candidate_checkpoint(
            tmp_path,
            retrieval=retrieval,
            identity=_identity(),
        )

    assert not (tmp_path / "candidate_pairs.jsonl").exists()
    assert not (tmp_path / "candidate_pairs.manifest.json").exists()


def test_candidate_checkpoint_discards_only_uncommitted_rows(tmp_path: Path) -> None:
    rows = tmp_path / "candidate_pairs.jsonl"
    rows.write_text("interrupted\n", encoding="utf-8")
    (tmp_path / "candidate_pairs.manifest.json.tmp").write_text(
        "interrupted\n",
        encoding="utf-8",
    )

    discard_uncommitted_candidate_checkpoint(tmp_path)

    assert not rows.exists()
    assert not (tmp_path / "candidate_pairs.manifest.json.tmp").exists()

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from skillfabric.graph.semantic.models import EmbeddingRecord
from skillfabric.indexing.bm25 import build_bm25_index
from skillfabric.registry.models import SkillNode
from skillfabric.storage import Workspace

from skillfabric_experiments.core.retrieval import (
    clear_embedding_cache,
    retrieve_seed_candidates,
)
from skillfabric_experiments.graph_build.large_scale.embedding_store import (
    BinaryEmbeddingStoreError,
    write_binary_embedding_store,
)


class QueryEmbeddingProvider:
    model_id = "test-embedding"
    dimension = 3

    def embed_query(self, _query: str) -> list[float]:
        return [0.8, 0.2, 0.0]


def _skills() -> dict[str, SkillNode]:
    return {
        skill.id: skill
        for skill in (
            SkillNode("skill:alpha", "skill", "alpha", "alpha search", "a" * 64),
            SkillNode("skill:beta", "skill", "beta", "beta search", "b" * 64),
            SkillNode("skill:gamma", "skill", "gamma", "other", "c" * 64),
        )
    }


def _records() -> list[EmbeddingRecord]:
    return [
        EmbeddingRecord(
            key=f"skill:{skill_id}",
            skill_id=skill_id,
            kind="skill",
            field_name="",
            text_hash=skill_id,
            vector=vector,
        )
        for skill_id, vector in (
            ("skill:alpha", (1.0, 0.0, 0.0)),
            ("skill:beta", (0.0, 1.0, 0.0)),
            ("skill:gamma", (0.0, 0.0, 1.0)),
        )
    ]


def _workspace(tmp_path: Path, *, binary: bool) -> Workspace:
    root = tmp_path / ("binary" if binary else "legacy")
    workspace = Workspace(root)
    workspace.ensure()
    skills = list(_skills().values())
    build_bm25_index(skills, workspace.graph_dir / "bm25.sqlite")
    embedding_path = workspace.graph_dir / "embeddings.json"
    if binary:
        write_binary_embedding_store(
            embedding_path,
            model_id="test-embedding",
            dimension=3,
            records=_records(),
        )
    else:
        embedding_path.write_text(
            json.dumps(
                {
                    "model_id": "test-embedding",
                    "dimension": 3,
                    "records": [record.to_dict() for record in _records()],
                }
            ),
            encoding="utf-8",
        )
    return workspace


def test_binary_retrieval_preserves_deterministic_ranking(tmp_path: Path) -> None:
    skills = _skills()
    provider = QueryEmbeddingProvider()
    current = retrieve_seed_candidates(
        _workspace(tmp_path, binary=True),
        "alpha search",
        skills,
        limit=3,
        env_file=None,
        embedding_provider=provider,
    )

    assert [candidate.skill_id for candidate in current] == [
        "skill:alpha",
        "skill:beta",
        "skill:gamma",
    ]


def test_retrieval_rejects_legacy_embedding_store(tmp_path: Path) -> None:
    with pytest.raises(BinaryEmbeddingStoreError, match="canonical fields"):
        retrieve_seed_candidates(
            _workspace(tmp_path, binary=False),
            "alpha search",
            _skills(),
            limit=3,
            env_file=None,
            embedding_provider=QueryEmbeddingProvider(),
        )


def test_binary_retrieval_reuses_cached_index(tmp_path: Path, monkeypatch) -> None:
    from skillfabric_experiments.core import retrieval

    workspace = _workspace(tmp_path, binary=True)
    original = retrieval.load_binary_embedding_store
    calls = 0

    def counted_loader(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    clear_embedding_cache()
    monkeypatch.setattr(retrieval, "load_binary_embedding_store", counted_loader)
    for _ in range(2):
        retrieve_seed_candidates(
            workspace,
            "alpha search",
            _skills(),
            limit=3,
            env_file=None,
            embedding_provider=QueryEmbeddingProvider(),
        )

    assert calls == 1


def test_binary_retrieval_loads_index_once_under_concurrency(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from skillfabric_experiments.core import retrieval

    workspace = _workspace(tmp_path, binary=True)
    original = retrieval.load_binary_embedding_store
    calls = 0

    def counted_loader(*args, **kwargs):
        nonlocal calls
        calls += 1
        time.sleep(0.02)
        return original(*args, **kwargs)

    clear_embedding_cache()
    monkeypatch.setattr(retrieval, "load_binary_embedding_store", counted_loader)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(
            pool.map(
                lambda _index: retrieve_seed_candidates(
                    workspace,
                    "alpha search",
                    _skills(),
                    limit=3,
                    env_file=None,
                    embedding_provider=QueryEmbeddingProvider(),
                ),
                range(8),
            )
        )

    assert calls == 1
    assert all(result == results[0] for result in results)

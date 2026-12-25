from __future__ import annotations

from dataclasses import replace

import pytest

from skillfabric_experiments.graph_build.models import (
    DEFAULT_RUNTIME_TUNING,
    FORMAL_BUILD_PROTOCOL,
    BuildRuntimeTuning,
)


def test_formal_protocol_contains_only_quality_affecting_parameters() -> None:
    payload = FORMAL_BUILD_PROTOCOL.to_dict()

    assert payload["candidate_top_k"] == 8
    assert payload["embedding"] == {
        "model_id": "openai/bge-m3",
        "dimension": 1024,
    }
    assert payload["cycle_prompt"]["id"] == "large_scale_dependency_cycle"
    assert len(payload["cycle_prompt"]["fingerprint"]) == 64
    serialized = repr(payload)
    for runtime_key in ("batch_size", "concurrency", "timeout", "retries"):
        assert runtime_key not in serialized


def test_runtime_tuning_does_not_change_cache_compatibility_protocol() -> None:
    adjusted = replace(
        DEFAULT_RUNTIME_TUNING,
        embedding_batch_size=32,
        embedding_concurrency=7,
        contract_llm_concurrency=80,
        relation_llm_concurrency=48,
        cycle_llm_concurrency=320,
        llm_rate_limit_per_minute=180.0,
    )

    assert adjusted != DEFAULT_RUNTIME_TUNING
    assert not set(adjusted.to_dict()).intersection(FORMAL_BUILD_PROTOCOL.to_dict())


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("embedding_batch_size", 0),
        ("embedding_concurrency", True),
        ("embedding_timeout_seconds", float("inf")),
        ("embedding_max_retries", -1),
        ("contract_llm_concurrency", 0),
        ("relation_llm_concurrency", 0),
        ("cycle_llm_concurrency", 0),
        ("llm_timeout_seconds", 0),
        ("llm_max_retries", -1),
        ("llm_retry_backoff_seconds", float("nan")),
        ("llm_rate_limit_per_minute", -1.0),
        ("llm_progress_every", 0),
        ("llm_checkpoint_interval", 0),
        ("llm_circuit_breaker_threshold", 0),
        ("faiss_threads", 0),
        ("bm25_workers", 0),
    ],
)
def test_runtime_tuning_rejects_invalid_values(field: str, value: object) -> None:
    with pytest.raises(ValueError, match=field):
        BuildRuntimeTuning(**{field: value})


def test_runtime_tuning_serialization_is_explicit_and_stable() -> None:
    assert DEFAULT_RUNTIME_TUNING.to_dict() == {
        "embedding_batch_size": 64,
        "embedding_concurrency": 16,
        "embedding_timeout_seconds": 60.0,
        "embedding_max_retries": 8,
        "contract_llm_concurrency": 96,
        "relation_llm_concurrency": 64,
        "cycle_llm_concurrency": 384,
        "llm_timeout_seconds": 300.0,
        "llm_max_retries": 8,
        "llm_retry_backoff_seconds": 8.0,
        "llm_rate_limit_per_minute": 180.0,
        "llm_progress_every": 100,
        "llm_checkpoint_interval": 100,
        "llm_circuit_breaker_threshold": 10,
        "faiss_threads": 64,
        "faiss_query_batch_rows": 4096,
        "bm25_workers": 64,
        "resource_min_available_memory_gib": 16.0,
    }


def test_formal_protocol_locks_relation_batching_strategy() -> None:
    assert FORMAL_BUILD_PROTOCOL.to_dict()["relation_batching"] == {
        "strategy": "shared_endpoint_greedy",
        "max_pairs": 4,
        "max_prompt_tokens": 48_000,
    }

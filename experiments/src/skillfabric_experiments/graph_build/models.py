"""Strict data models for shared experiment graph construction."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from pathlib import Path, PurePosixPath
from typing import Any

from skillfabric_experiments.graph_build.large_scale.prompting import (
    LARGE_SCALE_CONTRACT_PROMPT_FINGERPRINT,
    LARGE_SCALE_CONTRACT_PROMPT_ID,
    LARGE_SCALE_CYCLE_PROMPT_FINGERPRINT,
    LARGE_SCALE_CYCLE_PROMPT_ID,
    LARGE_SCALE_RELATION_PROMPT_FINGERPRINT,
    LARGE_SCALE_RELATION_PROMPT_ID,
)

_SHA256 = re.compile(r"sha256:[0-9a-f]{64}")
_CANONICAL_ID = re.compile(r"skill:[^\s/\\\x00]+-[0-9a-f]{16}")
_BUILD_RECORD_FIELDS = {
    "id",
    "name",
    "description",
    "content_hash",
    "layer_id",
    "skill_md_path",
}


class GraphKind(StrEnum):
    """The two independently published graph closures."""

    G_SR = "G_SR"
    G_SB = "G_SB"


@dataclass(frozen=True, slots=True)
class GraphDefinition:
    graph: GraphKind
    corpus_id: str
    included_layers: tuple[str, ...]
    excluded_layers: tuple[str, ...]
    skill_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.graph, GraphKind):
            raise ValueError("graph must be a GraphKind")
        _required_text(self.corpus_id, "corpus_id")
        _layer_tuple(self.included_layers, "included_layers")
        _layer_tuple(self.excluded_layers, "excluded_layers")
        if set(self.included_layers).intersection(self.excluded_layers):
            raise ValueError("included and excluded layers must be disjoint")
        if type(self.skill_count) is not int or self.skill_count < 1:
            raise ValueError("skill_count must be a positive integer")


@dataclass(frozen=True, slots=True)
class BuildRecord:
    """The only layer metadata admitted by the graph loader."""

    id: str
    name: str
    description: str
    content_hash: str
    layer_id: str
    skill_md_path: str

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or _CANONICAL_ID.fullmatch(self.id) is None:
            raise ValueError("build record id must be a canonical Skill ID")
        _required_text(self.name, "build record name")
        if not isinstance(self.description, str):
            raise ValueError("build record description must be a string")
        if not isinstance(self.content_hash, str) or _SHA256.fullmatch(self.content_hash) is None:
            raise ValueError("build record content_hash must be a prefixed SHA-256 digest")
        _required_text(self.layer_id, "build record layer_id")
        _safe_relative_path(self.skill_md_path, "build record skill_md_path")

    @classmethod
    def from_dict(cls, payload: Any) -> BuildRecord:
        if not isinstance(payload, dict) or set(payload) != _BUILD_RECORD_FIELDS:
            raise ValueError("build record must use the canonical fields")
        return cls(
            id=payload["id"],
            name=payload["name"],
            description=payload["description"],
            content_hash=payload["content_hash"],
            layer_id=payload["layer_id"],
            skill_md_path=payload["skill_md_path"],
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "content_hash": self.content_hash,
            "layer_id": self.layer_id,
            "skill_md_path": self.skill_md_path,
        }


@dataclass(frozen=True, slots=True)
class PreparedCorpus:
    graph: GraphKind
    root: Path
    definition: GraphDefinition
    nodes: tuple[tuple[str, str], ...]
    nodes_sha256: str
    manifest_sha256: str
    build_records_sha256: str

    def __post_init__(self) -> None:
        if self.graph != self.definition.graph:
            raise ValueError("prepared corpus graph does not match its definition")
        if len(self.nodes) != self.definition.skill_count:
            raise ValueError("prepared corpus node count does not match its definition")
        for value in (
            self.nodes_sha256,
            self.manifest_sha256,
            self.build_records_sha256,
        ):
            if _SHA256.fullmatch(value) is None:
                raise ValueError("prepared corpus digests must be prefixed SHA-256 values")


@dataclass(frozen=True, slots=True)
class BuildProtocol:
    builder_model: str
    provider_model: str
    reasoning_effort: str
    embedding_model: str
    embedding_dimension: int
    candidate_top_k: int
    contract_prompt_id: str
    contract_prompt_fingerprint: str
    relation_prompt_id: str
    relation_prompt_fingerprint: str
    cycle_prompt_id: str
    cycle_prompt_fingerprint: str
    relation_batching_strategy: str
    relation_max_pairs: int
    relation_max_prompt_tokens: int

    def __post_init__(self) -> None:
        for name in (
            "builder_model",
            "provider_model",
            "reasoning_effort",
            "embedding_model",
            "contract_prompt_id",
            "contract_prompt_fingerprint",
            "relation_prompt_id",
            "relation_prompt_fingerprint",
            "cycle_prompt_id",
            "cycle_prompt_fingerprint",
            "relation_batching_strategy",
        ):
            _required_text(getattr(self, name), name)
        for name in (
            "embedding_dimension",
            "candidate_top_k",
            "relation_max_pairs",
            "relation_max_prompt_tokens",
        ):
            _positive_int(getattr(self, name), name)

    def builder_dict(self) -> dict[str, str]:
        return {
            "model": self.builder_model,
            "provider_model": self.provider_model,
            "reasoning_effort": self.reasoning_effort,
        }

    def embedding_dict(self) -> dict[str, str | int]:
        return {
            "model_id": self.embedding_model,
            "dimension": self.embedding_dimension,
        }

    def cache_protocol_dict(self) -> dict[str, dict[str, str]]:
        return {
            "contract_prompt": {
                "id": self.contract_prompt_id,
                "fingerprint": self.contract_prompt_fingerprint,
            },
            "relation_prompt": {
                "id": self.relation_prompt_id,
                "fingerprint": self.relation_prompt_fingerprint,
            },
            "cycle_prompt": {
                "id": self.cycle_prompt_id,
                "fingerprint": self.cycle_prompt_fingerprint,
            },
        }

    def relation_batching_dict(self) -> dict[str, str | int]:
        return {
            "strategy": self.relation_batching_strategy,
            "max_pairs": self.relation_max_pairs,
            "max_prompt_tokens": self.relation_max_prompt_tokens,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "builder": self.builder_dict(),
            "embedding": self.embedding_dict(),
            "candidate_top_k": self.candidate_top_k,
            "relation_batching": self.relation_batching_dict(),
            **self.cache_protocol_dict(),
        }


@dataclass(frozen=True, slots=True)
class BuildRuntimeTuning:
    embedding_batch_size: int = 64
    embedding_concurrency: int = 16
    embedding_timeout_seconds: float = 60.0
    embedding_max_retries: int = 8
    contract_llm_concurrency: int = 96
    relation_llm_concurrency: int = 64
    cycle_llm_concurrency: int = 384
    llm_timeout_seconds: float = 300.0
    llm_max_retries: int = 8
    llm_retry_backoff_seconds: float = 8.0
    llm_rate_limit_per_minute: float = 180.0
    llm_progress_every: int = 100
    llm_checkpoint_interval: int = 100
    llm_circuit_breaker_threshold: int = 10
    faiss_threads: int = 64
    faiss_query_batch_rows: int = 4096
    bm25_workers: int = 64
    resource_min_available_memory_gib: float = 16.0

    def __post_init__(self) -> None:
        for name in (
            "embedding_batch_size",
            "embedding_concurrency",
            "contract_llm_concurrency",
            "relation_llm_concurrency",
            "cycle_llm_concurrency",
            "llm_progress_every",
            "llm_checkpoint_interval",
            "llm_circuit_breaker_threshold",
            "faiss_threads",
            "faiss_query_batch_rows",
            "bm25_workers",
        ):
            _positive_int(getattr(self, name), name)
        for name in ("embedding_max_retries", "llm_max_retries"):
            _nonnegative_int(getattr(self, name), name)
        for name in ("embedding_timeout_seconds", "llm_timeout_seconds"):
            _positive_finite(getattr(self, name), name)
        _positive_finite(
            self.resource_min_available_memory_gib,
            "resource_min_available_memory_gib",
        )
        for name in ("llm_retry_backoff_seconds", "llm_rate_limit_per_minute"):
            _nonnegative_finite(getattr(self, name), name)

    def to_dict(self) -> dict[str, int | float]:
        return {
            "embedding_batch_size": self.embedding_batch_size,
            "embedding_concurrency": self.embedding_concurrency,
            "embedding_timeout_seconds": self.embedding_timeout_seconds,
            "embedding_max_retries": self.embedding_max_retries,
            "contract_llm_concurrency": self.contract_llm_concurrency,
            "relation_llm_concurrency": self.relation_llm_concurrency,
            "cycle_llm_concurrency": self.cycle_llm_concurrency,
            "llm_timeout_seconds": self.llm_timeout_seconds,
            "llm_max_retries": self.llm_max_retries,
            "llm_retry_backoff_seconds": self.llm_retry_backoff_seconds,
            "llm_rate_limit_per_minute": self.llm_rate_limit_per_minute,
            "llm_progress_every": self.llm_progress_every,
            "llm_checkpoint_interval": self.llm_checkpoint_interval,
            "llm_circuit_breaker_threshold": self.llm_circuit_breaker_threshold,
            "faiss_threads": self.faiss_threads,
            "faiss_query_batch_rows": self.faiss_query_batch_rows,
            "bm25_workers": self.bm25_workers,
            "resource_min_available_memory_gib": self.resource_min_available_memory_gib,
        }


def _required_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{label} must be a non-empty trimmed string")
    return value


def _positive_int(value: Any, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive integer")


def _nonnegative_int(value: Any, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")


def _positive_finite(value: Any, label: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{label} must be a positive finite number")


def _nonnegative_finite(value: Any, label: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{label} must be a non-negative finite number")


def _layer_tuple(value: Any, label: str) -> None:
    if (
        not isinstance(value, tuple)
        or not value
        or len(value) != len(set(value))
        or any(not isinstance(item, str) or not item for item in value)
    ):
        raise ValueError(f"{label} must be a non-empty unique tuple of strings")


def _safe_relative_path(value: Any, label: str) -> PurePosixPath:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError(f"{label} must be a safe relative POSIX path")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"{label} must be a safe relative POSIX path")
    return path


FORMAL_GRAPH_DEFINITIONS = {
    GraphKind.G_SR: GraphDefinition(
        graph=GraphKind.G_SR,
        corpus_id="skillrouter-hard@locked",
        included_layers=("registry-base", "skillrouter-gold"),
        excluded_layers=("skillsbench-v1.1-gold",),
        skill_count=79_141,
    ),
    GraphKind.G_SB: GraphDefinition(
        graph=GraphKind.G_SB,
        corpus_id="skillsbench@1.1",
        included_layers=("registry-base", "skillsbench-v1.1-gold"),
        excluded_layers=("skillrouter-gold",),
        skill_count=79_154,
    ),
}

FORMAL_BUILD_PROTOCOL = BuildProtocol(
    builder_model="gpt-5.6-luna",
    provider_model="openai/responses/gpt-5.6-luna",
    reasoning_effort="medium",
    embedding_model="openai/bge-m3",
    embedding_dimension=1024,
    candidate_top_k=8,
    contract_prompt_id=LARGE_SCALE_CONTRACT_PROMPT_ID,
    contract_prompt_fingerprint=LARGE_SCALE_CONTRACT_PROMPT_FINGERPRINT,
    relation_prompt_id=LARGE_SCALE_RELATION_PROMPT_ID,
    relation_prompt_fingerprint=LARGE_SCALE_RELATION_PROMPT_FINGERPRINT,
    cycle_prompt_id=LARGE_SCALE_CYCLE_PROMPT_ID,
    cycle_prompt_fingerprint=LARGE_SCALE_CYCLE_PROMPT_FINGERPRINT,
    relation_batching_strategy="shared_endpoint_greedy",
    relation_max_pairs=4,
    relation_max_prompt_tokens=48_000,
)

DEFAULT_RUNTIME_TUNING = BuildRuntimeTuning()


__all__ = [
    "DEFAULT_RUNTIME_TUNING",
    "FORMAL_BUILD_PROTOCOL",
    "FORMAL_GRAPH_DEFINITIONS",
    "BuildProtocol",
    "BuildRecord",
    "BuildRuntimeTuning",
    "GraphDefinition",
    "GraphKind",
    "PreparedCorpus",
]

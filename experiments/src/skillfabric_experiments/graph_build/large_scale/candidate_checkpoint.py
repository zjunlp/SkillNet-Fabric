"""Durable, input-bound checkpoints for exact relation candidates."""

from __future__ import annotations

import math
import re
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from skillfabric.graph.models import EvidenceRef
from skillfabric.graph.semantic.models import (
    CandidateHit,
    CandidatePair,
    CandidateRetrievalResult,
)

from skillfabric_experiments.core.artifacts import (
    atomic_write_json,
    atomic_write_jsonl,
    file_sha256,
    iter_jsonl,
    read_json_object,
)

CANDIDATE_ALGORITHM_ID = "large-scale-exact-candidates-v1"
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
_MANIFEST_FIELDS = {
    "schema_version",
    "algorithm_id",
    "inputs",
    "pairs",
    "retrieval_metrics",
}
_INPUT_FIELDS = {
    "build_request_sha256",
    "contracts_sha256",
    "bm25_sha256",
    "embedding_metadata_sha256",
    "embedding_matrix_sha256",
}
_PAIR_DESCRIPTOR_FIELDS = {"path", "bytes", "sha256", "pair_count"}
_HIT_FIELDS = {
    "channel",
    "query_skill",
    "matched_skill",
    "rank",
    "query_field",
    "matched_field",
    "evidence",
}
_PAIR_FIELDS = {"skill_a", "skill_b", "hits"}
_CHANNELS = {"handoff", "explicit_reference", "similarity", "lexical"}
_CHANNEL_ORDER = {"handoff": 0, "explicit_reference": 1, "similarity": 2, "lexical": 3}
_PROGRESS_EVERY = 100_000


class CandidateCheckpointError(ValueError):
    """A candidate checkpoint is incomplete, corrupt, or input-incompatible."""


@dataclass(frozen=True, slots=True)
class CandidateCheckpointIdentity:
    build_request_sha256: str
    contracts_sha256: str
    bm25_sha256: str
    embedding_metadata_sha256: str
    embedding_matrix_sha256: str

    def __post_init__(self) -> None:
        for field_name in _INPUT_FIELDS:
            value = getattr(self, field_name)
            if not isinstance(value, str) or _DIGEST.fullmatch(value) is None:
                raise ValueError(f"candidate checkpoint {field_name} must be a SHA256 digest")

    def to_dict(self) -> dict[str, str]:
        return {
            "build_request_sha256": self.build_request_sha256,
            "contracts_sha256": self.contracts_sha256,
            "bm25_sha256": self.bm25_sha256,
            "embedding_metadata_sha256": self.embedding_metadata_sha256,
            "embedding_matrix_sha256": self.embedding_matrix_sha256,
        }

    @classmethod
    def from_dict(cls, payload: Any) -> CandidateCheckpointIdentity:
        if not isinstance(payload, dict) or set(payload) != _INPUT_FIELDS:
            raise CandidateCheckpointError("candidate checkpoint inputs are invalid")
        try:
            return cls(**payload)
        except (TypeError, ValueError) as exc:
            raise CandidateCheckpointError("candidate checkpoint inputs are invalid") from exc


def candidate_checkpoint_paths(cache_dir: str | Path) -> tuple[Path, Path]:
    root = Path(cache_dir)
    return root / "candidate_pairs.jsonl", root / "candidate_pairs.manifest.json"


def write_candidate_checkpoint(
    cache_dir: str | Path,
    *,
    retrieval: CandidateRetrievalResult,
    identity: CandidateCheckpointIdentity,
) -> dict[str, Any]:
    """Commit candidate rows first and the validating manifest last."""

    pairs_path, manifest_path = candidate_checkpoint_paths(cache_dir)
    if manifest_path.exists() or manifest_path.is_symlink():
        raise CandidateCheckpointError("candidate checkpoint manifest already exists")
    if pairs_path.exists() or pairs_path.is_symlink():
        raise CandidateCheckpointError("uncommitted candidate rows already exist")
    metrics = _validated_metrics(retrieval.metrics, pair_count=len(retrieval.pairs))
    try:
        for pair in retrieval.pairs:
            _validate_candidate_pair(pair)
        _validate_pair_sequence(retrieval.pairs)
    except (KeyError, TypeError, ValueError) as exc:
        raise CandidateCheckpointError(f"candidate retrieval is not canonical: {exc}") from exc
    atomic_write_jsonl(
        pairs_path,
        _serialized_pairs(retrieval.pairs, action="write"),
    )
    descriptor = {
        "path": pairs_path.name,
        "bytes": pairs_path.stat().st_size,
        "sha256": file_sha256(pairs_path),
        "pair_count": len(retrieval.pairs),
    }
    manifest = {
        "schema_version": 1,
        "algorithm_id": CANDIDATE_ALGORITHM_ID,
        "inputs": identity.to_dict(),
        "pairs": descriptor,
        "retrieval_metrics": metrics,
    }
    atomic_write_json(manifest_path, manifest)
    return manifest


def load_candidate_checkpoint(
    cache_dir: str | Path,
    *,
    identity: CandidateCheckpointIdentity,
) -> CandidateRetrievalResult | None:
    """Load a committed candidate set only after validating every bound input."""

    pairs_path, manifest_path = candidate_checkpoint_paths(cache_dir)
    pairs_present = pairs_path.exists() or pairs_path.is_symlink()
    manifest_present = manifest_path.exists() or manifest_path.is_symlink()
    if not pairs_present and not manifest_present:
        return None
    if not pairs_present or not manifest_present:
        raise CandidateCheckpointError("candidate checkpoint is incomplete")
    if pairs_path.is_symlink() or not pairs_path.is_file():
        raise CandidateCheckpointError("candidate rows must be a regular file")
    try:
        manifest = read_json_object(manifest_path, label="candidate checkpoint manifest")
    except (OSError, ValueError) as exc:
        raise CandidateCheckpointError(str(exc)) from exc
    if (
        set(manifest) != _MANIFEST_FIELDS
        or manifest.get("schema_version") != 1
        or manifest.get("algorithm_id") != CANDIDATE_ALGORITHM_ID
        or manifest.get("inputs") != identity.to_dict()
    ):
        raise CandidateCheckpointError("candidate checkpoint identity does not match")
    descriptor = manifest.get("pairs")
    if not isinstance(descriptor, dict) or set(descriptor) != _PAIR_DESCRIPTOR_FIELDS:
        raise CandidateCheckpointError("candidate checkpoint pair descriptor is invalid")
    if descriptor.get("path") != pairs_path.name:
        raise CandidateCheckpointError("candidate checkpoint pair path is invalid")
    size = descriptor.get("bytes")
    count = descriptor.get("pair_count")
    digest = descriptor.get("sha256")
    if (
        isinstance(size, bool)
        or not isinstance(size, int)
        or size < 0
        or isinstance(count, bool)
        or not isinstance(count, int)
        or count < 0
        or not isinstance(digest, str)
        or _DIGEST.fullmatch(digest) is None
    ):
        raise CandidateCheckpointError("candidate checkpoint pair descriptor is invalid")
    if pairs_path.stat().st_size != size or file_sha256(pairs_path) != digest:
        raise CandidateCheckpointError("candidate checkpoint rows failed integrity validation")
    try:
        pairs = tuple(
            _parsed_pairs(
                iter_jsonl(pairs_path, label="candidate checkpoint rows"),
                total=count,
            )
        )
    except (OSError, TypeError, ValueError) as exc:
        raise CandidateCheckpointError(f"invalid candidate checkpoint rows: {exc}") from exc
    if len(pairs) != count:
        raise CandidateCheckpointError("candidate checkpoint pair count does not match")
    _validate_pair_sequence(pairs)
    metrics = _validated_metrics(manifest.get("retrieval_metrics"), pair_count=count)
    return CandidateRetrievalResult(pairs=pairs, metrics=metrics)


def read_candidate_checkpoint_identity(
    cache_dir: str | Path,
) -> CandidateCheckpointIdentity:
    """Read the committed input identity without accepting its candidate rows."""

    _pairs_path, manifest_path = candidate_checkpoint_paths(cache_dir)
    try:
        manifest = read_json_object(manifest_path, label="candidate checkpoint manifest")
    except (OSError, ValueError) as exc:
        raise CandidateCheckpointError(str(exc)) from exc
    if (
        set(manifest) != _MANIFEST_FIELDS
        or manifest.get("schema_version") != 1
        or manifest.get("algorithm_id") != CANDIDATE_ALGORITHM_ID
    ):
        raise CandidateCheckpointError("candidate checkpoint manifest is invalid")
    return CandidateCheckpointIdentity.from_dict(manifest.get("inputs"))


def rebind_route_only_embedding_extension(
    cache_dir: str | Path,
    *,
    current_identity: CandidateCheckpointIdentity,
    replacement_identity: CandidateCheckpointIdentity,
    retrieval: CandidateRetrievalResult,
    added_skill_ids: frozenset[str],
) -> dict[str, Any]:
    """Rebind a validated checkpoint after adding candidate-ineligible Skill vectors."""

    if not added_skill_ids or any(
        not isinstance(item, str) or not item for item in added_skill_ids
    ):
        raise CandidateCheckpointError("route-only embedding extension Skill IDs are invalid")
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
    if any(added_skill_ids.intersection(pair.key) for pair in retrieval.pairs):
        raise CandidateCheckpointError(
            "route-only embedding extension Skill appears in a candidate pair"
        )

    pairs_path, manifest_path = candidate_checkpoint_paths(cache_dir)
    if pairs_path.is_symlink() or not pairs_path.is_file():
        raise CandidateCheckpointError("candidate rows must be a regular file")
    try:
        manifest = read_json_object(manifest_path, label="candidate checkpoint manifest")
    except (OSError, ValueError) as exc:
        raise CandidateCheckpointError(str(exc)) from exc
    if (
        set(manifest) != _MANIFEST_FIELDS
        or manifest.get("schema_version") != 1
        or manifest.get("algorithm_id") != CANDIDATE_ALGORITHM_ID
        or manifest.get("inputs") != current_identity.to_dict()
    ):
        raise CandidateCheckpointError("candidate checkpoint identity does not match")
    descriptor = manifest.get("pairs")
    if (
        not isinstance(descriptor, dict)
        or set(descriptor) != _PAIR_DESCRIPTOR_FIELDS
        or descriptor.get("path") != pairs_path.name
        or descriptor.get("pair_count") != len(retrieval.pairs)
    ):
        raise CandidateCheckpointError("candidate checkpoint pair descriptor is invalid")

    current_metrics = _validated_metrics(
        manifest.get("retrieval_metrics"),
        pair_count=len(retrieval.pairs),
    )
    replacement_metrics = _validated_metrics(
        retrieval.metrics,
        pair_count=len(retrieval.pairs),
    )
    mutable_metrics = {
        "cache_hit_count",
        "embedded_record_count",
        "new_embedding_count",
    }
    if {key: value for key, value in current_metrics.items() if key not in mutable_metrics} != {
        key: value for key, value in replacement_metrics.items() if key not in mutable_metrics
    }:
        raise CandidateCheckpointError(
            "route-only embedding extension changed candidate retrieval metrics"
        )
    current_count = current_metrics.get("embedded_record_count")
    replacement_count = replacement_metrics.get("embedded_record_count")
    cache_hit_count = replacement_metrics.get("cache_hit_count")
    new_embedding_count = replacement_metrics.get("new_embedding_count")
    if (
        type(current_count) is not int
        or type(replacement_count) is not int
        or type(cache_hit_count) is not int
        or type(new_embedding_count) is not int
        or replacement_count != current_count + len(added_skill_ids)
        or cache_hit_count < current_count
        or new_embedding_count < 0
        or cache_hit_count + new_embedding_count != replacement_count
    ):
        raise CandidateCheckpointError(
            "route-only embedding extension metrics do not match the added Skills"
        )

    rebound = {
        **manifest,
        "inputs": replacement_identity.to_dict(),
        "retrieval_metrics": replacement_metrics,
    }
    atomic_write_json(manifest_path, rebound)
    return rebound


def discard_uncommitted_candidate_checkpoint(cache_dir: str | Path) -> None:
    """Remove only staging or rows that were never committed by a manifest."""

    pairs_path, manifest_path = candidate_checkpoint_paths(cache_dir)
    for target in (pairs_path, manifest_path):
        temporary = target.with_name(target.name + ".tmp")
        if temporary.is_symlink() or (temporary.exists() and not temporary.is_file()):
            raise CandidateCheckpointError("candidate checkpoint staging must be a regular file")
        temporary.unlink(missing_ok=True)
    if (
        not manifest_path.exists()
        and not manifest_path.is_symlink()
        and (pairs_path.exists() or pairs_path.is_symlink())
    ):
        if pairs_path.is_symlink() or not pairs_path.is_file():
            raise CandidateCheckpointError("uncommitted candidate rows must be a regular file")
        pairs_path.unlink()


def _candidate_pair_from_dict(payload: dict[str, Any]) -> CandidatePair:
    if set(payload) != _PAIR_FIELDS:
        raise ValueError("candidate pair must use the canonical fields")
    skill_a = _required_string(payload["skill_a"], label="candidate skill_a")
    skill_b = _required_string(payload["skill_b"], label="candidate skill_b")
    raw_hits = payload["hits"]
    if not isinstance(raw_hits, list) or not raw_hits:
        raise ValueError("candidate hits must be a non-empty list")
    hits = tuple(_candidate_hit_from_dict(item) for item in raw_hits)
    pair = CandidatePair(skill_a=skill_a, skill_b=skill_b, hits=hits)
    _validate_candidate_pair(pair)
    return pair


def _validate_candidate_pair(pair: CandidatePair) -> None:
    endpoints = {pair.skill_a, pair.skill_b}
    if any({hit.query_skill, hit.matched_skill} != endpoints for hit in pair.hits):
        raise ValueError("candidate hit endpoints do not match its pair")
    _validate_hit_sequence(pair.hits)


def _serialized_pairs(
    pairs: tuple[CandidatePair, ...],
    *,
    action: str,
) -> Iterator[dict[str, Any]]:
    total = len(pairs)
    for completed, pair in enumerate(pairs, start=1):
        yield pair.to_dict()
        _log_progress(action, completed, total)
    if total == 0:
        _log_progress(action, 0, 0)


def _parsed_pairs(
    rows: Iterable[dict[str, Any]],
    *,
    total: int,
) -> Iterator[CandidatePair]:
    completed = 0
    for completed, payload in enumerate(rows, start=1):
        yield _candidate_pair_from_dict(payload)
        _log_progress("load", completed, total)
    if completed == 0:
        _log_progress("load", 0, total)


def _log_progress(action: str, completed: int, total: int) -> None:
    if completed != total and completed % _PROGRESS_EVERY != 0:
        return
    sys.stderr.write(f"[candidate-checkpoint] {action} {completed}/{total}\n")
    sys.stderr.flush()


def _candidate_hit_from_dict(payload: Any) -> CandidateHit:
    if not isinstance(payload, dict) or set(payload) != _HIT_FIELDS:
        raise ValueError("candidate hit must use the canonical fields")
    channel = payload["channel"]
    rank = payload["rank"]
    evidence = payload["evidence"]
    if channel not in _CHANNELS:
        raise ValueError("candidate hit channel is invalid")
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
        raise ValueError("candidate hit rank must be a positive integer")
    if not isinstance(evidence, list):
        raise ValueError("candidate hit evidence must be a list")
    return CandidateHit(
        channel=channel,
        query_skill=_required_string(payload["query_skill"], label="hit query_skill"),
        matched_skill=_required_string(payload["matched_skill"], label="hit matched_skill"),
        rank=rank,
        query_field=_string(payload["query_field"], label="hit query_field"),
        matched_field=_string(payload["matched_field"], label="hit matched_field"),
        evidence=tuple(EvidenceRef.from_dict(item) for item in evidence),
    )


def _validate_hit_sequence(hits: tuple[CandidateHit, ...]) -> None:
    keys = [
        (
            _CHANNEL_ORDER[hit.channel],
            hit.rank,
            hit.query_skill,
            hit.matched_skill,
            hit.query_field,
            hit.matched_field,
        )
        for hit in hits
    ]
    if keys != sorted(keys) or len(keys) != len(set(keys)):
        raise ValueError("candidate hits are not unique and canonical")


def _validate_pair_sequence(pairs: tuple[CandidatePair, ...]) -> None:
    keys = [pair.key for pair in pairs]
    if len(keys) != len(set(keys)):
        raise CandidateCheckpointError("candidate checkpoint contains duplicate pairs")
    ordered = sorted(
        pairs,
        key=lambda pair: (
            0 if "handoff" in pair.channels else 1,
            0 if "explicit_reference" in pair.channels else 1,
            pair.key,
        ),
    )
    if list(pairs) != ordered:
        raise CandidateCheckpointError("candidate checkpoint pairs are not canonical")


def _validated_metrics(value: Any, *, pair_count: int) -> dict[str, int | float | str]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise CandidateCheckpointError("candidate retrieval metrics must be an object")
    metrics: dict[str, int | float | str] = {}
    for key, item in value.items():
        if isinstance(item, bool) or not isinstance(item, (int, float, str)):
            raise CandidateCheckpointError("candidate retrieval metrics contain an invalid value")
        if isinstance(item, float) and not math.isfinite(item):
            raise CandidateCheckpointError("candidate retrieval metrics must be finite")
        metrics[key] = item
    if metrics.get("candidate_pair_count") != pair_count:
        raise CandidateCheckpointError("candidate retrieval metrics use the wrong pair count")
    return metrics


def _required_string(value: Any, *, label: str) -> str:
    text = _string(value, label=label)
    if not text:
        raise ValueError(f"{label} must not be empty")
    return text


def _string(value: Any, *, label: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string")
    return value


__all__ = [
    "CANDIDATE_ALGORITHM_ID",
    "CandidateCheckpointError",
    "CandidateCheckpointIdentity",
    "candidate_checkpoint_paths",
    "discard_uncommitted_candidate_checkpoint",
    "load_candidate_checkpoint",
    "read_candidate_checkpoint_identity",
    "rebind_route_only_embedding_extension",
    "write_candidate_checkpoint",
]

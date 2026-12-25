"""Immutable task-local candidate rankings for localization analysis."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from skillfabric.router.expansion import ExpansionResult, expand_semantic_candidates
from skillfabric.router.models import RouterSkillCandidate
from skillfabric.storage import Workspace

from skillfabric_experiments.core.retrieval import retrieve_seed_candidates
from skillfabric_experiments.skillrouter.artifacts import atomic_write_json, read_regular_bytes
from skillfabric_experiments.skillrouter.data import canonical_json_sha256, strict_json_loads
from skillfabric_experiments.skillrouter.localization_analysis.protocol import (
    PAPER_ANALYSIS_PROTOCOL,
    LocalizationAnalysisProtocol,
)
from skillfabric_experiments.skillrouter.models import BenchmarkTask

_SCHEMA_VERSION = 1
_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True, slots=True)
class TaskLocalizationRanking:
    """One task's prepared candidate order and graph identity."""

    task_id: str
    query_sha256: str
    graph_build_id: str
    graph_fingerprint: str
    protocol_id: str
    candidates: tuple[RouterSkillCandidate, ...]
    ranking_sha256: str

    @classmethod
    def create(
        cls,
        *,
        task: BenchmarkTask,
        graph_build_id: str,
        graph_fingerprint: str,
        candidates: Sequence[RouterSkillCandidate],
        protocol: LocalizationAnalysisProtocol = PAPER_ANALYSIS_PROTOCOL,
    ) -> TaskLocalizationRanking:
        if not isinstance(task, BenchmarkTask):
            raise ValueError("task must be a BenchmarkTask")
        build_id = _required_text(graph_build_id, "graph build ID")
        fingerprint = _required_sha256(graph_fingerprint, "graph fingerprint")
        canonical_candidates = tuple(candidates)
        if any(
            not isinstance(candidate, RouterSkillCandidate) for candidate in canonical_candidates
        ):
            raise ValueError("localization ranking candidates must be RouterSkillCandidate records")
        _validate_candidate_order(canonical_candidates, protocol)

        fields = {
            "schema_version": _SCHEMA_VERSION,
            "task_id": task.task_id,
            "query_sha256": canonical_json_sha256(task.instruction_text),
            "graph_build_id": build_id,
            "graph_fingerprint": fingerprint,
            "protocol_id": protocol.protocol_id,
            "candidates": [_candidate_to_dict(candidate) for candidate in canonical_candidates],
        }
        return cls(
            task_id=task.task_id,
            query_sha256=fields["query_sha256"],
            graph_build_id=build_id,
            graph_fingerprint=fingerprint,
            protocol_id=protocol.protocol_id,
            candidates=canonical_candidates,
            ranking_sha256=canonical_json_sha256(fields),
        )

    def prefix(
        self,
        localization_budget: int,
        *,
        protocol: LocalizationAnalysisProtocol = PAPER_ANALYSIS_PROTOCOL,
    ) -> tuple[RouterSkillCandidate, ...]:
        if localization_budget not in protocol.finite_budgets:
            raise ValueError("localization budget is not a finite analysis condition")
        return self.candidates[:localization_budget]

    def to_dict(self) -> dict[str, Any]:
        return {
            **self._content_dict(),
            "ranking_sha256": self.ranking_sha256,
        }

    def _content_dict(self) -> dict[str, Any]:
        return {
            "schema_version": _SCHEMA_VERSION,
            "task_id": self.task_id,
            "query_sha256": self.query_sha256,
            "graph_build_id": self.graph_build_id,
            "graph_fingerprint": self.graph_fingerprint,
            "protocol_id": self.protocol_id,
            "candidates": [_candidate_to_dict(candidate) for candidate in self.candidates],
        }

    @classmethod
    def from_dict(
        cls,
        payload: Any,
        *,
        protocol: LocalizationAnalysisProtocol = PAPER_ANALYSIS_PROTOCOL,
    ) -> TaskLocalizationRanking:
        if not isinstance(payload, dict) or set(payload) != {
            "schema_version",
            "task_id",
            "query_sha256",
            "graph_build_id",
            "graph_fingerprint",
            "protocol_id",
            "candidates",
            "ranking_sha256",
        }:
            raise ValueError("localization ranking must use the canonical fields")
        if payload["schema_version"] != _SCHEMA_VERSION:
            raise ValueError("unsupported localization ranking schema version")
        expected_digest = _required_sha256(payload["ranking_sha256"], "ranking digest")
        content = {key: value for key, value in payload.items() if key != "ranking_sha256"}
        if canonical_json_sha256(content) != expected_digest:
            raise ValueError("localization ranking digest mismatch")
        candidates_payload = payload["candidates"]
        if not isinstance(candidates_payload, list):
            raise ValueError("localization ranking candidates must be an array")
        candidates = tuple(
            RouterSkillCandidate.from_dict(_object(item, "candidate"))
            for item in candidates_payload
        )
        task_id = _required_text(payload["task_id"], "task ID")
        query_sha256 = _required_sha256(payload["query_sha256"], "query digest")
        graph_build_id = _required_text(payload["graph_build_id"], "graph build ID")
        graph_fingerprint = _required_sha256(payload["graph_fingerprint"], "graph fingerprint")
        protocol_id = _required_text(payload["protocol_id"], "protocol ID")
        if protocol_id != protocol.protocol_id:
            raise ValueError("localization ranking protocol mismatch")
        _validate_candidate_order(candidates, protocol)
        return cls(
            task_id=task_id,
            query_sha256=query_sha256,
            graph_build_id=graph_build_id,
            graph_fingerprint=graph_fingerprint,
            protocol_id=protocol_id,
            candidates=candidates,
            ranking_sha256=expected_digest,
        )


def prepare_task_ranking(
    task: BenchmarkTask,
    *,
    workspace: str | Path | Workspace,
    source: Any,
    graph_fingerprint: str,
    env_file: str | Path | None,
    protocol: LocalizationAnalysisProtocol = PAPER_ANALYSIS_PROTOCOL,
    retriever: Callable[..., list[RouterSkillCandidate]] = retrieve_seed_candidates,
    expander: Callable[..., ExpansionResult] = expand_semantic_candidates,
) -> TaskLocalizationRanking:
    """Run the configured retrieval and expansion contract for one label-free task."""

    if not isinstance(task, BenchmarkTask):
        raise ValueError("task must be a BenchmarkTask")
    skills = getattr(source, "skills", None)
    if not isinstance(skills, Mapping):
        raise ValueError("graph source must expose a skill mapping")
    graph_workspace = workspace if isinstance(workspace, Workspace) else Workspace(workspace)
    seeds = retriever(
        graph_workspace,
        task.instruction_text,
        skills,
        limit=protocol.retrieval_anchor_limit,
        env_file=env_file,
    )
    expanded = expander(
        seeds,
        source.core_edges,
        skills,
        max_depth=protocol.max_depth,
        limit=protocol.max_finite_budget,
    )
    candidates = tuple(expanded.candidates)
    unknown = sorted({candidate.skill_id for candidate in candidates} - set(skills))
    if unknown:
        raise ValueError("localization ranking contains a candidate outside the graph")
    return TaskLocalizationRanking.create(
        task=task,
        graph_build_id=_required_text(getattr(source, "build_id", None), "graph build ID"),
        graph_fingerprint=graph_fingerprint,
        candidates=candidates,
        protocol=protocol,
    )


def write_task_ranking(path: str | Path, ranking: TaskLocalizationRanking) -> None:
    if not isinstance(ranking, TaskLocalizationRanking):
        raise ValueError("ranking must be a TaskLocalizationRanking")
    atomic_write_json(path, ranking.to_dict())


def load_task_ranking(
    path: str | Path,
    *,
    task: BenchmarkTask,
    graph_build_id: str,
    graph_fingerprint: str,
    protocol: LocalizationAnalysisProtocol = PAPER_ANALYSIS_PROTOCOL,
) -> TaskLocalizationRanking:
    target = Path(path)
    payload = strict_json_loads(
        read_regular_bytes(target, label="localization ranking").decode("utf-8"),
        label=str(target),
    )
    if not isinstance(payload, dict):
        raise ValueError("localization ranking must be a JSON object")
    expected_query = canonical_json_sha256(task.instruction_text)
    if payload.get("task_id") != task.task_id or payload.get("query_sha256") != expected_query:
        raise ValueError("localization ranking query does not match the task")
    if payload.get("graph_build_id") != graph_build_id:
        raise ValueError("localization ranking graph build ID mismatch")
    if payload.get("graph_fingerprint") != graph_fingerprint:
        raise ValueError("localization ranking graph fingerprint mismatch")
    if payload.get("protocol_id") != protocol.protocol_id:
        raise ValueError("localization ranking protocol mismatch")
    return TaskLocalizationRanking.from_dict(payload, protocol=protocol)


def _required_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{label} must be non-empty trimmed text")
    return value


def _required_sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def _validate_seed_prefix(
    candidates: tuple[RouterSkillCandidate, ...],
    protocol: LocalizationAnalysisProtocol,
) -> None:
    seed_count = min(protocol.retrieval_anchor_limit, len(candidates))
    if not all(candidate.is_seed for candidate in candidates[:seed_count]):
        raise ValueError(f"localization ranking must begin with the {seed_count} retrieval anchors")
    if any(candidate.is_seed for candidate in candidates[seed_count:]):
        raise ValueError("only the retrieval anchors may be marked as seeds")


def _validate_candidate_order(
    candidates: tuple[RouterSkillCandidate, ...],
    protocol: LocalizationAnalysisProtocol,
) -> None:
    minimum = min(protocol.retrieval_anchor_limit, protocol.max_finite_budget)
    maximum = protocol.max_finite_budget
    if not minimum <= len(candidates) <= maximum:
        raise ValueError(
            f"localization ranking must contain between {minimum} and {maximum} candidates"
        )
    candidate_ids = tuple(candidate.skill_id for candidate in candidates)
    if len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError("localization ranking candidate IDs must be unique")
    if any(candidate.graph_depth > protocol.max_depth for candidate in candidates):
        raise ValueError("localization ranking exceeds the configured graph depth")
    _validate_seed_prefix(candidates, protocol)


def _candidate_to_dict(candidate: RouterSkillCandidate) -> dict[str, Any]:
    """Serialize without the display-oriented float rounding in the product model."""

    return {
        "skill_id": candidate.skill_id,
        "name": candidate.name,
        "score": float(candidate.score),
        "is_seed": candidate.is_seed,
        "retrieval_ranks": dict(sorted(candidate.retrieval_ranks.items())),
        "graph_depth": candidate.graph_depth,
        "introduced_by": [
            {
                "seed_skill": path.seed_skill,
                "steps": [
                    {
                        "source": step.source,
                        "target": step.target,
                        "edge_type": step.edge_type,
                        "semantic_source": step.semantic_source,
                        "semantic_target": step.semantic_target,
                        "confidence": float(step.confidence),
                        "reason": step.reason,
                    }
                    for step in path.steps
                ],
            }
            for path in candidate.introduced_by
        ],
    }


__all__ = [
    "TaskLocalizationRanking",
    "load_task_ranking",
    "prepare_task_ranking",
    "write_task_ranking",
]

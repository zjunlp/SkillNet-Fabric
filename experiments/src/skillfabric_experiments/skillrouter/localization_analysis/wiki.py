"""Projection and materialization of configured localization Wikis."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Any

from skillfabric.graph.models import Edge
from skillfabric.router.models import RouterAlternative, RouterBundle, RouterSkillCandidate
from skillfabric.storage import Workspace
from skillfabric.wiki.loader import WikiSource
from skillfabric.wiki.task_wiki import TaskWikiBuildResult
from skillfabric.wiki.task_wiki import materialize_task_wiki as build_wiki

from skillfabric_experiments.core.artifacts import (
    file_sha256_hex as file_sha256,
)
from skillfabric_experiments.core.artifacts import (
    tree_sha256_hex as tree_sha256,
)
from skillfabric_experiments.skillrouter.artifacts import read_regular_bytes
from skillfabric_experiments.skillrouter.data import canonical_json_sha256, strict_json_loads
from skillfabric_experiments.skillrouter.localization_analysis.protocol import (
    PAPER_ANALYSIS_PROTOCOL,
    LocalizationAnalysisProtocol,
)
from skillfabric_experiments.skillrouter.localization_analysis.ranking import (
    TaskLocalizationRanking,
)
from skillfabric_experiments.skillrouter.models import BenchmarkTask

FULL_POOL_QUERY = "SkillRouter full-pool control"


@dataclass(frozen=True, slots=True)
class WikiProjectionArtifact:
    """Content identity for one materialized query Wiki."""

    condition: str
    task_id: str | None
    candidate_count: int
    root: Path
    manifest_sha256: str
    tree_sha256: str


def project_ranking_bundle(
    task: BenchmarkTask,
    ranking: TaskLocalizationRanking,
    source: WikiSource,
    localization_budget: int,
    *,
    protocol: LocalizationAnalysisProtocol = PAPER_ANALYSIS_PROTOCOL,
) -> RouterBundle:
    """Project a finite prefix without changing ranking or adding alternatives."""

    _validate_inputs(task, ranking, source, protocol)
    candidates = ranking.prefix(localization_budget, protocol=protocol)
    candidate_ids = {candidate.skill_id for candidate in candidates}
    missing = sorted(candidate_ids - set(source.skills))
    if missing:
        raise ValueError("localization prefix contains a candidate outside the graph")
    graph_edges = tuple(
        sorted(
            (
                edge
                for edge in source.core_edges
                if edge.source in candidate_ids and edge.target in candidate_ids
            ),
            key=lambda edge: (edge.type, edge.source, edge.target, -edge.confidence),
        )
    )
    return RouterBundle(
        query=task.instruction_text,
        selected_skills=candidates,
        graph_edges=graph_edges,
        alternatives=_similarity_metadata(candidates, graph_edges, source),
    )


def full_pool_bundle(
    source: WikiSource,
    *,
    protocol: LocalizationAnalysisProtocol = PAPER_ANALYSIS_PROTOCOL,
) -> RouterBundle:
    """Construct the query-independent all-skill control bundle."""

    if not isinstance(source, WikiSource):
        raise ValueError("source must be a WikiSource")
    if len(source.skills) != protocol.full_pool_size:
        raise ValueError(f"full-pool source must contain exactly {protocol.full_pool_size} skills")
    candidates = tuple(
        RouterSkillCandidate(
            skill_id=skill_id,
            name=source.skills[skill_id].name,
            score=0.0,
        )
        for skill_id in sorted(source.skills)
    )
    edges = tuple(
        sorted(
            source.core_edges,
            key=lambda edge: (edge.type, edge.source, edge.target, -edge.confidence),
        )
    )
    return RouterBundle(
        query=FULL_POOL_QUERY,
        selected_skills=candidates,
        graph_edges=edges,
        alternatives=_similarity_metadata(candidates, edges, source),
    )


_materialize_query_wiki = partial(build_wiki, query_wiki_format=True)


def materialize_task_wiki(
    workspace: str | Path | Workspace,
    source: WikiSource,
    task: BenchmarkTask,
    ranking: TaskLocalizationRanking,
    localization_budget: int,
    *,
    target: str | Path,
    protocol: LocalizationAnalysisProtocol = PAPER_ANALYSIS_PROTOCOL,
    materializer: Callable[..., TaskWikiBuildResult] = _materialize_query_wiki,
) -> WikiProjectionArtifact:
    """Materialize and verify one finite Wiki projection."""

    bundle = project_ranking_bundle(
        task,
        ranking,
        source,
        localization_budget,
        protocol=protocol,
    )
    return _publish_projection(
        workspace,
        source,
        bundle,
        target,
        materializer,
        condition=protocol.condition_label(localization_budget),
        task_id=task.task_id,
    )


def materialize_full_pool_wiki(
    workspace: str | Path | Workspace,
    source: WikiSource,
    *,
    target: str | Path,
    protocol: LocalizationAnalysisProtocol = PAPER_ANALYSIS_PROTOCOL,
    materializer: Callable[..., TaskWikiBuildResult] = _materialize_query_wiki,
) -> WikiProjectionArtifact:
    """Materialize the shared all-skill control exactly once."""

    bundle = full_pool_bundle(source, protocol=protocol)
    return _publish_projection(
        workspace, source, bundle, target, materializer, condition="FULL", task_id=None
    )


def _publish_projection(
    workspace, source, bundle, target, materializer, *, condition: str, task_id: str | None
) -> WikiProjectionArtifact:
    """Expose a projection to the other Explorers only after its closure is verified."""
    directory = Path(target).expanduser().absolute()
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as tmp:
        result = materializer(workspace, bundle, trace_dir=Path(tmp), wiki_source=source)
        root = Path(tmp) / "task_wiki"
        if Path(result.root).absolute() != root:
            raise ValueError("query Wiki materializer returned an unexpected root")
        _remove_embedded_explorer(root)
        projection = inspect_wiki_projection(
            root,
            condition=condition,
            task_id=task_id,
            expected_query=bundle.query,
            expected_candidate_ids=tuple(c.skill_id for c in bundle.selected_skills),
        )
        target_root = directory / "query_wiki"
        root.rename(target_root)
    return replace(projection, root=target_root)


def inspect_wiki_projection(
    root: str | Path,
    *,
    condition: str,
    task_id: str | None,
    expected_query: str,
    expected_candidate_ids: Sequence[str],
) -> WikiProjectionArtifact:
    """Validate candidate closure and return content-addressed Wiki metadata."""

    wiki_root = Path(root).expanduser().absolute()
    if (wiki_root / "EXPLORER.md").exists():
        raise ValueError("analysis query Wiki must not contain an embedded Explorer prompt")
    candidate_ids = tuple(expected_candidate_ids)
    if len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError("expected Wiki candidate IDs must be unique")
    manifest_path = wiki_root / "manifest.json"
    payload = strict_json_loads(
        read_regular_bytes(manifest_path, label="query Wiki manifest").decode("utf-8"),
        label=str(manifest_path),
    )
    if not isinstance(payload, dict) or not isinstance(payload.get("skills"), list):
        raise ValueError("query Wiki manifest must contain a skills array")
    if payload.get("query") != expected_query:
        raise ValueError("query Wiki manifest query does not match the prepared task")
    manifest_ids: list[str] = []
    for row in payload["skills"]:
        if not isinstance(row, dict) or not isinstance(row.get("skill_id"), str):
            raise ValueError("query Wiki skill rows must contain skill_id")
        manifest_ids.append(row["skill_id"])
    if tuple(manifest_ids) != candidate_ids:
        raise ValueError("query Wiki manifest candidates do not match the prepared prefix")
    candidate_set = set(candidate_ids)
    alternatives = payload.get("alternatives", [])
    if not isinstance(alternatives, list):
        raise ValueError("query Wiki alternatives must be an array")
    for row in alternatives:
        if (
            not isinstance(row, dict)
            or {
                row.get("skill_id"),
                row.get("alternative_to"),
            }
            - candidate_set
        ):
            raise ValueError("query Wiki alternative references a candidate outside the prefix")
    edge_path = _inside(wiki_root, payload.get("semantic_edges_path"))
    for line_number, line in enumerate(
        read_regular_bytes(edge_path, label="query Wiki semantic edges")
        .decode("utf-8")
        .splitlines(),
        start=1,
    ):
        if not line.strip():
            continue
        edge_payload = strict_json_loads(line, label=f"{edge_path}:{line_number}")
        if (
            not isinstance(edge_payload, dict)
            or {
                edge_payload.get("source"),
                edge_payload.get("target"),
            }
            - candidate_set
        ):
            raise ValueError("query Wiki edge references a candidate outside the prefix")
        Edge.from_dict(edge_payload)
    return WikiProjectionArtifact(
        condition=condition,
        task_id=task_id,
        candidate_count=len(candidate_ids),
        root=wiki_root,
        manifest_sha256=file_sha256(manifest_path),
        tree_sha256=tree_sha256(wiki_root),
    )


def _validate_inputs(
    task: BenchmarkTask,
    ranking: TaskLocalizationRanking,
    source: WikiSource,
    protocol: LocalizationAnalysisProtocol,
) -> None:
    if not isinstance(task, BenchmarkTask):
        raise ValueError("task must be a BenchmarkTask")
    if not isinstance(ranking, TaskLocalizationRanking):
        raise ValueError("ranking must be a TaskLocalizationRanking")
    if not isinstance(source, WikiSource):
        raise ValueError("source must be a WikiSource")
    if ranking.task_id != task.task_id or ranking.query_sha256 != canonical_json_sha256(
        task.instruction_text
    ):
        raise ValueError("localization ranking query does not match the task")
    if ranking.graph_build_id != source.build_id:
        raise ValueError("localization ranking graph build ID mismatch")
    if ranking.protocol_id != protocol.protocol_id:
        raise ValueError("localization ranking protocol mismatch")


def _remove_embedded_explorer(wiki_root: Path) -> None:
    """Keep the runtime experiment prompt as the sole routing contract."""

    (wiki_root / "EXPLORER.md").unlink(missing_ok=True)


def _similarity_metadata(
    candidates: Sequence[RouterSkillCandidate],
    edges: Sequence[Edge],
    source: WikiSource,
) -> tuple[RouterAlternative, ...]:
    ranks = {candidate.skill_id: index for index, candidate in enumerate(candidates)}
    alternatives: dict[str, RouterAlternative] = {}
    priorities: dict[str, tuple[float, int, str]] = {}
    for edge in edges:
        if edge.type != "similar_to" or edge.source not in ranks or edge.target not in ranks:
            continue
        if ranks[edge.source] < ranks[edge.target]:
            selected_id, alternative_id = edge.source, edge.target
        else:
            selected_id, alternative_id = edge.target, edge.source
        priority = (-edge.confidence, ranks[selected_id], selected_id)
        if alternative_id in priorities and priorities[alternative_id] <= priority:
            continue
        alternatives[alternative_id] = RouterAlternative(
            skill_id=alternative_id,
            name=source.skills[alternative_id].name,
            alternative_to=selected_id,
            confidence=edge.confidence,
            reason=edge.reason,
        )
        priorities[alternative_id] = priority
    return tuple(
        sorted(
            alternatives.values(),
            key=lambda row: (-row.confidence, row.skill_id, row.alternative_to),
        )
    )


def _inside(root: Path, relative: Any) -> Path:
    if not isinstance(relative, str) or not relative or "\\" in relative:
        raise ValueError("query Wiki semantic edge path must be relative")
    logical = PurePosixPath(relative)
    if logical.is_absolute() or ".." in logical.parts:
        raise ValueError("query Wiki semantic edge path escapes the Wiki")
    target = root.joinpath(*logical.parts)
    try:
        target.absolute().relative_to(root)
    except ValueError as exc:
        raise ValueError("query Wiki semantic edge path escapes the Wiki") from exc
    return target


__all__ = [
    "FULL_POOL_QUERY",
    "WikiProjectionArtifact",
    "full_pool_bundle",
    "inspect_wiki_projection",
    "materialize_full_pool_wiki",
    "materialize_task_wiki",
    "project_ranking_bundle",
]

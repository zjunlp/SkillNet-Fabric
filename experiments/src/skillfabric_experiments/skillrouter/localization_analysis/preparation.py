"""Resumable preparation of the localization-exploration artifact store."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TypeVar

from skillfabric.storage import Workspace
from skillfabric.wiki.loader import WikiSource, load_wiki_source

from skillfabric_experiments.report import read
from skillfabric_experiments.skillrouter.config import (
    DATA_ROOT,
    DEFAULT_SCORED_TASKS,
    IDENTITY_ROOT,
    SKILLROUTER_ROOT,
)
from skillfabric_experiments.skillrouter.data import load_scored_tasks
from skillfabric_experiments.skillrouter.graph import validate_graph_workspace
from skillfabric_experiments.skillrouter.identity import load_identity_map
from skillfabric_experiments.skillrouter.localization_analysis.protocol import (
    PAPER_ANALYSIS_PROTOCOL,
    LocalizationAnalysisProtocol,
    graph_snapshot_sha256,
)
from skillfabric_experiments.skillrouter.localization_analysis.ranking import (
    TaskLocalizationRanking,
    load_task_ranking,
    prepare_task_ranking,
    write_task_ranking,
)
from skillfabric_experiments.skillrouter.localization_analysis.store import (
    LocalizationStoreManifest,
    PreparedWikiArtifact,
    load_localization_store,
    publish_localization_store,
)
from skillfabric_experiments.skillrouter.localization_analysis.wiki import (
    FULL_POOL_QUERY,
    inspect_wiki_projection,
    materialize_full_pool_wiki,
    materialize_task_wiki,
)
from skillfabric_experiments.skillrouter.models import BenchmarkTask

DEFAULT_STORE_ROOT = SKILLROUTER_ROOT / "analysis" / PAPER_ANALYSIS_PROTOCOL.protocol_id
DEFAULT_PREPARATION_PARALLEL = 8
_TaskT = TypeVar("_TaskT")
_ResultT = TypeVar("_ResultT")


@dataclass(frozen=True, slots=True)
class _PreparedTask:
    task_id: str
    ranking: TaskLocalizationRanking
    finite_wikis: tuple[tuple[str, PreparedWikiArtifact], ...]


def prepare_localization_store(
    *,
    store_root: str | Path = DEFAULT_STORE_ROOT,
    graph_workspace: str | Path,
    data_root: str | Path = DATA_ROOT,
    identity_root: str | Path = IDENTITY_ROOT,
    scored_tasks: str | Path = DEFAULT_SCORED_TASKS,
    env_file: str | Path,
    parallel: int = DEFAULT_PREPARATION_PARALLEL,
    published_inputs: Path | None = None,
    protocol: LocalizationAnalysisProtocol = PAPER_ANALYSIS_PROTOCOL,
) -> LocalizationStoreManifest:
    """Prepare missing rankings/Wikis and publish the complete store last."""

    if type(parallel) is not int or parallel <= 0:
        raise ValueError("parallel must be a positive integer")
    root = Path(store_root).expanduser().absolute()
    graph_root = Path(graph_workspace).expanduser().absolute()
    tasks = load_scored_tasks(data_root, scored_tasks_path=scored_tasks)
    if len(tasks) != protocol.scored_task_count:
        raise ValueError(
            "configured scored task count does not match the loaded roster: "
            f"{protocol.scored_task_count} != {len(tasks)}"
        )
    identities = load_identity_map(identity_root, data_root=data_root)
    graph_report = validate_graph_workspace(graph_root, identities)
    graph_digest = graph_snapshot_sha256(graph_report)
    fingerprint = graph_digest
    if published_inputs is not None:
        # The ranking fingerprint includes build metadata absent from the graph snapshot.
        released = read(published_inputs / "manifest.json")
        if released["graph_build_id"] != graph_report.build_id:
            raise ValueError("Released ranking and workspace graph differ")
        fingerprint = released["graph_fingerprint"]
    workspace = Workspace(graph_root)
    source = load_wiki_source(workspace)
    if source.build_id != graph_report.build_id:
        raise ValueError("validated graph build differs from the Wiki source")

    if (root / "manifest.json").exists():
        return load_localization_store(
            root,
            tasks=tasks,
            graph_build_id=graph_report.build_id,
            graph_fingerprint=fingerprint,
            protocol=protocol,
        ).manifest
    prepare_task = partial(
        _prepare_task_artifacts,
        root=root,
        workspace=workspace,
        source=source,
        graph_build_id=graph_report.build_id,
        graph_fingerprint=fingerprint,
        env_file=env_file,
        protocol=protocol,
        published_inputs=published_inputs,
    )
    prepared_tasks = _run_task_preparations(tasks, prepare_task, parallel=parallel)

    rankings = {}
    finite: dict[str, dict[str, PreparedWikiArtifact]] = {
        protocol.condition_label(budget): {} for budget in protocol.finite_budgets
    }
    for task, prepared in zip(tasks, prepared_tasks, strict=True):
        if prepared.task_id != task.task_id:
            raise RuntimeError("parallel preparation changed canonical task order")
        rankings[task.task_id] = prepared.ranking
        for label, artifact in prepared.finite_wikis:
            finite[label][task.task_id] = artifact

    full_target = root / "wikis" / "FULL"
    full_root = full_target / "query_wiki"
    full_ids = tuple(sorted(source.skills))
    full_projection = (
        inspect_wiki_projection(
            full_root,
            condition="FULL",
            task_id=None,
            expected_query=FULL_POOL_QUERY,
            expected_candidate_ids=full_ids,
        )
        if full_root.exists()
        else materialize_full_pool_wiki(
            workspace,
            source,
            target=full_target,
            protocol=protocol,
        )
    )
    full = PreparedWikiArtifact.from_verified_digests(
        store_root=root,
        root=full_projection.root,
        condition="FULL",
        task_id=None,
        candidate_count=protocol.full_pool_size,
        manifest_sha256=full_projection.manifest_sha256,
        tree_sha256=full_projection.tree_sha256,
    )

    final_graph_report = validate_graph_workspace(graph_root, identities)
    if (
        final_graph_report.build_id != graph_report.build_id
        or graph_snapshot_sha256(final_graph_report) != graph_digest
    ):
        raise RuntimeError("graph workspace changed while preparing localization artifacts")
    return publish_localization_store(
        root,
        tasks=tasks,
        graph_build_id=graph_report.build_id,
        graph_fingerprint=fingerprint,
        rankings=rankings,
        finite_wikis=finite,
        full_pool_wiki=full,
        preverified_artifacts=True,
        protocol=protocol,
    )


def _prepare_task_artifacts(
    task: BenchmarkTask,
    *,
    root: Path,
    workspace: Workspace,
    source: WikiSource,
    graph_build_id: str,
    graph_fingerprint: str,
    env_file: str | Path,
    protocol: LocalizationAnalysisProtocol,
    published_inputs: Path | None = None,
) -> _PreparedTask:
    ranking_path = root / "rankings" / f"{task.task_id}.json"
    if published_inputs is not None:
        ranking = load_task_ranking(
            published_inputs / "candidates" / ranking_path.name,
            task=task,
            graph_build_id=graph_build_id,
            graph_fingerprint=graph_fingerprint,
            protocol=protocol,
        )
        if ranking_path.exists():
            if (
                load_task_ranking(
                    ranking_path,
                    task=task,
                    graph_build_id=graph_build_id,
                    graph_fingerprint=graph_fingerprint,
                    protocol=protocol,
                )
                != ranking
            ):
                raise ValueError(f"Resumed ranking differs from release: {task.task_id}")
        else:
            write_task_ranking(ranking_path, ranking)
    elif ranking_path.exists():
        ranking = load_task_ranking(
            ranking_path,
            task=task,
            graph_build_id=graph_build_id,
            graph_fingerprint=graph_fingerprint,
            protocol=protocol,
        )
    else:
        ranking = prepare_task_ranking(
            task,
            workspace=workspace,
            source=source,
            graph_fingerprint=graph_fingerprint,
            env_file=env_file,
            protocol=protocol,
        )
        write_task_ranking(ranking_path, ranking)

    finite_wikis: list[tuple[str, PreparedWikiArtifact]] = []
    for budget in protocol.finite_budgets:
        label = protocol.condition_label(budget)
        target = root / "wikis" / label / task.task_id
        wiki_root = target / "query_wiki"
        expected_ids = tuple(
            candidate.skill_id for candidate in ranking.prefix(budget, protocol=protocol)
        )
        projection = (
            inspect_wiki_projection(
                wiki_root,
                condition=label,
                task_id=task.task_id,
                expected_query=task.instruction_text,
                expected_candidate_ids=expected_ids,
            )
            if wiki_root.exists()
            else materialize_task_wiki(
                workspace,
                source,
                task,
                ranking,
                budget,
                target=target,
                protocol=protocol,
            )
        )
        finite_wikis.append(
            (
                label,
                PreparedWikiArtifact.from_verified_digests(
                    store_root=root,
                    root=projection.root,
                    condition=label,
                    task_id=task.task_id,
                    candidate_count=len(expected_ids),
                    manifest_sha256=projection.manifest_sha256,
                    tree_sha256=projection.tree_sha256,
                ),
            )
        )
    return _PreparedTask(
        task_id=task.task_id,
        ranking=ranking,
        finite_wikis=tuple(finite_wikis),
    )


def _run_task_preparations(
    tasks: Sequence[_TaskT],
    prepare_task: Callable[[_TaskT], _ResultT],
    *,
    parallel: int,
) -> tuple[_ResultT, ...]:
    if not tasks:
        return ()
    if parallel == 1:
        return tuple(map(prepare_task, tasks))

    executor = ThreadPoolExecutor(
        max_workers=min(parallel, len(tasks)),
        thread_name_prefix="localization-prepare",
    )
    futures = {}
    results: dict[int, _ResultT] = {}
    try:
        futures = {executor.submit(prepare_task, task): index for index, task in enumerate(tasks)}
        for future in as_completed(futures):
            results[futures[future]] = future.result()
    except BaseException:
        executor.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        executor.shutdown(wait=True)
    return tuple(results[index] for index in range(len(tasks)))


__all__ = [
    "DEFAULT_PREPARATION_PARALLEL",
    "DEFAULT_STORE_ROOT",
    "prepare_localization_store",
]

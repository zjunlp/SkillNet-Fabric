"""SkillFabric-compatible facade over content-addressed prepared Wikis."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from skillfabric.router.models import RouterBundle, RouteResult
from skillfabric.router.traces import _create_trace_dir
from skillfabric.storage import Workspace
from skillfabric.wiki.explorer.agent import (
    WikiExplorerConfig,
    WikiExplorerRun,
    explore_task_wiki,
)
from skillfabric.wiki.explorer.validation import route_from_skill_package
from skillfabric.wiki.loader import WikiSource

from skillfabric_experiments.skillrouter.artifacts import atomic_write_json
from skillfabric_experiments.skillrouter.localization_analysis.protocol import (
    PAPER_ANALYSIS_PROTOCOL,
    LocalizationAnalysisProtocol,
)
from skillfabric_experiments.skillrouter.localization_analysis.ranking import load_task_ranking
from skillfabric_experiments.skillrouter.localization_analysis.store import LocalizationStore
from skillfabric_experiments.skillrouter.localization_analysis.wiki import (
    full_pool_bundle,
    project_ranking_bundle,
)
from skillfabric_experiments.skillrouter.models import BenchmarkTask

BundleResolver = Callable[[BenchmarkTask, int], RouterBundle]
Explorer = Callable[..., WikiExplorerRun]


class PreparedWikiFabric:
    """Run the production Explorer without recomputing task localization."""

    def __init__(
        self,
        *,
        workspace: str | Path,
        env_file: str | Path,
        store: LocalizationStore | Any,
        tasks: Sequence[BenchmarkTask],
        localization_budget: int,
        protocol: LocalizationAnalysisProtocol = PAPER_ANALYSIS_PROTOCOL,
        source: WikiSource | None = None,
        bundle_resolver: BundleResolver | None = None,
        explorer: Explorer = explore_task_wiki,
    ) -> None:
        self.workspace = Workspace(workspace)
        self.env_file = Path(env_file).expanduser().absolute()
        self.store = store
        self.tasks = _task_map(tasks)
        self.localization_budget = localization_budget
        self.protocol = protocol
        self.condition = protocol.condition_label(localization_budget)
        self.source = source
        if bundle_resolver is None and not isinstance(source, WikiSource):
            raise ValueError("a WikiSource is required for the default bundle resolver")
        self.bundle_resolver = bundle_resolver or self._load_bundle
        self.explorer = explorer

    def route(
        self,
        query: str,
        *,
        explorer_backend: Any,
        **overrides: Any,
    ) -> RouteResult:
        values = {
            "trace_id": overrides.pop("trace_id", None),
            "max_selected_skills": overrides.pop("max_selected_skills", None),
            "required_selected_skills": overrides.pop("required_selected_skills", None),
            "seed_limit": overrides.pop("seed_limit", None),
            "expanded_limit": overrides.pop("expanded_limit", None),
            "max_depth": overrides.pop("max_depth", None),
            "explorer_model": overrides.pop("explorer_model", None),
            "explorer_timeout_seconds": overrides.pop("explorer_timeout_seconds", None),
            "explorer_max_attempts": overrides.pop("explorer_max_attempts", None),
            "explorer_retry_delay_seconds": overrides.pop("explorer_retry_delay_seconds", None),
            "env_file": overrides.pop("env_file", self.env_file),
        }
        if overrides:
            raise TypeError(f"unsupported route option(s): {', '.join(sorted(overrides))}")
        task = self.tasks.get(query)
        if task is None:
            raise ValueError("route query is not in the prepared task roster")
        _validate_route_options(
            values,
            localization_budget=self.localization_budget,
            selection_budget=self.protocol.selection_budget,
            retrieval_anchor_limit=self.protocol.retrieval_anchor_limit,
            max_depth=self.protocol.max_depth,
        )
        trace_id = values["trace_id"]
        if not isinstance(trace_id, str):
            raise ValueError("analysis route requires a trace ID")

        artifact = self.store.resolve(task.task_id, self.localization_budget)
        if (
            artifact.condition != self.condition
            or not 0 < artifact.candidate_count <= self.localization_budget
            or (
                self.localization_budget == self.protocol.full_pool_size
                and artifact.candidate_count != self.protocol.full_pool_size
            )
            or (
                self.localization_budget != self.protocol.full_pool_size
                and artifact.task_id != task.task_id
            )
            or (
                self.localization_budget == self.protocol.full_pool_size
                and artifact.task_id is not None
            )
        ):
            raise ValueError("prepared Wiki reference does not match the requested condition")
        wiki_root = self.store.wiki_root(artifact)
        bundle = self.bundle_resolver(task, self.localization_budget)
        if len(bundle.selected_skills) != artifact.candidate_count:
            raise ValueError("prepared Wiki candidate count differs from its route bundle")
        if self.localization_budget != self.protocol.full_pool_size and bundle.query != query:
            raise ValueError("prepared route bundle query does not match the task")

        self.workspace.runs_dir.mkdir(parents=True, exist_ok=True)
        trace_dir = _create_trace_dir(self.workspace.runs_dir, trace_id)
        atomic_write_json(trace_dir / "query.json", {"query": query})
        ranking_ref = None
        if self.localization_budget != self.protocol.full_pool_size:
            ranking_ref = self.store.manifest.rankings[task.task_id]
        atomic_write_json(
            trace_dir / "localization_reference.json",
            {
                "protocol_id": self.store.manifest.protocol_id,
                "store_sha256": self.store.manifest.store_sha256,
                "graph_build_id": self.store.manifest.graph_build_id,
                "graph_fingerprint": self.store.manifest.graph_fingerprint,
                "task_id": task.task_id,
                "condition": self.condition,
                "ranking": ranking_ref,
                "wiki": artifact.to_dict(),
            },
        )
        atomic_write_json(
            trace_dir / "localization_manifest.json",
            self.store.manifest.to_dict(),
        )
        run = self.explorer(
            WikiExplorerConfig(
                env_file=values["env_file"],
                max_selected_skills=values["max_selected_skills"],
                model=values["explorer_model"],
                reasoning_effort=self.protocol.reasoning_effort,
                execution_timeout_seconds=values["explorer_timeout_seconds"],
                max_attempts=values["explorer_max_attempts"],
                retry_delay_seconds=values["explorer_retry_delay_seconds"],
            ),
            query=query,
            task_wiki_root=wiki_root,
            trace_dir=trace_dir,
            backend=explorer_backend,
        )
        if not run.validation.valid:
            raise ValueError("; ".join(run.validation.errors) or "invalid SkillPackage")
        selected_count = len(run.package.selected_skills)
        if selected_count != values["required_selected_skills"]:
            raise ValueError(
                f"selected skill count {selected_count} does not match "
                f"required_selected_skills={values['required_selected_skills']}"
            )
        result = route_from_skill_package(run.package, bundle)
        atomic_write_json(trace_dir / "route.json", result.to_dict())
        return result

    def _load_bundle(self, task: BenchmarkTask, localization_budget: int) -> RouterBundle:
        if not isinstance(self.source, WikiSource):
            raise ValueError("prepared Wiki route has no graph source")
        if localization_budget == self.protocol.full_pool_size:
            return full_pool_bundle(self.source, protocol=self.protocol)
        ref = self.store.manifest.rankings[task.task_id]
        ranking = load_task_ranking(
            self.store.root / ref["relative_path"],
            task=task,
            graph_build_id=self.store.manifest.graph_build_id,
            graph_fingerprint=self.store.manifest.graph_fingerprint,
            protocol=self.protocol,
        )
        if ranking.ranking_sha256 != ref["ranking_sha256"]:
            raise ValueError("localization ranking digest mismatch")
        return project_ranking_bundle(
            task,
            ranking,
            self.source,
            localization_budget,
            protocol=self.protocol,
        )


def _task_map(tasks: Sequence[BenchmarkTask]) -> dict[str, BenchmarkTask]:
    rows = tuple(tasks)
    if not rows or any(not isinstance(task, BenchmarkTask) for task in rows):
        raise ValueError("prepared task roster must contain BenchmarkTask records")
    result = {task.instruction_text: task for task in rows}
    if len(result) != len(rows):
        raise ValueError("prepared task queries must be unique")
    return result


def _validate_route_options(
    values: dict[str, Any],
    *,
    localization_budget: int,
    selection_budget: int,
    retrieval_anchor_limit: int,
    max_depth: int,
) -> None:
    expected = {
        "max_selected_skills": selection_budget,
        "required_selected_skills": selection_budget,
        "seed_limit": min(retrieval_anchor_limit, localization_budget),
        "expanded_limit": localization_budget,
        "max_depth": max_depth,
    }
    for name, required in expected.items():
        if values[name] != required:
            raise ValueError(f"analysis route {name} must be {required}")
    for name in (
        "explorer_timeout_seconds",
        "explorer_max_attempts",
        "explorer_retry_delay_seconds",
    ):
        value = values[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            raise ValueError(f"analysis route {name} is invalid")
    if not isinstance(values["explorer_model"], str) or not values["explorer_model"]:
        raise ValueError("analysis route explorer_model is invalid")


__all__ = ["PreparedWikiFabric"]

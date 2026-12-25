from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from skillfabric_experiments.core.settings import ConfigView
from skillfabric_experiments.core.values import require_integer, resolve_path


@dataclass(frozen=True, slots=True)
class ExecutorSettings:
    model: str
    reasoning_effort: str


@dataclass(frozen=True, slots=True)
class SkillsBenchSettings:
    condition_id: str
    selection_mode: str
    requires_corpus: bool
    requires_package_store: bool
    requires_graph: bool
    uses_planner: bool
    graph_workspace: Path | None
    dataset_id: str
    release_root: Path
    task_count: int
    env_file: Path
    runs_root: Path
    package_store: Path
    corpus_manifest: Path
    gold_layer: Path | None
    selection_path: Path | None
    model: str
    reasoning_effort: str
    trial_slots: tuple[int, ...]
    route_parallel: int
    execute_parallel: int
    server_rpm: int
    continue_on_error: bool
    max_selected_skills: int
    seed_limit: int
    expanded_limit: int
    max_depth: int
    explorer_max_attempts: int
    explorer_timeout_seconds: float
    explorer_retry_delay_seconds: float
    planner_timeout_seconds: float
    planner_max_attempts: int
    bootstrap_resamples: int
    bootstrap_seed: int
    confidence_level: float

    @classmethod
    def from_profile(
        cls,
        profile: Mapping[str, Any],
        *,
        experiment_root: str | Path,
        executor_index: int,
        graph_workspace: str | Path | None,
    ) -> SkillsBenchSettings:
        root = resolve_path(experiment_root, "experiment root")
        config = ConfigView(profile)
        experiment = config.section("experiment")
        dataset = config.section("dataset")
        condition = config.section("condition")
        paths = config.section("paths")
        run = config.section("run")
        routing = config.section("routing")
        planning = config.section("planning")
        aggregation = config.section("aggregation")

        executors = tuple(
            ExecutorSettings(
                model=item.text("model"),
                reasoning_effort=item.text("reasoning_effort"),
            )
            for item in run.sections("executors")
        )
        index = require_integer(executor_index, "executor index", minimum=0)
        if index >= len(executors):
            raise ValueError(f"executor index must be less than {len(executors)}")
        executor = executors[index]

        requires_graph = condition.boolean("requires_graph")
        if requires_graph and graph_workspace is None:
            raise ValueError("this condition requires a graph workspace")
        if not requires_graph and graph_workspace is not None:
            raise ValueError("this condition does not use a graph workspace")
        graph = (
            None
            if graph_workspace is None
            else resolve_path(
                graph_workspace,
                "graph workspace",
                base=root,
            )
        )

        return cls(
            condition_id=condition.text("id"),
            selection_mode=condition.text("selection_mode"),
            requires_corpus=condition.boolean("requires_corpus"),
            requires_package_store=condition.boolean("requires_package_store"),
            requires_graph=requires_graph,
            uses_planner=condition.boolean("uses_planner"),
            graph_workspace=graph,
            dataset_id=experiment.text("dataset_id"),
            release_root=dataset.path("release_root", base=root),
            task_count=dataset.integer("task_count", minimum=1),
            env_file=paths.path("env_file", base=root),
            runs_root=paths.path("runs_root", base=root),
            package_store=paths.path("package_store", base=root),
            corpus_manifest=paths.path("corpus_manifest", base=root),
            gold_layer=paths.optional_path("gold_layer", base=root),
            selection_path=paths.optional_path("selection", base=root),
            model=executor.model,
            reasoning_effort=executor.reasoning_effort,
            trial_slots=run.integer_list("trial_slots", minimum=1),
            route_parallel=run.integer("route_parallel", minimum=1),
            execute_parallel=run.integer("execute_parallel", minimum=1),
            server_rpm=run.integer("server_rpm", minimum=1),
            continue_on_error=run.boolean("continue_on_error"),
            max_selected_skills=routing.integer(
                "max_selected_skills",
                minimum=1,
            ),
            seed_limit=routing.integer("seed_limit", minimum=1),
            expanded_limit=routing.integer("expanded_limit", minimum=1),
            max_depth=routing.integer("max_depth", minimum=0),
            explorer_max_attempts=routing.integer(
                "explorer_max_attempts",
                minimum=1,
            ),
            explorer_timeout_seconds=routing.number(
                "explorer_timeout_seconds",
                minimum=0,
            ),
            explorer_retry_delay_seconds=routing.number(
                "explorer_retry_delay_seconds",
                minimum=0,
            ),
            planner_timeout_seconds=planning.number(
                "timeout_seconds",
                minimum=0,
            ),
            planner_max_attempts=planning.integer(
                "max_attempts",
                minimum=1,
            ),
            bootstrap_resamples=aggregation.integer(
                "bootstrap_resamples",
                minimum=1,
            ),
            bootstrap_seed=aggregation.integer("bootstrap_seed"),
            confidence_level=aggregation.number(
                "confidence_level",
                minimum=0,
                maximum=1,
            ),
        )

    def __post_init__(self) -> None:
        if self.selection_mode not in {"deterministic", "routed"}:
            raise ValueError("condition.selection_mode must be deterministic or routed")
        if self.requires_graph and not self.requires_corpus:
            raise ValueError("graph conditions must use the candidate corpus")
        if (self.condition_id == "golden_skills") is (self.gold_layer is None):
            raise ValueError("only golden_skills must configure paths.gold_layer")
        selection_condition = self.condition_id in {"skillrouter", "skillsvote"}
        if selection_condition is (self.selection_path is None):
            raise ValueError("skillrouter and skillsvote must configure paths.selection")
        if self.expanded_limit < self.seed_limit:
            raise ValueError("routing.expanded_limit must be at least routing.seed_limit")
        if not 0 < self.confidence_level < 1:
            raise ValueError("aggregation.confidence_level must be between 0 and 1")

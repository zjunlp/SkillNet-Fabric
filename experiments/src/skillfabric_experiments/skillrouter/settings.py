from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from skillfabric_experiments.core.settings import ConfigView
from skillfabric_experiments.core.values import (
    require_integer,
    require_safe_component,
    resolve_path,
)
from skillfabric_experiments.skillrouter.config import DEFAULT_CODEX_BIN


@dataclass(frozen=True, slots=True)
class SkillRouterRunSettings:
    budget: int
    repetition: int
    method: str
    graph_workspace: Path | None
    env_file: Path
    data_root: Path
    identity_root: Path
    scored_tasks: Path
    metadata_task_count: int
    scored_task_count: int
    runs_root: Path
    codex_bin: Path
    skillsvote_workspace: Path | None
    skillsvote_manifest: Path | None
    model: str
    reasoning_effort: str
    parallel: int
    timeout_seconds: float
    max_attempts: int
    retry_delay_seconds: float
    continue_on_error: bool
    seed_limit: int
    expanded_limit: int
    max_depth: int
    run_id: str

    @classmethod
    def from_profile(
        cls,
        profile: Mapping[str, Any],
        *,
        experiment_root: str | Path,
        graph_workspace: str | Path | None,
        budget: int,
        repetition: int,
        run_id: str | None = None,
    ) -> SkillRouterRunSettings:
        root = resolve_path(experiment_root, "experiment root")
        config = ConfigView(profile)
        experiment = config.section("experiment")
        dataset = config.section("dataset")
        paths = config.section("paths")
        model = config.section("model")
        run = config.section("run")
        routing = config.section("routing")
        method = require_safe_component(
            experiment.text("method"),
            "experiment.method",
        )
        if method == "skillfabric":
            if graph_workspace is None:
                raise ValueError("skillfabric requires a graph workspace")
            graph = resolve_path(
                graph_workspace,
                "graph workspace",
                base=root,
            )
        elif method == "skillsvote":
            graph = None
        else:
            raise ValueError(f"unsupported SkillRouter method: {method}")

        return cls(
            budget=require_integer(budget, "budget", minimum=1),
            repetition=require_integer(repetition, "repetition", minimum=1),
            method=method,
            graph_workspace=graph,
            env_file=paths.path("env_file", base=root),
            data_root=dataset.path("root", base=root),
            identity_root=dataset.path("identity_root", base=root),
            scored_tasks=dataset.path("scored_tasks", base=root),
            metadata_task_count=dataset.integer(
                "metadata_task_count",
                minimum=1,
            ),
            scored_task_count=dataset.integer(
                "scored_task_count",
                minimum=1,
            ),
            runs_root=paths.path("runs_root", base=root),
            codex_bin=DEFAULT_CODEX_BIN,
            skillsvote_workspace=(
                paths.path("workspace", base=root) if method == "skillsvote" else None
            ),
            skillsvote_manifest=(
                paths.path("manifest", base=root) if method == "skillsvote" else None
            ),
            model=require_safe_component(model.text("id"), "model.id"),
            reasoning_effort=model.text("reasoning_effort"),
            parallel=run.integer("parallel", minimum=1),
            timeout_seconds=run.number("timeout_seconds", minimum=0),
            max_attempts=run.integer("max_attempts", minimum=1),
            retry_delay_seconds=run.number(
                "retry_delay_seconds",
                minimum=0,
            ),
            continue_on_error=run.boolean("continue_on_error", default=True),
            seed_limit=routing.integer("seed_limit", minimum=1),
            expanded_limit=routing.integer("expanded_limit", minimum=1),
            max_depth=routing.integer("max_depth", minimum=0),
            run_id=(
                f"run-{repetition:02d}"
                if run_id is None
                else require_safe_component(run_id, "run_id")
            ),
        )

    def __post_init__(self) -> None:
        if self.expanded_limit < self.seed_limit:
            raise ValueError("routing.expanded_limit must be at least routing.seed_limit")

    @property
    def run_root(self) -> Path:
        return self.runs_root / self.model / self.method / f"B{self.budget}" / self.run_id

    def to_run_config(self):
        from skillfabric_experiments.skillrouter.config import (
            DEFAULT_SKILLSVOTE_MANIFEST,
            DEFAULT_SKILLSVOTE_WORKSPACE,
            RunConfig,
        )

        return RunConfig(
            budget=self.budget,
            repetition=self.repetition,
            graph_workspace=self.graph_workspace,
            env_file=self.env_file,
            method=self.method,
            runs_root=self.runs_root,
            model=self.model,
            reasoning_effort=self.reasoning_effort,
            parallel=self.parallel,
            timeout_seconds=self.timeout_seconds,
            max_attempts=self.max_attempts,
            retry_delay_seconds=self.retry_delay_seconds,
            continue_on_error=self.continue_on_error,
            seed_limit=self.seed_limit,
            expanded_limit=self.expanded_limit,
            max_depth=self.max_depth,
            codex_bin=self.codex_bin,
            data_root=self.data_root,
            identity_root=self.identity_root,
            scored_tasks=self.scored_tasks,
            expected_metadata_tasks=self.metadata_task_count,
            expected_scored_tasks=self.scored_task_count,
            skillsvote_workspace=(self.skillsvote_workspace or DEFAULT_SKILLSVOTE_WORKSPACE),
            skillsvote_manifest=self.skillsvote_manifest or DEFAULT_SKILLSVOTE_MANIFEST,
            run_id=self.run_id,
        )

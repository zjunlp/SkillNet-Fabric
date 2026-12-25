from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from skillfabric_experiments.core.settings import ConfigView
from skillfabric_experiments.core.values import (
    require_integer,
    require_safe_component,
    resolve_path,
)

if TYPE_CHECKING:
    from skillfabric_experiments.agentskillos.config import RunConfig


@dataclass(frozen=True, slots=True)
class AblationJudgeSettings:
    model: str
    reasoning_effort: str
    concurrency: int
    alpha: float

    @classmethod
    def from_profile(cls, profile: Mapping[str, Any]) -> AblationJudgeSettings:
        judge = ConfigView(profile).section("judge")
        return cls(
            model=judge.text("model"),
            reasoning_effort=judge.text("reasoning_effort"),
            concurrency=judge.integer("concurrency", minimum=1),
            alpha=judge.number("alpha", minimum=0),
        )


@dataclass(frozen=True, slots=True)
class AgentSkillOSSettings:
    tier: str
    skill_root: Path
    tasks_dir: Path
    task_count: int
    graph_workspace: Path
    env_file: Path
    runs_root: Path
    run_id: str
    model: str
    reasoning_effort: str
    parallel: int
    timeout_seconds: float
    continue_on_error: bool
    max_selected_skills: int
    seed_limit: int
    expanded_limit: int
    max_depth: int
    explorer_max_turns: int
    explorer_load_timeout_ms: int
    explorer_timeout_seconds: float
    explorer_max_attempts: int
    explorer_retry_delay_seconds: float
    planner_context_max_tokens: int
    planner_timeout_seconds: float
    planner_max_attempts: int
    planner_retry_delay_seconds: float
    executor_max_attempts: int
    executor_retry_delay_seconds: float

    @classmethod
    def from_profile(
        cls,
        profile: Mapping[str, Any],
        *,
        experiment_root: str | Path,
        graph_workspace: str | Path,
        executor_index: int,
        run_id: str,
    ) -> AgentSkillOSSettings:
        root = resolve_path(experiment_root, "experiment root")
        config = ConfigView(profile)
        dataset = config.section("dataset")
        tier = config.section("tier")
        paths = config.section("paths")
        run = config.section("run")
        routing = config.section("routing")
        planning = config.section("planning")
        execution = config.section("execution")

        executors = run.sections("executors")
        index = require_integer(executor_index, "executor index", minimum=0)
        if index >= len(executors):
            raise ValueError(f"executor index must be less than {len(executors)}")
        executor = executors[index]
        resolved_run_id = require_safe_component(run_id, "run_id")

        return cls(
            tier=require_safe_component(tier.text("id"), "tier"),
            skill_root=tier.path("skill_root", base=root),
            tasks_dir=dataset.path("tasks", base=root),
            task_count=dataset.integer("task_count", minimum=1),
            graph_workspace=resolve_path(
                graph_workspace,
                "graph workspace",
                base=root,
            ),
            env_file=paths.path("env_file", base=root),
            runs_root=paths.path("runs_root", base=root),
            run_id=resolved_run_id,
            model=require_safe_component(executor.text("model"), "model"),
            reasoning_effort=executor.text("reasoning_effort"),
            parallel=run.integer("parallel", minimum=1),
            timeout_seconds=run.number("timeout_seconds", minimum=0),
            continue_on_error=run.boolean("continue_on_error"),
            max_selected_skills=routing.integer(
                "max_selected_skills",
                minimum=1,
            ),
            seed_limit=routing.integer("seed_limit", minimum=1),
            expanded_limit=routing.integer("expanded_limit", minimum=1),
            max_depth=routing.integer("max_depth", minimum=0),
            explorer_max_turns=routing.integer(
                "explorer_max_turns",
                minimum=1,
            ),
            explorer_load_timeout_ms=routing.integer(
                "explorer_load_timeout_ms",
                minimum=1,
            ),
            explorer_timeout_seconds=routing.number(
                "explorer_timeout_seconds",
                minimum=0,
            ),
            explorer_max_attempts=routing.integer(
                "explorer_max_attempts",
                minimum=1,
            ),
            explorer_retry_delay_seconds=routing.number(
                "explorer_retry_delay_seconds",
                minimum=0,
            ),
            planner_context_max_tokens=planning.integer(
                "context_max_tokens",
                minimum=1,
            ),
            planner_timeout_seconds=planning.number(
                "timeout_seconds",
                minimum=0,
            ),
            planner_max_attempts=planning.integer(
                "max_attempts",
                minimum=1,
            ),
            planner_retry_delay_seconds=planning.number(
                "retry_delay_seconds",
                minimum=0,
            ),
            executor_max_attempts=execution.integer(
                "max_attempts",
                minimum=1,
            ),
            executor_retry_delay_seconds=execution.number(
                "retry_delay_seconds",
                minimum=0,
            ),
        )

    def __post_init__(self) -> None:
        if self.expanded_limit < self.seed_limit:
            raise ValueError("routing.expanded_limit must be at least routing.seed_limit")

    @property
    def run_root(self) -> Path:
        return self.runs_root / self.model / self.tier / self.run_id

    @property
    def planner_model(self) -> str:
        return f"openai/responses/{self.model}"

    def to_run_config(self, *, runtime_env: str | Path | None = None) -> RunConfig:
        """Convert the resolved profile into the benchmark execution adapter."""

        from skillfabric_experiments.agentskillos.config import RunConfig

        return RunConfig(
            tier=self.tier,
            graph_workspace=self.graph_workspace,
            env_file=self.env_file,
            model=self.model,
            run_id=self.run_id,
            runs_root=self.runs_root / self.model,
            runtime_env=None if runtime_env is None else Path(runtime_env),
            reasoning_effort=self.reasoning_effort,
            parallel=self.parallel,
            timeout_seconds=self.timeout_seconds,
            continue_on_error=self.continue_on_error,
            max_selected_skills=self.max_selected_skills,
            seed_limit=self.seed_limit,
            expanded_limit=self.expanded_limit,
            max_depth=self.max_depth,
            explorer_max_turns=self.explorer_max_turns,
            explorer_load_timeout_ms=self.explorer_load_timeout_ms,
            explorer_timeout_seconds=self.explorer_timeout_seconds,
            explorer_max_attempts=self.explorer_max_attempts,
            explorer_retry_delay_seconds=self.explorer_retry_delay_seconds,
            planner_context_max_tokens=self.planner_context_max_tokens,
            planner_timeout_seconds=self.planner_timeout_seconds,
            planner_max_attempts=self.planner_max_attempts,
            planner_retry_delay_seconds=self.planner_retry_delay_seconds,
            executor_retries=self.executor_max_attempts - 1,
            executor_retry_delay_seconds=self.executor_retry_delay_seconds,
            skill_root_path=self.skill_root,
            tasks_dir_path=self.tasks_dir,
        )

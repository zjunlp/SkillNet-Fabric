from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from skillfabric_experiments.core.settings import ConfigView
from skillfabric_experiments.core.values import resolve_path
from skillfabric_experiments.skillrouter.config import DEFAULT_CODEX_BIN, RunConfig
from skillfabric_experiments.skillrouter.localization_analysis.protocol import (
    LocalizationAnalysisProtocol,
    analysis_run_config,
)


@dataclass(frozen=True, slots=True)
class LocalizationAnalysisSettings:
    graph_workspace: Path
    store_root: Path
    runs_root: Path
    env_file: Path
    data_root: Path
    identity_root: Path
    scored_tasks: Path
    codex_bin: Path
    protocol: LocalizationAnalysisProtocol
    parallel: int
    timeout_seconds: float
    max_attempts: int
    retry_delay_seconds: float

    @classmethod
    def from_profile(
        cls,
        profile: Mapping[str, Any],
        *,
        experiment_root: str | Path,
        graph_workspace: str | Path,
    ) -> LocalizationAnalysisSettings:
        root = resolve_path(experiment_root, "experiment root")
        config = ConfigView(profile)
        experiment = config.section("experiment")
        dataset = config.section("dataset")
        graph = config.section("graph")
        model = config.section("model")
        run = config.section("run")
        routing = config.section("routing")
        execution = config.section("execution")
        paths = config.section("paths")
        budgets = run.integer_list("localization_budgets", minimum=1)
        protocol = LocalizationAnalysisProtocol(
            protocol_id=experiment.text("protocol_id"),
            selection_budget=run.integer("selection_budget", minimum=1),
            retrieval_anchor_limit=routing.integer("seed_limit", minimum=1),
            max_depth=routing.integer("max_depth", minimum=0),
            reasoning_effort=model.text("reasoning_effort"),
            localization_budgets=budgets,
            full_pool_size=graph.integer("full_pool_size", minimum=1),
            routing_models=run.text_list("models"),
            repetitions=run.integer_list("repetitions", minimum=1),
            scored_task_count=dataset.integer("scored_task_count", minimum=1),
        )
        return cls(
            graph_workspace=resolve_path(
                graph_workspace,
                "graph workspace",
                base=root,
            ),
            store_root=paths.path("store_root", base=root),
            runs_root=paths.path("runs_root", base=root),
            env_file=paths.path("env_file", base=root),
            data_root=dataset.path("root", base=root),
            identity_root=dataset.path("identity_root", base=root),
            scored_tasks=dataset.path("scored_tasks", base=root),
            codex_bin=DEFAULT_CODEX_BIN,
            protocol=protocol,
            parallel=execution.integer("parallel", minimum=1),
            timeout_seconds=execution.number("timeout_seconds", minimum=0),
            max_attempts=execution.integer("max_attempts", minimum=1),
            retry_delay_seconds=execution.number(
                "retry_delay_seconds",
                minimum=0,
            ),
        )

    @property
    def models(self) -> tuple[str, ...]:
        return self.protocol.routing_models

    @property
    def localization_budgets(self) -> tuple[int, ...]:
        return self.protocol.localization_budgets

    @property
    def repetitions(self) -> tuple[int, ...]:
        return self.protocol.repetitions

    def run_config(
        self,
        *,
        model: str,
        localization_budget: int,
        repetition: int,
    ) -> RunConfig:
        return analysis_run_config(
            model=model,
            localization_budget=localization_budget,
            repetition=repetition,
            graph_workspace=self.graph_workspace,
            env_file=self.env_file,
            runs_root=self.runs_root,
            codex_bin=self.codex_bin,
            parallel=self.parallel,
            timeout_seconds=self.timeout_seconds,
            max_attempts=self.max_attempts,
            retry_delay_seconds=self.retry_delay_seconds,
            protocol=self.protocol,
            data_root=self.data_root,
            identity_root=self.identity_root,
            scored_tasks=self.scored_tasks,
        )


__all__ = ["LocalizationAnalysisSettings"]

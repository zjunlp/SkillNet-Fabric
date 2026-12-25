"""SkillRouter method adapter for prepared localization-analysis Wikis."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from skillfabric.wiki.loader import WikiSource

from skillfabric_experiments.skillrouter.config import RunConfig
from skillfabric_experiments.skillrouter.localization_analysis.fabric import PreparedWikiFabric
from skillfabric_experiments.skillrouter.localization_analysis.protocol import (
    PAPER_ANALYSIS_PROTOCOL,
    LocalizationAnalysisProtocol,
)
from skillfabric_experiments.skillrouter.localization_analysis.store import LocalizationStore
from skillfabric_experiments.skillrouter.methods.skillfabric import SkillFabricMethod
from skillfabric_experiments.skillrouter.models import BenchmarkTask, MethodMetadata


class LocalizationAnalysisMethod(SkillFabricMethod):
    """Route each task using the Wiki prepared for its localization budget."""

    def __init__(
        self,
        config: RunConfig,
        *,
        store: LocalizationStore | Any,
        tasks: Sequence[BenchmarkTask],
        source: WikiSource | Any,
        protocol: LocalizationAnalysisProtocol = PAPER_ANALYSIS_PROTOCOL,
        fabric_factory: Callable[..., Any] | None = None,
        backend_factory: Callable[..., Any] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        _validate_analysis_config(config, protocol)
        self.protocol = protocol
        self.store = store
        self.tasks = tuple(tasks)
        self.source = source
        self.localization_budget = int(config.expanded_limit)
        self.localization_condition = protocol.condition_label(self.localization_budget)
        manifest = store.manifest
        if manifest.protocol_id != protocol.protocol_id:
            raise ValueError("localization store protocol does not match analysis protocol")
        if getattr(source, "build_id", None) != manifest.graph_build_id:
            raise ValueError("localization store graph build does not match the graph source")
        if not self.tasks:
            raise ValueError("analysis method requires a task roster")
        sample = store.resolve(self.tasks[0].task_id, self.localization_budget)
        expected_task_id = (
            None if self.localization_budget == protocol.full_pool_size else self.tasks[0].task_id
        )
        if (
            sample.condition != self.localization_condition
            or not 0 < sample.candidate_count <= self.localization_budget
            or (
                self.localization_budget == protocol.full_pool_size
                and sample.candidate_count != protocol.full_pool_size
            )
            or sample.task_id != expected_task_id
        ):
            raise ValueError("localization store condition does not match the run configuration")

        if fabric_factory is None:

            def prepared_factory(**kwargs: Any) -> PreparedWikiFabric:
                return PreparedWikiFabric(
                    **kwargs,
                    store=self.store,
                    tasks=self.tasks,
                    localization_budget=self.localization_budget,
                    source=self.source,
                    protocol=self.protocol,
                )

            fabric_factory = prepared_factory
        arguments: dict[str, Any] = {
            "fabric_factory": fabric_factory,
            "backend_factory": backend_factory,
        }
        if clock is not None:
            arguments["clock"] = clock
        super().__init__(config, **arguments)

    def metadata(self) -> MethodMetadata:
        base = super().metadata()
        details = dict(base.details)
        details.update(
            {
                "adapter": "LocalizationAnalysisMethod",
                "analysis_protocol_id": self.protocol.protocol_id,
                "localization_condition": self.localization_condition,
                "localization_budget": self.localization_budget,
                "localization_store_sha256": self.store.manifest.store_sha256,
                "selection_budget": self.config.budget,
                "prepared_wiki": True,
            }
        )
        return MethodMetadata(
            method=base.method,
            model=base.model,
            reasoning_effort=base.reasoning_effort,
            details=details,
        )


def _validate_analysis_config(
    config: RunConfig,
    protocol: LocalizationAnalysisProtocol,
) -> None:
    if not isinstance(config, RunConfig):
        raise ValueError("config must be a RunConfig")
    if config.condition == "main":
        raise ValueError("localization analysis method requires an analysis condition")
    if config.method != "skillfabric":
        raise ValueError("localization analysis requires skillfabric")
    localization_budget = config.expanded_limit
    condition = protocol.condition_label(localization_budget)
    expected = {
        "budget": protocol.selection_budget,
        "condition": condition,
        "seed_limit": min(protocol.retrieval_anchor_limit, localization_budget),
        "max_depth": protocol.max_depth,
        "reasoning_effort": protocol.reasoning_effort,
    }
    for field_name, value in expected.items():
        if getattr(config, field_name) != value:
            raise ValueError(
                f"localization analysis {field_name} must match the configured protocol"
            )


__all__ = ["LocalizationAnalysisMethod"]

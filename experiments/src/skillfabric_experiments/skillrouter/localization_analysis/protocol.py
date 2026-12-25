"""Configuration model for localization-exploration analysis."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from skillfabric_experiments.skillrouter.config import (
    DATA_ROOT,
    DEFAULT_CODEX_BIN,
    DEFAULT_RUNS_ROOT,
    DEFAULT_SCORED_TASKS,
    IDENTITY_ROOT,
    RunConfig,
)
from skillfabric_experiments.skillrouter.data import canonical_json_sha256

PAPER_PROTOCOL_ID = "localization-exploration-v3"
PAPER_LOCALIZATION_BUDGETS = (10, 100, 1000, 5000, 10000, 79141)
PAPER_ROUTING_MODELS = ("gpt-5.6-luna", "gpt-5.6-terra", "gpt-5.6-sol")


@dataclass(frozen=True, slots=True)
class LocalizationAnalysisProtocol:
    """Scientific parameters shared by preparation, execution, and aggregation."""

    protocol_id: str
    selection_budget: int
    retrieval_anchor_limit: int
    max_depth: int
    reasoning_effort: str
    localization_budgets: tuple[int, ...]
    full_pool_size: int
    routing_models: tuple[str, ...]
    repetitions: tuple[int, ...]
    scored_task_count: int

    def __post_init__(self) -> None:
        for name in ("protocol_id", "reasoning_effort"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip() or value != value.strip():
                raise ValueError(f"{name} must be non-empty trimmed text")
        for name in (
            "selection_budget",
            "retrieval_anchor_limit",
            "full_pool_size",
            "scored_task_count",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.max_depth) is not int or self.max_depth < 0:
            raise ValueError("max_depth must be a non-negative integer")
        _positive_unique_integers(self.localization_budgets, "localization_budgets")
        _positive_unique_integers(self.repetitions, "repetitions")
        if tuple(sorted(self.localization_budgets)) != self.localization_budgets:
            raise ValueError("localization_budgets must be strictly increasing")
        if self.localization_budgets[-1] != self.full_pool_size:
            raise ValueError("localization_budgets must end with full_pool_size")
        if self.selection_budget > self.full_pool_size:
            raise ValueError("selection_budget may not exceed full_pool_size")
        if self.retrieval_anchor_limit > self.max_finite_budget:
            raise ValueError("retrieval_anchor_limit may not exceed the largest finite budget")
        if not self.routing_models or len(self.routing_models) != len(set(self.routing_models)):
            raise ValueError("routing_models must be non-empty and unique")
        if any(
            not isinstance(model, str) or not model.strip() or model != model.strip()
            for model in self.routing_models
        ):
            raise ValueError("routing_models must contain non-empty trimmed text")

    @property
    def finite_budgets(self) -> tuple[int, ...]:
        return self.localization_budgets[:-1]

    @property
    def max_finite_budget(self) -> int:
        if len(self.localization_budgets) < 2:
            raise ValueError("localization analysis requires a finite budget and Full Pool")
        return self.localization_budgets[-2]

    def condition_label(self, localization_budget: int) -> str:
        if localization_budget not in self.localization_budgets:
            allowed = ", ".join(str(value) for value in self.localization_budgets)
            raise ValueError(f"localization budget must be one of: {allowed}")
        return (
            "FULL" if localization_budget == self.full_pool_size else f"K{localization_budget:05d}"
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "protocol_id": self.protocol_id,
            "selection_budget": self.selection_budget,
            "retrieval_anchor_limit": self.retrieval_anchor_limit,
            "max_depth": self.max_depth,
            "reasoning_effort": self.reasoning_effort,
            "localization_budgets": list(self.localization_budgets),
            "full_pool_size": self.full_pool_size,
            "routing_models": list(self.routing_models),
            "repetitions": list(self.repetitions),
            "scored_task_count": self.scored_task_count,
        }

    def artifact_dict(self) -> dict[str, object]:
        """Return the stable protocol payload stored with prepared Wikis."""

        return {
            "protocol_id": self.protocol_id,
            "selection_budget": self.selection_budget,
            "retrieval_anchor_limit": self.retrieval_anchor_limit,
            "max_depth": self.max_depth,
            "reasoning_effort": self.reasoning_effort,
            "localization_budgets": list(self.finite_budgets),
            "full_pool_size": self.full_pool_size,
            "routing_models": list(self.routing_models),
            "repetitions": list(self.repetitions),
        }


def _positive_unique_integers(values: tuple[int, ...], label: str) -> None:
    if (
        not values
        or any(type(value) is not int or value < 1 for value in values)
        or len(values) != len(set(values))
    ):
        raise ValueError(f"{label} must contain unique positive integers")


PAPER_ANALYSIS_PROTOCOL = LocalizationAnalysisProtocol(
    protocol_id=PAPER_PROTOCOL_ID,
    selection_budget=10,
    retrieval_anchor_limit=100,
    max_depth=2,
    reasoning_effort="medium",
    localization_budgets=PAPER_LOCALIZATION_BUDGETS,
    full_pool_size=79_141,
    routing_models=PAPER_ROUTING_MODELS,
    repetitions=(1,),
    scored_task_count=75,
)
ANALYSIS_PROTOCOL = PAPER_ANALYSIS_PROTOCOL
ANALYSIS_RUNS_ROOT = DEFAULT_RUNS_ROOT / "analysis" / PAPER_PROTOCOL_ID
PROTOCOL_ID = PAPER_PROTOCOL_ID
LOCALIZATION_BUDGETS = PAPER_ANALYSIS_PROTOCOL.finite_budgets
FULL_POOL_SIZE = PAPER_ANALYSIS_PROTOCOL.full_pool_size
ROUTING_MODELS = PAPER_ANALYSIS_PROTOCOL.routing_models


def graph_snapshot_sha256(report: object) -> str:
    """Bind prepared analysis artifacts to one validated graph report."""

    to_dict = getattr(report, "to_dict", None)
    if not callable(to_dict):
        raise ValueError("graph report must expose to_dict()")
    payload = to_dict()
    if not isinstance(payload, dict):
        raise ValueError("graph report must serialize to an object")
    return canonical_json_sha256(payload)


def condition_label(
    localization_budget: int,
    *,
    protocol: LocalizationAnalysisProtocol = PAPER_ANALYSIS_PROTOCOL,
) -> str:
    """Return the path label for a configured localization budget."""

    return protocol.condition_label(localization_budget)


def analysis_run_config(
    *,
    model: str,
    localization_budget: int,
    repetition: int,
    graph_workspace: str | Path,
    env_file: str | Path,
    runs_root: str | Path = ANALYSIS_RUNS_ROOT,
    codex_bin: str | Path = DEFAULT_CODEX_BIN,
    parallel: int = 32,
    timeout_seconds: float = 7200.0,
    max_attempts: int = 2,
    retry_delay_seconds: float = 5.0,
    protocol: LocalizationAnalysisProtocol = PAPER_ANALYSIS_PROTOCOL,
    data_root: str | Path = DATA_ROOT,
    identity_root: str | Path = IDENTITY_ROOT,
    scored_tasks: str | Path = DEFAULT_SCORED_TASKS,
) -> RunConfig:
    """Construct one analysis-only SkillRouter run configuration."""

    if model not in protocol.routing_models:
        raise ValueError(f"model must be one of: {', '.join(protocol.routing_models)}")
    if repetition not in protocol.repetitions:
        allowed = ", ".join(str(value) for value in protocol.repetitions)
        raise ValueError(f"repetition must be one of: {allowed}")
    label = protocol.condition_label(localization_budget)
    return RunConfig(
        budget=protocol.selection_budget,
        repetition=repetition,
        graph_workspace=Path(graph_workspace),
        env_file=Path(env_file),
        runs_root=Path(runs_root),
        model=model,
        reasoning_effort=protocol.reasoning_effort,
        parallel=parallel,
        timeout_seconds=timeout_seconds,
        max_attempts=max_attempts,
        retry_delay_seconds=retry_delay_seconds,
        seed_limit=min(protocol.retrieval_anchor_limit, localization_budget),
        expanded_limit=localization_budget,
        max_depth=protocol.max_depth,
        codex_bin=Path(codex_bin),
        data_root=Path(data_root),
        identity_root=Path(identity_root),
        scored_tasks=Path(scored_tasks),
        expected_scored_tasks=protocol.scored_task_count,
        condition=label,
    )


__all__ = [
    "ANALYSIS_PROTOCOL",
    "ANALYSIS_RUNS_ROOT",
    "FULL_POOL_SIZE",
    "LOCALIZATION_BUDGETS",
    "PAPER_ANALYSIS_PROTOCOL",
    "PROTOCOL_ID",
    "ROUTING_MODELS",
    "LocalizationAnalysisProtocol",
    "analysis_run_config",
    "condition_label",
    "graph_snapshot_sha256",
]

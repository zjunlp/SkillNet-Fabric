from __future__ import annotations

from pathlib import Path

import pytest

from skillfabric_experiments.skillrouter.localization_analysis.protocol import (
    ANALYSIS_PROTOCOL,
    FULL_POOL_SIZE,
    LocalizationAnalysisProtocol,
    analysis_run_config,
    condition_label,
)


@pytest.mark.parametrize(
    ("budget", "label"),
    [(10, "K00010"), (10_000, "K10000"), (FULL_POOL_SIZE, "FULL")],
)
def test_condition_label_supports_configurable_positive_budgets(
    budget: int,
    label: str,
) -> None:
    assert condition_label(budget) == label


@pytest.mark.parametrize("budget", [0, FULL_POOL_SIZE + 1, True])
def test_condition_label_keeps_valid_pool_bounds(budget: object) -> None:
    with pytest.raises(ValueError, match="localization budget"):
        condition_label(budget)  # type: ignore[arg-type]


def test_analysis_run_config_uses_paper_settings_as_defaults(tmp_path: Path) -> None:
    config = analysis_run_config(
        model=ANALYSIS_PROTOCOL.routing_models[0],
        localization_budget=100,
        repetition=1,
        graph_workspace=tmp_path / "graph",
        env_file=tmp_path / ".env",
        runs_root=tmp_path / "runs",
        parallel=3,
        timeout_seconds=900,
        max_attempts=4,
        retry_delay_seconds=0,
    )

    assert config.condition == "K00100"
    assert config.budget == ANALYSIS_PROTOCOL.selection_budget
    assert config.run_id == "run-01"
    assert config.model == ANALYSIS_PROTOCOL.routing_models[0]
    assert config.parallel == 3
    assert config.timeout_seconds == 900
    assert config.max_attempts == 4
    assert config.retry_delay_seconds == 0
    assert config.seed_limit == 100
    assert config.expanded_limit == 100
    assert config.max_depth == 2


def test_analysis_run_config_accepts_explicit_routing_configuration(
    tmp_path: Path,
) -> None:
    protocol = LocalizationAnalysisProtocol(
        protocol_id="custom-analysis",
        selection_budget=7,
        retrieval_anchor_limit=3,
        max_depth=1,
        reasoning_effort="low",
        localization_budgets=(10, 100, 500),
        full_pool_size=500,
        routing_models=("current-model",),
        repetitions=(1,),
        scored_task_count=2,
    )
    config = analysis_run_config(
        model="current-model",
        localization_budget=100,
        repetition=1,
        graph_workspace=tmp_path / "graph",
        env_file=tmp_path / ".env",
        protocol=protocol,
    )

    assert config.budget == 7
    assert config.seed_limit == 3
    assert config.expanded_limit == 100
    assert config.max_depth == 1
    assert config.reasoning_effort == "low"

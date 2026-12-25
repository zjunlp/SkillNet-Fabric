from __future__ import annotations

import os
from pathlib import Path

import pytest

from skillfabric_experiments.core.profiles import ProfileLoader
from skillfabric_experiments.paths import DATA_ROOT
from skillfabric_experiments.skillsbench.settings import SkillsBenchSettings

EXPERIMENT_ROOT = (
    Path(os.environ["EXPERIMENT_ROOT"])
    if "EXPERIMENT_ROOT" in os.environ
    else Path(__file__).resolve().parents[2]
)
PROFILE_ROOT = Path(
    os.environ.get(
        "EXPERIMENT_PROFILE_ROOT",
        EXPERIMENT_ROOT / "configs",
    )
)


def _settings(
    condition: str,
    *,
    executor_index: int = 0,
    overrides: tuple[str, ...] = (),
    graph_workspace: Path | None = None,
) -> SkillsBenchSettings:
    profile = ProfileLoader(PROFILE_ROOT).load(
        "skillsbench/base",
        f"skillsbench/{condition}",
        overrides=overrides,
    )
    return SkillsBenchSettings.from_profile(
        profile,
        experiment_root=EXPERIMENT_ROOT,
        executor_index=executor_index,
        graph_workspace=graph_workspace,
    )


def test_skillfabric_settings_preserve_current_paper_configuration() -> None:
    settings = _settings(
        "skillfabric",
        executor_index=1,
        graph_workspace=EXPERIMENT_ROOT / "hf-skillnet-fabric/graphs/skillsbench",
    )

    assert settings.condition_id == "skillfabric"
    assert settings.release_root == DATA_ROOT / "skillsbench/bench"
    assert settings.model == "gpt-5.6-terra"
    assert settings.reasoning_effort == "xhigh"
    assert settings.task_count == 87
    assert settings.trial_slots == (1, 2, 3)
    assert settings.route_parallel == 32
    assert settings.execute_parallel == 28
    assert settings.server_rpm == 200
    assert settings.max_selected_skills == 10
    assert settings.seed_limit == 100
    assert settings.expanded_limit == 1000
    assert settings.max_depth == 2
    assert settings.explorer_max_attempts == 2
    assert settings.explorer_timeout_seconds == 0
    assert settings.explorer_retry_delay_seconds == 5
    assert settings.planner_timeout_seconds == 0
    assert settings.planner_max_attempts == 2
    assert settings.bootstrap_resamples == 10_000
    assert settings.bootstrap_seed == 2027
    assert settings.confidence_level == 0.95
    assert settings.uses_planner is True


@pytest.mark.parametrize(
    ("condition", "requires_graph", "requires_packages"),
    (
        ("without_skills", False, False),
        ("golden_skills", False, True),
        ("skillrouter", False, True),
        ("skillsvote", False, True),
        ("skillfabric", True, True),
    ),
)
def test_condition_capabilities_come_from_profiles(
    condition: str,
    requires_graph: bool,
    requires_packages: bool,
) -> None:
    workspace = EXPERIMENT_ROOT / "graph" if requires_graph else None
    settings = _settings(condition, graph_workspace=workspace)

    assert settings.requires_graph is requires_graph
    assert settings.requires_package_store is requires_packages


def test_non_graph_condition_rejects_accidental_graph_binding() -> None:
    with pytest.raises(ValueError, match="does not use a graph"):
        _settings(
            "without_skills",
            graph_workspace=EXPERIMENT_ROOT / "graph",
        )


def test_skillsbench_parameters_are_configurable() -> None:
    settings = _settings(
        "without_skills",
        overrides=(
            "run.trial_slots=[2,4]",
            "run.route_parallel=5",
            "aggregation.bootstrap_resamples=200",
        ),
    )

    assert settings.trial_slots == (2, 4)
    assert settings.route_parallel == 5
    assert settings.bootstrap_resamples == 200


def test_condition_specific_assets_are_explicit() -> None:
    gold = _settings("golden_skills")
    routed = _settings("skillrouter")
    baseline = _settings("without_skills")

    assert gold.gold_layer == (DATA_ROOT / "skillsbench/gold")
    assert gold.selection_path is None
    assert routed.selection_path == (
        EXPERIMENT_ROOT / "configs/skillsbench/selections/skillrouter/selection.json"
    )
    assert routed.gold_layer is None
    assert baseline.gold_layer is None
    assert baseline.selection_path is None

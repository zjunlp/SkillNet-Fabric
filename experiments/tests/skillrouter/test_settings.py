from __future__ import annotations

import os
from pathlib import Path

import pytest

from skillfabric_experiments.core.profiles import ProfileLoader
from skillfabric_experiments.paths import OUTPUT_ROOT
from skillfabric_experiments.skillrouter.config import DEFAULT_CODEX_BIN
from skillfabric_experiments.skillrouter.settings import SkillRouterRunSettings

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


def _profile(name: str = "skillrouter/main") -> dict[str, object]:
    return ProfileLoader(PROFILE_ROOT).load(name)


def test_skillrouter_settings_resolve_current_paper_run() -> None:
    settings = SkillRouterRunSettings.from_profile(
        _profile(),
        experiment_root=EXPERIMENT_ROOT,
        graph_workspace=EXPERIMENT_ROOT / "hf-skillnet-fabric/graphs/skillrouter",
        budget=5,
        repetition=1,
    )

    assert settings.method == "skillfabric"
    assert settings.model == "gpt-5.6-terra"
    assert settings.reasoning_effort == "medium"
    assert settings.metadata_task_count == 87
    assert settings.scored_task_count == 75
    assert settings.parallel == 32
    assert settings.timeout_seconds == 7200
    assert settings.max_attempts == 2
    assert settings.seed_limit == 100
    assert settings.expanded_limit == 1000
    assert settings.max_depth == 2
    assert settings.codex_bin == DEFAULT_CODEX_BIN
    assert settings.run_id == "run-01"
    assert settings.run_root == (
        OUTPUT_ROOT / "skillrouter/skillfabric/gpt-5.6-terra/skillfabric/B5/run-01"
    )


def test_skillrouter_settings_are_not_frozen_to_paper_values() -> None:
    profile = ProfileLoader(PROFILE_ROOT).load(
        "skillrouter/main",
        overrides=(
            'model.id="local-model"',
            'model.reasoning_effort="low"',
            "run.parallel=3",
        ),
    )

    settings = SkillRouterRunSettings.from_profile(
        profile,
        experiment_root=EXPERIMENT_ROOT,
        graph_workspace=EXPERIMENT_ROOT / "graph",
        budget=17,
        repetition=4,
    )

    assert settings.model == "local-model"
    assert settings.reasoning_effort == "low"
    assert settings.parallel == 3
    assert settings.budget == 17
    assert settings.repetition == 4


def test_custom_run_id_reaches_the_executable_run_config() -> None:
    settings = SkillRouterRunSettings.from_profile(
        _profile(),
        experiment_root=EXPERIMENT_ROOT,
        graph_workspace=EXPERIMENT_ROOT / "graph",
        budget=5,
        repetition=1,
        run_id="paper-rerun",
    )

    config = settings.to_run_config()

    assert config.run_id == "paper-rerun"
    assert config.run_root == settings.run_root


def test_skillsvote_does_not_require_a_graph_workspace() -> None:
    settings = SkillRouterRunSettings.from_profile(
        _profile("skillrouter/skillsvote"),
        experiment_root=EXPERIMENT_ROOT,
        graph_workspace=None,
        budget=10,
        repetition=3,
    )

    assert settings.method == "skillsvote"
    assert settings.graph_workspace is None
    assert settings.seed_limit == 24
    assert settings.expanded_limit == 100


def test_skillfabric_requires_graph_workspace() -> None:
    with pytest.raises(ValueError, match="graph workspace"):
        SkillRouterRunSettings.from_profile(
            _profile(),
            experiment_root=EXPERIMENT_ROOT,
            graph_workspace=None,
            budget=5,
            repetition=1,
        )

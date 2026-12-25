from __future__ import annotations

import os
from pathlib import Path

import pytest

from skillfabric_experiments.agentskillos.settings import AgentSkillOSSettings
from skillfabric_experiments.core.profiles import ProfileLoader
from skillfabric_experiments.paths import DATA_ROOT, OUTPUT_ROOT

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
    tier: str = "seeds",
    *,
    executor_index: int = 0,
    overrides: tuple[str, ...] = (),
) -> AgentSkillOSSettings:
    profile = ProfileLoader(PROFILE_ROOT).load(
        "agentskillos/base",
        f"agentskillos/{tier}",
        overrides=overrides,
    )
    return AgentSkillOSSettings.from_profile(
        profile,
        experiment_root=EXPERIMENT_ROOT,
        graph_workspace=EXPERIMENT_ROOT / "hf-skillnet-fabric/graphs/agentskillos/seeds",
        executor_index=executor_index,
        run_id="paper-run",
    )


@pytest.mark.parametrize(
    ("tier", "skill_root"),
    (
        ("seeds", "skill_seeds"),
        ("500", "skill_top500"),
        ("1k", "skill_top1000"),
    ),
)
def test_agentskillos_tiers_keep_separate_skill_roots(
    tier: str,
    skill_root: str,
) -> None:
    settings = _settings(tier)

    assert settings.tier == tier
    assert settings.skill_root == (DATA_ROOT / "agentskillos" / skill_root)


def test_agentskillos_settings_preserve_current_pipeline_configuration() -> None:
    settings = _settings(executor_index=1)

    assert settings.model == "gpt-5.6-terra"
    assert settings.reasoning_effort == "xhigh"
    assert settings.task_count == 30
    assert settings.parallel == 5
    assert settings.max_selected_skills == 8
    assert settings.seed_limit == 8
    assert settings.expanded_limit == 100
    assert settings.max_depth == 2
    assert settings.explorer_max_turns == 24
    assert settings.planner_context_max_tokens == 100_000
    assert settings.executor_max_attempts == 2
    assert settings.executor_retry_delay_seconds == 30
    assert settings.run_root == (
        OUTPUT_ROOT / "agentskillos/skillfabric/gpt-5.6-terra/seeds/paper-run"
    )


def test_agentskillos_model_pairs_are_configurable() -> None:
    settings = _settings(
        overrides=(
            'run.executors=[{model="local-model",reasoning_effort="low"}]',
            "run.parallel=2",
        )
    )

    assert settings.model == "local-model"
    assert settings.reasoning_effort == "low"
    assert settings.parallel == 2


def test_agentskillos_settings_build_current_run_config() -> None:
    settings = _settings(
        tier="500",
        overrides=(
            'run.executors=[{model="local-model",reasoning_effort="low"}]',
            "execution.max_attempts=4",
        ),
    )

    config = settings.to_run_config()

    assert config.model == "local-model"
    assert config.reasoning_effort == "low"
    assert config.skill_root == settings.skill_root
    assert config.tasks_dir == settings.tasks_dir
    assert config.executor_retries == 3
    assert config.run_root == settings.run_root


def test_agentskillos_requires_nonempty_safe_run_id() -> None:
    profile = ProfileLoader(PROFILE_ROOT).load(
        "agentskillos/base",
        "agentskillos/seeds",
    )

    with pytest.raises(ValueError, match="run_id"):
        AgentSkillOSSettings.from_profile(
            profile,
            experiment_root=EXPERIMENT_ROOT,
            graph_workspace=EXPERIMENT_ROOT / "graph",
            executor_index=0,
            run_id="../unsafe",
        )

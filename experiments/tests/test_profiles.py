from __future__ import annotations

import os
from pathlib import Path

import pytest

from skillfabric_experiments.core.config import load_config

PROFILE_ROOT = Path(
    os.environ.get(
        "EXPERIMENT_PROFILE_ROOT",
        Path(__file__).resolve().parents[1] / "configs",
    )
)


def _profile(*relative: str, overrides: tuple[str, ...] = ()) -> dict[str, object]:
    paths = [
        PROFILE_ROOT / "defaults.toml",
        *(PROFILE_ROOT / item for item in relative),
    ]
    return load_config(paths, overrides=overrides)


def test_graphbuild_profiles_preserve_current_paper_settings() -> None:
    gsr = _profile("graph_build/base.toml", "graph_build/gsr.toml")
    gsb = _profile("graph_build/base.toml", "graph_build/gsb.toml")

    assert gsr["graph"] == {
        "id": "G_SR",
        "requires_parent": False,
        "publish_cache_snapshot": True,
    }
    assert gsb["graph"] == {
        "id": "G_SB",
        "requires_parent": True,
        "publish_cache_snapshot": False,
    }
    assert gsr["builder"] == {
        "model": "gpt-5.6-luna",
        "provider_model": "openai/responses/gpt-5.6-luna",
        "reasoning_effort": "medium",
        "candidate_top_k": 8,
        "relation_max_pairs": 4,
        "relation_max_prompt_tokens": 48_000,
    }
    assert gsr["embedding"]["model"] == "openai/bge-m3"
    assert gsr["embedding"]["dimension"] == 1024


def test_skillrouter_main_profile_matches_three_run_paper_protocol() -> None:
    profile = _profile("skillrouter/main.toml")

    assert profile["dataset"]["metadata_task_count"] == 87
    assert profile["dataset"]["scored_task_count"] == 75
    assert profile["run"]["budgets"] == [5, 10]
    assert profile["run"]["repetitions"] == [2, 3, 4]
    assert profile["run"]["parallel"] == 32
    assert profile["routing"] == {
        "seed_limit": 100,
        "expanded_limit": 1000,
        "max_depth": 2,
    }


def test_skillrouter_parameters_are_overridable_not_frozen() -> None:
    profile = _profile(
        "skillrouter/main.toml",
        overrides=(
            'model.id="custom-model"',
            'model.reasoning_effort="low"',
            "run.parallel=4",
            "routing.expanded_limit=250",
        ),
    )

    assert profile["model"] == {
        "id": "custom-model",
        "reasoning_effort": "low",
    }
    assert profile["run"]["parallel"] == 4
    assert profile["routing"]["expanded_limit"] == 250


def test_localization_profile_covers_the_paper_matrix_once() -> None:
    profile = _profile("skillrouter/localization.toml")

    assert profile["run"]["models"] == [
        "gpt-5.6-luna",
        "gpt-5.6-terra",
        "gpt-5.6-sol",
    ]
    assert profile["run"]["localization_budgets"] == [
        10,
        100,
        1000,
        5000,
        10_000,
        79_141,
    ]
    assert profile["run"]["repetitions"] == [1]
    assert profile["run"]["selection_budget"] == 10


@pytest.mark.parametrize(
    ("condition", "requires_graph", "uses_planner"),
    (
        ("without_skills", False, False),
        ("golden_skills", False, False),
        ("skillrouter", False, False),
        ("skillsvote", False, False),
        ("skillfabric", True, True),
    ),
)
def test_skillsbench_profiles_keep_condition_specific_behavior(
    condition: str,
    requires_graph: bool,
    uses_planner: bool,
) -> None:
    profile = _profile(
        "skillsbench/base.toml",
        f"skillsbench/{condition}.toml",
    )

    assert profile["condition"]["id"] == condition
    assert profile["condition"]["requires_graph"] is requires_graph
    assert profile["condition"]["uses_planner"] is uses_planner
    assert profile["dataset"]["release_root"] == "hf-skillnet-fabric/data/skillsbench/bench"
    assert profile["dataset"]["task_count"] == 87
    assert profile["run"]["trial_slots"] == [1, 2, 3]
    assert profile["run"]["server_rpm"] == 200
    assert profile["routing"]["max_selected_skills"] == 10
    assert profile["routing"]["explorer_max_attempts"] == 2
    assert profile["planning"] == {
        "timeout_seconds": 0,
        "max_attempts": 2,
    }
    assert profile["aggregation"] == {
        "bootstrap_resamples": 10_000,
        "bootstrap_seed": 2027,
        "confidence_level": 0.95,
    }


@pytest.mark.parametrize(
    ("tier", "skill_root"),
    (
        ("seeds", "hf-skillnet-fabric/data/agentskillos/skill_seeds"),
        ("500", "hf-skillnet-fabric/data/agentskillos/skill_top500"),
        ("1k", "hf-skillnet-fabric/data/agentskillos/skill_top1000"),
    ),
)
def test_agentskillos_profiles_keep_tier_data_separate(
    tier: str,
    skill_root: str,
) -> None:
    profile = _profile(
        "agentskillos/base.toml",
        f"agentskillos/{tier}.toml",
    )

    assert profile["tier"] == {"id": tier, "skill_root": skill_root}
    assert profile["routing"] == {
        "max_selected_skills": 8,
        "seed_limit": 8,
        "expanded_limit": 100,
        "max_depth": 2,
        "explorer_max_turns": 24,
        "explorer_load_timeout_ms": 30_000,
        "explorer_timeout_seconds": 300,
        "explorer_max_attempts": 2,
        "explorer_retry_delay_seconds": 1,
    }
    assert profile["execution"] == {
        "max_attempts": 2,
        "retry_delay_seconds": 30,
    }


def test_agentskillos_ablation_profile_preserves_current_analysis_matrix() -> None:
    profile = _profile("agentskillos/ablation.toml")

    assert profile["run"] == {
        "parallel": 12,
        "task_limit": 30,
        "variants": [
            "full",
            "no_graph_expansion",
            "no_relations",
            "no_cards",
            "no_sources",
        ],
        "continue_on_error": True,
    }
    assert profile["judge"] == {
        "model": "gpt-5.6-terra",
        "reasoning_effort": "medium",
        "concurrency": 10,
        "alpha": 0.1,
    }


def test_agentskillos_ranking_profile_preserves_current_comparison() -> None:
    profile = _profile("agentskillos/ranking.toml")

    assert profile["ranking"] == {
        "method_labels": [
            "w/o Skills",
            "Full Pool",
            "AgentSkillOS",
            "SkillNet-Fabric",
        ],
        "tiers": ["seeds", "500", "1k"],
        "task_count": 30,
    }
    assert profile["judge"]["max_attempts"] == 2


def test_every_checked_in_profile_is_secret_free_and_loadable() -> None:
    for path in sorted(PROFILE_ROOT.rglob("*.toml")):
        load_config([path])

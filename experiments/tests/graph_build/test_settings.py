from __future__ import annotations

import os
from pathlib import Path

import pytest

from skillfabric_experiments.core.profiles import ProfileLoader
from skillfabric_experiments.graph_build.settings import GraphBuildSettings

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


def _profile(graph: str, *, overrides: tuple[str, ...] = ()) -> dict[str, object]:
    return ProfileLoader(PROFILE_ROOT).load(
        "graph_build/base",
        f"graph_build/{graph}",
        overrides=overrides,
    )


def test_gsr_settings_preserve_current_graph_build_configuration() -> None:
    settings = GraphBuildSettings.from_profile(
        _profile("gsr"),
        experiment_root=EXPERIMENT_ROOT,
        build_id="gsr-current",
    )

    assert settings.graph == "G_SR"
    assert settings.build_id == "gsr-current"
    assert settings.builder_model == "gpt-5.6-luna"
    assert settings.provider_model == "openai/responses/gpt-5.6-luna"
    assert settings.reasoning_effort == "medium"
    assert settings.embedding_model == "openai/bge-m3"
    assert settings.embedding_dimension == 1024
    assert settings.candidate_top_k == 8
    assert settings.relation_max_pairs == 4
    assert settings.relation_max_prompt_tokens == 48_000
    assert settings.embedding_concurrency == 16
    assert settings.contract_llm_concurrency == 96
    assert settings.relation_llm_concurrency == 64
    assert settings.cycle_llm_concurrency == 384


def test_gsb_requires_explicit_parent_inputs() -> None:
    with pytest.raises(ValueError, match="parent build"):
        GraphBuildSettings.from_profile(
            _profile("gsb"),
            experiment_root=EXPERIMENT_ROOT,
            build_id="gsb-current",
        )


def test_gsb_resolves_parent_and_snapshot() -> None:
    settings = GraphBuildSettings.from_profile(
        _profile("gsb"),
        experiment_root=EXPERIMENT_ROOT,
        build_id="gsb-current",
        parent_build_id="gsr-current",
        cache_snapshot=EXPERIMENT_ROOT / "outputs/graphs/cache_snapshots/gsr-current",
    )

    assert settings.graph == "G_SB"
    assert settings.parent_build_id == "gsr-current"
    assert settings.cache_snapshot == (
        EXPERIMENT_ROOT / "outputs/graphs/cache_snapshots/gsr-current"
    )


def test_graphbuild_runtime_parameters_are_configurable() -> None:
    settings = GraphBuildSettings.from_profile(
        _profile(
            "gsr",
            overrides=(
                'builder.model="local-builder"',
                "runtime.contract_llm_concurrency=7",
                "embedding.batch_size=12",
            ),
        ),
        experiment_root=EXPERIMENT_ROOT,
        build_id="custom",
    )

    assert settings.builder_model == "local-builder"
    assert settings.contract_llm_concurrency == 7
    assert settings.embedding_batch_size == 12


def test_graphbuild_resume_and_rebuild_are_mutually_exclusive() -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        GraphBuildSettings.from_profile(
            _profile("gsr"),
            experiment_root=EXPERIMENT_ROOT,
            build_id="current",
            resume=True,
            rebuild=True,
        )

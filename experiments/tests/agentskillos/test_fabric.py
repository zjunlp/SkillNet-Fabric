from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
from skillfabric.graph.models import Edge
from skillfabric.router.config import RouterConfig
from skillfabric.router.models import RouterBundleConfig
from skillfabric.wiki.loader import WikiSource

from skillfabric_experiments.core.fabric import AgentSkillOSFabric, build_router_bundle


def test_agent_fabric_builds_canonical_router_config(tmp_path: Path, monkeypatch) -> None:
    from skillfabric_experiments.core import fabric

    captured = None
    expected = object()

    def fake_route_task(config, **options):
        nonlocal captured
        captured = (config, options)
        return expected

    monkeypatch.setattr(fabric, "_route_task", fake_route_task)
    graph = tmp_path / "graph"
    instance = AgentSkillOSFabric(workspace=graph, env_file=tmp_path / "runtime.env")

    result = instance.route(
        "route this",
        seed_limit=7,
        expanded_limit=21,
        max_depth=3,
        max_selected_skills=5,
        required_selected_skills=5,
        trace_id="trace",
        explorer_max_attempts=4,
    )

    assert result is expected
    assert captured is not None
    config, options = captured
    assert config.workspace == graph.resolve()
    assert config.query == "route this"
    assert config.seed_limit == 7
    assert config.expanded_limit == 21
    assert config.max_depth == 3
    assert config.max_selected_skills == 5
    assert config.trace_id == "trace"
    assert config.explorer_max_attempts == 4
    assert options == {
        "sdk_runtime": None,
        "embedding_provider": None,
        "explorer_backend": None,
        "required_selected_skills": 5,
        "augment_similar": True,
    }


def test_agent_fabric_rejects_unknown_route_options(tmp_path: Path) -> None:
    instance = AgentSkillOSFabric(workspace=tmp_path / "graph")

    with pytest.raises(TypeError, match="unsupported route option"):
        instance.route("route this", unknown=True)


def test_build_router_bundle_adapts_public_bundle_config(monkeypatch, tmp_path: Path) -> None:
    from skillfabric_experiments.core import fabric

    captured = None
    expected = object()

    def fake_build(config, workspace, embedding_provider, *, augment_similar):
        assert not augment_similar
        nonlocal captured
        captured = (config, workspace, embedding_provider)
        return expected

    monkeypatch.setattr(fabric, "_build_router_bundle", fake_build)
    provider = object()
    config = RouterBundleConfig(
        workspace=tmp_path / "graph",
        query="route this",
        env_file=tmp_path / "runtime.env",
        seed_limit=7,
        expanded_limit=21,
        max_depth=3,
    )

    assert build_router_bundle(config, embedding_provider=provider) is expected
    assert captured is not None
    router_config, workspace, passed_provider = captured
    assert isinstance(router_config, RouterConfig)
    assert router_config.workspace == (tmp_path / "graph")
    assert router_config.query == "route this"
    assert router_config.env_file == (tmp_path / "runtime.env")
    assert router_config.seed_limit == 7
    assert router_config.expanded_limit == 21
    assert router_config.max_depth == 3
    assert workspace.root == (tmp_path / "graph")
    assert passed_provider is provider


def test_build_router_bundle_rejects_wrong_config() -> None:
    with pytest.raises(TypeError, match="RouterBundleConfig"):
        build_router_bundle(object())


def test_build_router_bundle_reuses_workspace_source_under_concurrency(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from skillfabric_experiments.core import fabric

    source = WikiSource(
        build_id="build-1",
        skills={"skill:one": object()},
        contracts={},
        core_edges=(),
    )
    calls = 0

    def counted_loader(_workspace):
        nonlocal calls
        calls += 1
        time.sleep(0.02)
        return source

    monkeypatch.setattr(fabric, "load_wiki_source", counted_loader)
    monkeypatch.setattr(fabric, "retrieve_seed_candidates", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(
        fabric,
        "expand_semantic_candidates",
        lambda *_args, **_kwargs: SimpleNamespace(candidates=(), alternatives=()),
    )

    def build(query: str):
        return build_router_bundle(
            RouterBundleConfig(
                workspace=tmp_path,
                query=query,
                seed_limit=1,
                expanded_limit=1,
                max_depth=1,
            )
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        bundles = list(pool.map(build, (f"query-{index}" for index in range(8))))

    assert calls == 1
    assert [bundle.query for bundle in bundles] == [f"query-{index}" for index in range(8)]


def test_build_router_bundle_reloads_source_after_workspace_artifact_change(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from skillfabric_experiments.core import fabric

    for relative in (
        "status.json",
        "graph/graph.json",
        "graph/registry.jsonl",
        "graph/contracts.jsonl",
    ):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"0")

    source = WikiSource(
        build_id="build-1",
        skills={"skill:one": object()},
        contracts={},
        core_edges=(),
    )
    calls = 0

    def counted_loader(_workspace):
        nonlocal calls
        calls += 1
        return source

    monkeypatch.setattr(fabric, "load_wiki_source", counted_loader)
    monkeypatch.setattr(fabric, "retrieve_seed_candidates", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(
        fabric,
        "expand_semantic_candidates",
        lambda *_args, **_kwargs: SimpleNamespace(candidates=(), alternatives=()),
    )
    fabric.clear_workspace_source_cache()

    def build(query: str):
        return build_router_bundle(
            RouterBundleConfig(
                workspace=tmp_path,
                query=query,
                seed_limit=1,
                expanded_limit=1,
                max_depth=1,
            )
        )

    build("before-change")
    (tmp_path / "graph" / "registry.jsonl").write_bytes(b"01")
    build("after-change")

    assert calls == 2


def test_build_router_bundle_keeps_graph_edges_for_selectable_alternatives(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from skillfabric_experiments.core import fabric

    seed = SimpleNamespace(skill_id="skill:seed")
    prerequisite = SimpleNamespace(skill_id="skill:prerequisite")
    alternative = SimpleNamespace(skill_id="skill:alternative")
    dependency = Edge(
        source=alternative.skill_id,
        target=prerequisite.skill_id,
        type="depend_on",
        confidence=0.9,
        reason="The alternative requires this prerequisite.",
    )
    source = WikiSource(
        build_id="build-1",
        skills={
            seed.skill_id: object(),
            prerequisite.skill_id: object(),
            alternative.skill_id: object(),
        },
        contracts={},
        core_edges=(dependency,),
    )
    monkeypatch.setattr(fabric, "load_wiki_source", lambda _workspace: source)
    monkeypatch.setattr(fabric, "retrieve_seed_candidates", lambda *_args, **_kwargs: [seed])
    monkeypatch.setattr(
        fabric,
        "expand_semantic_candidates",
        lambda *_args, **_kwargs: SimpleNamespace(
            candidates=(seed, prerequisite),
            alternatives=(alternative,),
        ),
    )
    fabric.clear_workspace_source_cache()

    bundle = build_router_bundle(
        RouterBundleConfig(
            workspace=tmp_path,
            query="use the best implementation",
            seed_limit=1,
            expanded_limit=2,
            max_depth=1,
        )
    )

    assert bundle.graph_edges == (dependency,)

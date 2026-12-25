from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from skillfabric.graph.builder import (
    BuildConfig,
    _BuildDependencies,
    build_workspace,
)
from skillfabric.graph.semantic.candidates import CandidateRetrievalError
from skillfabric.indexing.embeddings import DEFAULT_EMBEDDING_MODEL_ID, ApiEmbeddingProvider
from skillfabric.storage import Workspace
from skillfabric.wiki.health import analyze_wiki_health
from skillfabric.wiki.loader import WikiSource, clear_wiki_source_cache, load_wiki_source
from skillfabric.wiki.materializer import materialize_full_wiki
from skillfabric.wiki.models import WikiBuildConfig
from skillfabric.wiki.pages import frontmatter
from tests.support import (
    FIXTURE_SKILLS,
    FakeEmbeddingProvider,
    FixtureContractExtractor,
    FixtureRelationJudge,
    StaticContractExtractor,
    StaticRelationJudge,
    make_skill,
)


def _build(workspace: Path, *, contracts=None, judge=None):
    return build_workspace(
        BuildConfig(skill_root=FIXTURE_SKILLS, workspace=workspace),
        dependencies=_BuildDependencies(
            contract_extractor=contracts or FixtureContractExtractor(),
            relation_judge=judge or FixtureRelationJudge(),
            embedding_provider=FakeEmbeddingProvider(),
            build_id="semantic-builder-test",
        ),
    )


def test_builder_writes_current_semantic_artifacts(tmp_path) -> None:
    workspace = tmp_path / ".skillfabric"

    result = _build(workspace)

    assert set(result.graph.to_dict()) == {"build_id", "nodes", "edges"}
    assert {path.name for path in (workspace / "graph").iterdir()} == {
        "registry.jsonl",
        "contracts.jsonl",
        "relation_decisions.jsonl",
        "graph.json",
        "bm25.sqlite",
        "embeddings.json",
        "embeddings.npy",
    }
    assert {path.name for path in (workspace / "cache").iterdir()} == {
        "contracts.json",
        "relation_decisions.json",
        "embeddings.json",
    }
    assert not (workspace / "reports").exists()


def test_builder_accepts_a_single_skill_library(tmp_path) -> None:
    skill_root = tmp_path / "skills"
    shutil.copytree(FIXTURE_SKILLS / "pdf-table-parser", skill_root / "pdf-table-parser")
    workspace = tmp_path / ".skillfabric"

    result = build_workspace(
        BuildConfig(skill_root=skill_root, workspace=workspace),
        dependencies=_BuildDependencies(
            contract_extractor=FixtureContractExtractor(),
            relation_judge=FixtureRelationJudge(),
            embedding_provider=FakeEmbeddingProvider(),
            build_id="single-skill-test",
        ),
    )

    assert result.wiki.health.summary == {
        "missing_skill_page_count": 0,
        "broken_link_count": 0,
        "orphan_skill_page_count": 0,
        "skill_without_contract_sections_count": 0,
        "skill_without_related_links_count": 0,
        "raw_llm_output_leak_count": 0,
    }


def test_wiki_health_ignores_external_markdown_links_in_index(tmp_path) -> None:
    workspace = tmp_path / ".skillfabric"
    _build(workspace)
    index = workspace / "wiki" / "index.md"
    index.write_text(
        index.read_text(encoding="utf-8") + "\n- [External docs](https://example.com/docs)\n",
        encoding="utf-8",
    )
    workspace_obj = Workspace(workspace)

    report = analyze_wiki_health(workspace_obj, source=load_wiki_source(workspace_obj))

    assert report.summary == {
        "missing_skill_page_count": 0,
        "broken_link_count": 0,
        "orphan_skill_page_count": 0,
        "skill_without_contract_sections_count": 0,
        "skill_without_related_links_count": 0,
        "raw_llm_output_leak_count": 0,
    }


def test_build_publishes_full_wiki_before_ready_status(tmp_path) -> None:
    workspace = tmp_path / ".skillfabric"

    result = _build(workspace)
    status = json.loads((workspace / "status.json").read_text(encoding="utf-8"))

    assert status == {
        "state": "ready",
        "stage": "complete",
        "build_id": "semantic-builder-test",
    }
    assert result.wiki.pages_written > 0
    assert (workspace / "wiki" / "index.md").is_file()
    assert not (workspace / "wiki" / "manifest.json").exists()


def test_full_wiki_materialization_failure_marks_workspace_failed(tmp_path, monkeypatch) -> None:
    workspace = tmp_path / ".skillfabric"
    monkeypatch.setattr(
        "skillfabric.graph.builder.materialize_full_wiki",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("render failed")),
    )

    with pytest.raises(RuntimeError, match="render failed"):
        _build(workspace)

    status = json.loads((workspace / "status.json").read_text(encoding="utf-8"))
    assert status == {
        "state": "failed",
        "failed_stage": "wiki",
        "build_id": "semantic-builder-test",
        "error_type": "RuntimeError",
        "error": "render failed",
    }


def test_loader_rejects_registry_source_hash_mismatch(tmp_path) -> None:
    workspace = tmp_path / ".skillfabric"
    _build(workspace)
    registry = workspace / "graph" / "registry.jsonl"
    rows = [json.loads(line) for line in registry.read_text(encoding="utf-8").splitlines()]
    rows[0]["raw_text"] += "\nTampered source."
    registry.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    clear_wiki_source_cache()

    with pytest.raises(ValueError, match="registry source hash differs"):
        load_wiki_source(Workspace(workspace))


def test_frontmatter_serializes_multiline_values_as_valid_yaml() -> None:
    rendered = frontmatter({"description": "first line: value\nsecond line", "tags": ["a", "b"]})

    assert yaml.safe_load(rendered.split("---", 2)[1]) == {
        "description": "first line: value\nsecond line",
        "tags": ["a", "b"],
    }


def test_api_embedding_provider_forwards_request_configuration() -> None:
    provider = ApiEmbeddingProvider(
        dimension=2,
        api_key="embedding-key",
        api_base="https://embedding.example/v1",
        timeout=17,
        max_retries=4,
    )
    calls: list[dict[str, object]] = []

    def fake_embedding(**kwargs: object) -> dict[str, object]:
        calls.append(dict(kwargs))
        return {"data": [{"embedding": [0.25, 0.75]}]}

    fake_litellm = type("FakeLiteLLM", (), {"embedding": staticmethod(fake_embedding)})
    with patch.dict("sys.modules", {"litellm": fake_litellm}):
        vector = provider.embed("find pdf table parser")

    assert vector == [0.25, 0.75]
    assert calls == [
        {
            "model": DEFAULT_EMBEDDING_MODEL_ID,
            "input": ["find pdf table parser"],
            "timeout": 17,
            "request_timeout": 17,
            "max_retries": 4,
            "api_key": "embedding-key",
            "api_base": "https://embedding.example/v1",
        }
    ]


@pytest.mark.parametrize(
    ("vector", "dimension", "message"),
    [
        ([0.2, 0.8], 3, "dimension"),
        ([0.0, 0.0], 2, "finite and non-zero"),
        ([float("nan"), 1.0], 2, "finite and non-zero"),
    ],
)
def test_api_embedding_provider_rejects_invalid_vectors(
    vector: list[float],
    dimension: int,
    message: str,
) -> None:
    provider = ApiEmbeddingProvider(dimension=dimension)
    fake_litellm = type(
        "FakeLiteLLM",
        (),
        {"embedding": staticmethod(lambda **_kwargs: {"data": [{"embedding": vector}]})},
    )

    with (
        patch.dict("sys.modules", {"litellm": fake_litellm}),
        pytest.raises(RuntimeError, match=message),
    ):
        provider.embed("invalid vector")


def test_api_embedding_provider_prefers_embedding_specific_config(tmp_path) -> None:
    env_path = tmp_path / ".env.test"
    env_path.write_text(
        "API_KEY=shared-key\n"
        "BASE_URL=https://shared.example/v1\n"
        "EMBEDDING_API_KEY=embedding-key\n"
        "EMBEDDING_BASE_URL=https://embedding.example/v1\n"
        "EMBEDDING_MODEL=openai/custom-embedding\n",
        encoding="utf-8",
    )

    provider = ApiEmbeddingProvider.from_env(env_path=env_path)

    assert provider.api_key == "embedding-key"
    assert provider.api_base == "https://embedding.example/v1"
    assert provider.model_id == "openai/custom-embedding"


def test_build_stats_contain_public_build_counts(tmp_path) -> None:
    workspace = tmp_path / ".skillfabric"
    result = _build(workspace)

    assert set(result.stats) == {
        "incremental",
        "added_skill_count",
        "modified_skill_count",
        "removed_skill_count",
        "reused_skill_count",
        "skill_count",
        "edge_count",
        "edge_counts",
        "candidate_pair_count",
        "accepted_relation_count",
        "rejected_relation_count",
        "contract_cache_hits",
        "relation_cache_hits",
        "cycle_review_count",
        "embedding_cache_hits",
        "new_embedding_count",
    }
    assert not (result.workspace.root / "reports").exists()


def test_full_wiki_does_not_duplicate_canonical_graph_metadata(tmp_path) -> None:
    workspace = tmp_path / ".skillfabric"
    result = _build(workspace)

    assert result.wiki.pages_written == 2 * len(result.graph.nodes) + 1
    assert not (workspace / "wiki" / "manifest.json").exists()


def test_full_wiki_rejects_page_collisions_before_replacing_existing_output(tmp_path) -> None:
    workspace = tmp_path / ".skillfabric"
    wiki = workspace / "wiki"
    wiki.mkdir(parents=True)
    sentinel = wiki / "existing.md"
    sentinel.write_text("existing wiki\n", encoding="utf-8")
    first = make_skill("skill:技能", "first", "First skill source.")
    second = make_skill("skill:能力", "second", "Second skill source.")
    source = WikiSource(
        build_id="collision-test",
        skills={first.id: first, second.id: second},
        contracts={},
        core_edges=[],
    )

    with pytest.raises(ValueError, match="wiki page path collision"):
        materialize_full_wiki(WikiBuildConfig(workspace=workspace), source=source)

    assert sentinel.read_text(encoding="utf-8") == "existing wiki\n"


def test_fixture_build_recovers_operational_chains_without_similarity_noise(tmp_path) -> None:
    result = _build(tmp_path / ".skillfabric")
    edges = {(edge.source, edge.target, edge.type) for edge in result.graph.edges}

    assert edges == {
        ("skill:pdf-table-parser", "skill:financial-kpi-extractor", "depend_on"),
        ("skill:financial-kpi-extractor", "skill:report-writer", "depend_on"),
        ("skill:webshop-product-search", "skill:webshop-product-evaluator", "depend_on"),
        ("skill:analyze-ci", "skill:testing-python", "compose_with"),
    }
    assert result.stats["edge_counts"] == {
        "depend_on": 3,
        "compose_with": 1,
        "similar_to": 0,
    }


def test_duplicate_skill_ids_fail_before_contract_extraction(tmp_path) -> None:
    skill_root = tmp_path / "skills"
    for directory in ("first", "second"):
        path = skill_root / directory / "SKILL.md"
        path.parent.mkdir(parents=True)
        path.write_text(
            "---\nname: duplicate\ndescription: Duplicate fixture.\n---\n\n# Duplicate\n",
            encoding="utf-8",
        )

    class CountingExtractor:
        model_id = "counting-model"

        def __init__(self) -> None:
            self.calls: list[str] = []

        def extract(self, skill):
            self.calls.append(skill.id)
            return {
                "capability": "Duplicate capability.",
                "when_to_use": "Use for duplicate tests.",
                "requires": [],
                "produces": [],
                "tools": [],
                "evidence": [{"line": 1}],
            }

    extractor = CountingExtractor()
    workspace = tmp_path / ".skillfabric"

    with pytest.raises(ValueError, match="duplicate skill id"):
        build_workspace(
            BuildConfig(skill_root=skill_root, workspace=workspace),
            dependencies=_BuildDependencies(
                contract_extractor=extractor,
                relation_judge=StaticRelationJudge(model_id="unused", responses={}),
                embedding_provider=FakeEmbeddingProvider(),
                build_id="duplicate-skill-test",
            ),
        )

    assert extractor.calls == []
    status = json.loads((workspace / "status.json").read_text(encoding="utf-8"))
    assert status["failed_stage"] == "scan"


def test_graph_edges_have_one_canonical_semantic_schema(tmp_path) -> None:
    result = _build(tmp_path / ".skillfabric")

    for edge in result.graph.edges:
        assert set(edge.to_dict()) == {
            "source",
            "target",
            "type",
            "confidence",
            "evidence",
            "reason",
        }
        assert edge.evidence
    relation_rows = [
        json.loads(line)
        for line in (result.workspace.graph_dir / "relation_decisions.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert all(
        set(row)
        == {
            "candidate",
            "relation",
            "source_skill",
            "target_skill",
            "confidence",
            "reason",
            "evidence",
        }
        for row in relation_rows
    )


def test_second_build_reuses_contract_and_relation_decision_caches(tmp_path) -> None:
    workspace = tmp_path / ".skillfabric"
    contracts = FixtureContractExtractor()
    judge = FixtureRelationJudge()

    first = _build(workspace, contracts=contracts, judge=judge)
    first_contract_calls = len(contracts.calls)
    first_judge_calls = len(judge.calls)
    second = _build(workspace, contracts=contracts, judge=judge)

    assert first_contract_calls == len(first.graph.nodes)
    assert first_judge_calls == first.stats["candidate_pair_count"]
    assert len(contracts.calls) == first_contract_calls
    assert len(judge.calls) == first_judge_calls
    assert second.stats["contract_cache_hits"] == len(second.graph.nodes)
    assert second.stats["relation_cache_hits"] == second.stats["candidate_pair_count"]


def test_rebuild_rejects_corrupted_embedding_store_instead_of_deleting_it(tmp_path) -> None:
    workspace = tmp_path / ".skillfabric"
    _build(workspace)
    store = workspace / "cache" / "embeddings.json"
    store.write_text("not-json\n", encoding="utf-8")

    with pytest.raises(CandidateRetrievalError, match="embedding store"):
        _build(workspace)

    assert store.read_text(encoding="utf-8") == "not-json\n"


def test_rebuild_replaces_existing_status_without_a_version_gate(tmp_path) -> None:
    workspace = tmp_path / ".skillfabric"
    workspace.mkdir()
    status = workspace / "status.json"
    status.write_text('{"state":"ready","build_id":"previous"}\n', encoding="utf-8")

    result = _build(workspace)

    assert result.graph.build_id == "semantic-builder-test"
    assert json.loads(status.read_text(encoding="utf-8")) == {
        "state": "ready",
        "stage": "complete",
        "build_id": "semantic-builder-test",
    }


def test_build_lock_contention_does_not_overwrite_active_status(tmp_path) -> None:
    workspace = tmp_path / ".skillfabric"
    workspace.mkdir()
    status = workspace / "status.json"
    active_status = {
        "state": "building",
        "stage": "contracts",
        "build_id": "active-build",
    }
    status.write_text(json.dumps(active_status) + "\n", encoding="utf-8")
    (workspace / "build.lock").write_text(str(os.getpid()), encoding="utf-8")

    with pytest.raises(RuntimeError, match="build lock already exists"):
        _build(workspace)

    assert json.loads(status.read_text(encoding="utf-8")) == active_status


def test_failed_contract_stage_writes_sanitized_status(tmp_path) -> None:
    workspace = tmp_path / ".skillfabric"
    invalid = StaticContractExtractor(
        model_id="invalid-contract-model",
        responses={skill_id: {"error": "sk-sensitive-value"} for skill_id in _fixture_skill_ids()},
    )

    with pytest.raises(Exception, match="contract extraction failed"):
        _build(
            workspace,
            contracts=invalid,
            judge=StaticRelationJudge(model_id="unused", responses={}),
        )

    status = json.loads((workspace / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "failed"
    assert status["failed_stage"] == "contracts"
    assert "sk-sensitive-value" not in json.dumps(status)


def _fixture_skill_ids() -> list[str]:
    return [f"skill:{path.parent.name}" for path in sorted(FIXTURE_SKILLS.glob("*/SKILL.md"))]

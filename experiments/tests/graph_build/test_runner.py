from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from skillfabric.graph.contracts.models import SkillContract
from skillfabric.graph.semantic.models import (
    CandidateHit,
    CandidatePair,
    EmbeddingRecord,
)
from skillfabric.indexing.bm25 import build_bm25_index
from skillfabric.indexing.canonical import contract_skill_text, hash_text
from skillfabric.runtime.jobs import LLMJobOptions

import skillfabric_experiments.graph_build.runner as runner_module
from skillfabric_experiments.core.artifacts import file_sha256
from skillfabric_experiments.graph_build.cache import create_cache_snapshot
from skillfabric_experiments.graph_build.corpus import prepare_corpora
from skillfabric_experiments.graph_build.large_scale.candidate_checkpoint import (
    CandidateCheckpointError,
    load_candidate_checkpoint,
)
from skillfabric_experiments.graph_build.large_scale.candidates import (
    retrieve_candidate_pairs_large_scale,
)
from skillfabric_experiments.graph_build.large_scale.contracts import (
    extract_skill_contracts_large_scale,
)
from skillfabric_experiments.graph_build.large_scale.cycle_projection import CycleProjectionOptions
from skillfabric_experiments.graph_build.large_scale.embedding_store import (
    load_binary_embedding_store,
    write_binary_embedding_store,
)
from skillfabric_experiments.graph_build.large_scale.projection import (
    project_relation_decisions_large_scale,
)
from skillfabric_experiments.graph_build.large_scale.relations import (
    validate_candidate_pairs_batched,
)
from skillfabric_experiments.graph_build.large_scale.wiki import build_wiki_large_scale
from skillfabric_experiments.graph_build.models import (
    DEFAULT_RUNTIME_TUNING,
    FORMAL_BUILD_PROTOCOL,
    BuildRuntimeTuning,
    GraphDefinition,
    GraphKind,
)
from skillfabric_experiments.graph_build.runner import (
    DEFAULT_STAGES,
    BuildConfig,
    BuildDependencies,
    BuildStages,
    ResumeError,
    run_build,
    validate_published_workspace,
)


def test_publication_filesystem_preflight_accepts_local_roots_and_rejects_symlinks(
    tmp_path: Path,
) -> None:
    work = tmp_path / ".work" / "G_SR" / "build-1"
    final = tmp_path / "graphs" / "G_SR"
    runner_module._validate_publication_filesystem(work, final)

    real_work_root = tmp_path / "real-work"
    real_work_root.mkdir()
    linked_work_root = tmp_path / "linked-work"
    linked_work_root.symlink_to(real_work_root, target_is_directory=True)
    with pytest.raises(ResumeError, match="symlink"):
        runner_module._validate_publication_filesystem(
            linked_work_root / "G_SR" / "build-1",
            final,
        )


@dataclass
class FakeContractRecord:
    contract: SkillContract
    cache_hit: bool = False


@dataclass
class FakeDecision:
    skill_id: str
    relation: str = "none"
    cache_hit: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate": {"skill_a": self.skill_id, "skill_b": self.skill_id, "hits": []},
            "relation": self.relation,
            "source_skill": self.skill_id,
            "target_skill": self.skill_id,
            "confidence": 0.0,
            "reason": "fixture",
            "evidence": [],
        }


class FakeStagesFactory:
    def __init__(
        self,
        *,
        fail_contracts_once: bool = False,
        fail_relations_once: bool = False,
        fail_wiki_once: bool = False,
        legacy_semantic_embeddings: bool = False,
    ) -> None:
        self.calls: list[str] = []
        self.candidate_top_ks: list[int] = []
        self.candidate_workers: list[tuple[int, int]] = []
        self.candidate_query_batches: list[int] = []
        self.relation_limits: list[tuple[int, int]] = []
        self.allowed_orphan_counts: list[int] = []
        self.projection_kwargs: list[dict[str, Any]] = []
        self.fail_contracts_once = fail_contracts_once
        self.fail_relations_once = fail_relations_once
        self.fail_wiki_once = fail_wiki_once
        self.legacy_semantic_embeddings = legacy_semantic_embeddings

    def stages(self) -> BuildStages:
        def contracts(
            skills: list[Any],
            *,
            extractor: Any,
            cache_path: Path,
            job_options: Any,
        ) -> list[FakeContractRecord]:
            del extractor, job_options
            self.calls.append("contracts")
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache = (
                json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
            )
            cache["fixture"] = {"skill_id": skills[0].id, "accepted": True}
            cache_path.write_text(json.dumps(cache) + "\n", encoding="utf-8")
            if self.fail_contracts_once:
                self.fail_contracts_once = False
                raise RuntimeError(
                    "API_KEY=secret-value Authorization: Bearer bearer-secret provider failed"
                )
            records: list[FakeContractRecord] = []
            for skill in skills:
                contract = (
                    SkillContract.from_extraction(
                        skill,
                        {
                            "capability": f"Use {skill.name}.",
                            "when_to_use": skill.description or f"Use {skill.name}.",
                            "requires": [],
                            "produces": [],
                            "tools": [],
                            "evidence": [{"line": 1}],
                        },
                    )
                    if skill.raw_text.strip()
                    else SkillContract.from_empty_source(skill)
                )
                records.append(FakeContractRecord(contract))
            return records

        def bm25(
            skills: list[Any],
            path: Path,
            *,
            contracts: dict[str, SkillContract],
        ) -> None:
            del skills, contracts
            self.calls.append("bm25")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("fixture bm25\n", encoding="utf-8")

        def retrieve(
            contracts: dict[str, SkillContract],
            skills: list[Any],
            *,
            provider: Any,
            bm25_path: Path,
            store_path: Path,
            candidate_top_k: int,
            faiss_threads: int,
            bm25_workers: int,
            faiss_query_batch_rows: int,
            scale_report_path: Path,
        ) -> Any:
            del bm25_path
            self.calls.append("candidates")
            self.candidate_top_ks.append(candidate_top_k)
            self.candidate_workers.append((faiss_threads, bm25_workers))
            self.candidate_query_batches.append(faiss_query_batch_rows)
            scale_report_path.parent.mkdir(parents=True, exist_ok=True)
            embedding_skills = [
                skill
                for skill in skills
                if not self.legacy_semantic_embeddings
                or contracts[skill.id].source_status == "available"
            ]
            scale_report_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "embedding_record_count": len(embedding_skills),
                        "estimated_embedding_matrix_bytes": (
                            len(embedding_skills) * provider.dimension * 4
                        ),
                        "empty_source_contract_count": len(skills) - len(embedding_skills),
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            write_binary_embedding_store(
                store_path,
                model_id=provider.model_id,
                dimension=provider.dimension,
                records=[
                    EmbeddingRecord(
                        key=f"skill:{skill.id}",
                        skill_id=skill.id,
                        kind="skill",
                        field_name="",
                        text_hash=hash_text(contract_skill_text(skill, contracts[skill.id])),
                        vector=(1.0, *(0.0 for _ in range(provider.dimension - 1))),
                    )
                    for skill in embedding_skills
                ],
            )
            candidate_pairs: tuple[CandidatePair, ...] = ()
            if self.legacy_semantic_embeddings:
                semantic_skill_ids = sorted(
                    skill.id for skill in skills if contracts[skill.id].source_status == "available"
                )
                candidate_pairs = (
                    CandidatePair(
                        skill_a=semantic_skill_ids[0],
                        skill_b=semantic_skill_ids[1],
                        hits=(
                            CandidateHit(
                                channel="similarity",
                                query_skill=semantic_skill_ids[0],
                                matched_skill=semantic_skill_ids[1],
                                rank=1,
                                query_field="",
                                matched_field="",
                                evidence=(),
                            ),
                        ),
                    ),
                )
            return SimpleNamespace(
                pairs=candidate_pairs,
                metrics={
                    "model_id": provider.model_id,
                    "dimension": provider.dimension,
                    "embedded_record_count": len(embedding_skills),
                    "new_embedding_count": len(embedding_skills),
                    "cache_hit_count": 0,
                    "candidate_pair_count": len(candidate_pairs),
                    "empty_source_contract_count": len(skills) - len(embedding_skills),
                },
            )

        def decisions(
            pairs: tuple[Any, ...],
            skills: list[Any],
            contracts: dict[str, SkillContract],
            *,
            judge: Any,
            cache_path: Path,
            job_options: Any,
            max_pairs: int,
            max_prompt_tokens: int,
            allowed_orphan_cache_keys: set[str] | frozenset[str],
        ) -> list[FakeDecision]:
            del pairs, skills, contracts, judge, job_options
            self.calls.append("relations")
            self.relation_limits.append((max_pairs, max_prompt_tokens))
            self.allowed_orphan_counts.append(len(allowed_orphan_cache_keys))
            cache = (
                json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
            )
            cache.setdefault("preserved-relation", {"relation": "none"})
            cache_path.write_text(json.dumps(cache) + "\n", encoding="utf-8")
            if self.fail_relations_once:
                self.fail_relations_once = False
                raise RuntimeError("relation provider interrupted")
            return []

        def projection(
            decisions: list[FakeDecision],
            skills: list[Any],
            *,
            cycle_adjudicator: Any,
            cycle_options: CycleProjectionOptions,
            checkpoint_root: Path,
            report_path: Path,
            base_relation_sha256: str,
        ) -> Any:
            self.calls.append("projection")
            self.projection_kwargs.append(
                {
                    "cycle_options": cycle_options,
                    "checkpoint_root": checkpoint_root,
                    "report_path": report_path,
                    "base_relation_sha256": base_relation_sha256,
                }
            )
            return project_relation_decisions_large_scale(
                decisions,
                skills,
                cycle_adjudicator=cycle_adjudicator,
                cycle_options=cycle_options,
                checkpoint_root=checkpoint_root,
                report_path=report_path,
                base_relation_sha256=base_relation_sha256,
            )

        def wiki(config: Any) -> Any:
            self.calls.append("wiki")
            if self.fail_wiki_once:
                self.fail_wiki_once = False
                raise RuntimeError("wiki provider interrupted")
            root = Path(config.workspace)
            (root / "wiki" / "skills" / "cards").mkdir(parents=True, exist_ok=True)
            (root / "wiki" / "skills" / "sources").mkdir(parents=True, exist_ok=True)
            (root / "wiki" / "index.md").write_text("# Fixture Wiki\n", encoding="utf-8")
            return SimpleNamespace(
                pages_written=1,
                health=SimpleNamespace(summary={}),
            )

        return BuildStages(
            extract_contracts=contracts,
            build_bm25=bm25,
            retrieve_candidates=retrieve,
            validate_relations=decisions,
            project_relations=projection,
            build_wiki=wiki,
        )


def _definition() -> GraphDefinition:
    return GraphDefinition(
        graph=GraphKind.G_SR,
        corpus_id="skillrouter-hard@locked",
        included_layers=("registry-base", "skillrouter-gold"),
        excluded_layers=("skillsbench-v1.1-gold",),
        skill_count=3,
    )


def _gsb_definition() -> GraphDefinition:
    return GraphDefinition(
        graph=GraphKind.G_SB,
        corpus_id="skillsbench@1.1",
        included_layers=("registry-base", "skillsbench-v1.1-gold"),
        excluded_layers=("skillrouter-gold",),
        skill_count=3,
    )


def _config(
    miniature_corpus: Path,
    tmp_path: Path,
    *,
    resume: bool = False,
    rebuild: bool = False,
) -> BuildConfig:
    manifests = tmp_path / "manifests"
    if not manifests.exists():
        prepare_corpora(
            miniature_corpus,
            manifests,
            definitions={GraphKind.G_SR: _definition()},
        )
    return BuildConfig(
        graph=GraphKind.G_SR,
        build_id="build-1",
        corpus_root=miniature_corpus,
        manifest_root=manifests / "G_SR",
        graph_root=tmp_path / "graphs",
        work_root=tmp_path / ".work",
        env_file=tmp_path / "unused.env",
        resume=resume,
        rebuild=rebuild,
    )


def _empty_indexed_skill_source(corpus_root: Path, skill_id: str) -> None:
    layer_root = corpus_root / "skill_library"
    index_path = layer_root / "index.jsonl"
    rows = [json.loads(line) for line in index_path.read_text(encoding="utf-8").splitlines()]
    row = next(item for item in rows if item["canonical_id"] == skill_id)
    skill_path = layer_root / row["skill_path"]
    skill_path.write_text("", encoding="utf-8")
    row["body_bytes"] = 0
    row["body_sha256"] = "sha256:" + hashlib.sha256(b"").hexdigest()
    index_path.write_text(
        "".join(json.dumps(item, sort_keys=True) + "\n" for item in rows),
        encoding="utf-8",
    )
    manifest_path = layer_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["index"]["bytes"] = index_path.stat().st_size
    manifest["index"]["sha256"] = "sha256:" + hashlib.sha256(index_path.read_bytes()).hexdigest()
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


class FakeEmbeddingProvider:
    model_id = "openai/bge-m3"
    dimension = 1024

    def __init__(self, tuning: BuildRuntimeTuning) -> None:
        self.batch_size = tuning.embedding_batch_size
        self.concurrency = tuning.embedding_concurrency
        self.timeout = tuning.embedding_timeout_seconds
        self.max_retries = tuning.embedding_max_retries
        self.calls: list[list[str]] = []

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [[1.0, *(0.0 for _ in range(self.dimension - 1))] for _text in texts]


def _dependencies(
    tuning: BuildRuntimeTuning = DEFAULT_RUNTIME_TUNING,
) -> BuildDependencies:
    return BuildDependencies(
        contract_extractor=SimpleNamespace(model_id="openai/responses/gpt-5.6-luna"),
        relation_judge=SimpleNamespace(model_id="openai/responses/gpt-5.6-luna"),
        cycle_adjudicator=SimpleNamespace(
            model_id="openai/responses/gpt-5.6-luna",
            transport_max_retries=tuning.llm_max_retries,
            retry_backoff_seconds=tuning.llm_retry_backoff_seconds,
        ),
        embedding_provider=FakeEmbeddingProvider(tuning),
        contract_job_options=LLMJobOptions(
            concurrency=tuning.contract_llm_concurrency,
            batch_size=None,
            max_retries=tuning.llm_max_retries,
            retry_backoff_seconds=tuning.llm_retry_backoff_seconds,
            rate_limit_per_minute=tuning.llm_rate_limit_per_minute,
            progress_every=tuning.llm_progress_every,
            checkpoint_interval=tuning.llm_checkpoint_interval,
            circuit_breaker_threshold=tuning.llm_circuit_breaker_threshold,
        ),
        relation_job_options=LLMJobOptions(
            concurrency=tuning.relation_llm_concurrency,
            batch_size=None,
            max_retries=tuning.llm_max_retries,
            retry_backoff_seconds=tuning.llm_retry_backoff_seconds,
            rate_limit_per_minute=tuning.llm_rate_limit_per_minute,
            progress_every=tuning.llm_progress_every,
            checkpoint_interval=tuning.llm_checkpoint_interval,
            circuit_breaker_threshold=tuning.llm_circuit_breaker_threshold,
        ),
    )


def _validator(calls: list[str]):
    def validate(workspace: Path, config: BuildConfig, prepared: Any) -> dict[str, object]:
        calls.append("validator")
        assert config.graph is GraphKind.G_SR
        assert len(prepared.nodes) == 3
        assert (workspace / "wiki" / "index.md").is_file()
        return {"validator": "fixture", "ready": True}

    return validate


def test_run_build_executes_all_product_shaped_stages_and_atomically_publishes(
    miniature_corpus: Path, tmp_path: Path
) -> None:
    factory = FakeStagesFactory()
    validation_calls: list[str] = []

    result = run_build(
        _config(miniature_corpus, tmp_path),
        definition=_definition(),
        dependencies=_dependencies(),
        stages=factory.stages(),
        formal_validator=_validator(validation_calls),
    )

    assert result.reused is False
    assert result.workspace == tmp_path / "graphs" / "G_SR"
    assert not (tmp_path / ".work" / "G_SR" / "build-1").exists()
    assert factory.calls == [
        "contracts",
        "bm25",
        "candidates",
        "relations",
        "projection",
        "wiki",
    ]
    assert factory.candidate_top_ks == [8]
    assert factory.candidate_workers == [(64, 64)]
    assert factory.candidate_query_batches == [4096]
    assert factory.relation_limits == [(4, 48_000)]
    assert factory.allowed_orphan_counts == [0]
    assert len(factory.projection_kwargs) == 1
    projection_kwargs = factory.projection_kwargs[0]
    assert projection_kwargs["cycle_options"] == CycleProjectionOptions(
        rate_limit_per_minute=DEFAULT_RUNTIME_TUNING.llm_rate_limit_per_minute,
    )
    assert projection_kwargs["checkpoint_root"] == (
        tmp_path / ".work" / "G_SR" / "build-1" / "cache" / "cycle_projection"
    )
    assert projection_kwargs["report_path"] == (
        tmp_path / ".work" / "G_SR" / "build-1" / "reports" / "cycle_projection.json"
    )
    assert projection_kwargs["base_relation_sha256"] == runner_module.file_sha256(
        result.workspace / "cache" / "relation_decisions.json"
    )
    assert validation_calls == ["validator"]
    status = json.loads((result.workspace / "status.json").read_text(encoding="utf-8"))
    assert status == {"state": "ready", "stage": "complete", "build_id": "build-1"}
    summary = json.loads(
        (result.workspace / "reports" / "build_summary.json").read_text(encoding="utf-8")
    )
    assert summary["skill_count"] == 3
    assert summary["corpus"]["corpus_id"] == "skillrouter-hard@locked"
    assert summary["builder"]["provider_model"] == "openai/responses/gpt-5.6-luna"
    assert summary["embedding"]["model_id"] == "openai/bge-m3"
    assert summary["candidate_checkpoint"] == {
        "algorithm_id": "large-scale-exact-candidates-v1",
        "pair_count": 0,
        "pairs_sha256": summary["candidate_checkpoint"]["pairs_sha256"],
        "reused": False,
    }
    assert summary["candidate_checkpoint"]["pairs_sha256"].startswith("sha256:")
    assert summary["wiki"] == {"pages_written": 1}
    assert "wiki_summary" not in summary
    assert not (result.workspace / "reports" / "artifact_manifest.json").exists()
    resource_usage_path = result.workspace / "reports" / "resource_usage.jsonl"
    resource_usage = [
        json.loads(line) for line in resource_usage_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [(row["stage"], row["event"]) for row in resource_usage] == [
        (stage, event)
        for stage in ("contracts", "indexes", "decisions", "projection", "artifacts", "wiki")
        for event in ("start", "end")
    ]
    assert {row["attempt"] for row in resource_usage} == {1}
    registry = (result.workspace / "graph" / "registry.jsonl").read_text(encoding="utf-8")
    assert "plain body without frontmatter" in registry
    assert '"source"' not in registry
    assert (result.workspace / "runs").stat().st_mode & 0o200
    assert (result.workspace / "runs").stat().st_mode & 0o022 == 0
    assert (result.workspace / "graph" / "graph.json").stat().st_mode & 0o222 == 0
    assert (result.workspace / "graph").stat().st_mode & 0o222 == 0
    assert (result.workspace / "cache").stat().st_mode & 0o222 == 0


def test_failed_build_requires_explicit_resume_and_reuses_committed_cache(
    miniature_corpus: Path, tmp_path: Path
) -> None:
    factory = FakeStagesFactory(fail_contracts_once=True)
    config = _config(miniature_corpus, tmp_path)

    with pytest.raises(RuntimeError, match="provider failed"):
        run_build(
            config,
            definition=_definition(),
            dependencies=_dependencies(),
            stages=factory.stages(),
            formal_validator=_validator([]),
        )
    work = tmp_path / ".work" / "G_SR" / "build-1"
    assert (work / "cache" / "contracts.json").is_file()
    failed = json.loads((work / "build_state.json").read_text(encoding="utf-8"))
    assert failed["state"] == "failed"
    assert "secret-value" not in json.dumps(failed)
    assert "bearer-secret" not in json.dumps(failed)

    with pytest.raises(ResumeError, match="--resume"):
        run_build(
            config,
            definition=_definition(),
            dependencies=_dependencies(),
            stages=factory.stages(),
            formal_validator=_validator([]),
        )

    result = run_build(
        replace(config, resume=True),
        definition=_definition(),
        dependencies=_dependencies(),
        stages=factory.stages(),
        formal_validator=_validator([]),
    )
    assert result.workspace.is_dir()
    assert factory.calls.count("contracts") == 2


def test_resume_reuses_committed_candidates_without_rebuilding_indexes(
    miniature_corpus: Path,
    tmp_path: Path,
) -> None:
    factory = FakeStagesFactory(fail_relations_once=True)
    config = _config(miniature_corpus, tmp_path)

    with pytest.raises(RuntimeError, match="relation provider interrupted"):
        run_build(
            config,
            definition=_definition(),
            dependencies=_dependencies(),
            stages=factory.stages(),
            formal_validator=_validator([]),
        )

    work = config.working_workspace
    assert (work / "cache" / "candidate_pairs.jsonl").is_file()
    assert (work / "cache" / "candidate_pairs.manifest.json").is_file()
    assert factory.calls.count("bm25") == 1
    assert factory.calls.count("candidates") == 1

    result = run_build(
        replace(config, resume=True),
        definition=_definition(),
        dependencies=_dependencies(),
        stages=factory.stages(),
        formal_validator=_validator([]),
    )

    assert result.workspace.is_dir()
    assert factory.calls.count("bm25") == 1
    assert factory.calls.count("candidates") == 1
    assert factory.calls.count("relations") == 2
    assert result.summary["candidate_checkpoint"]["reused"] is True


def test_resume_rejects_missing_candidate_input_before_retrieval(
    miniature_corpus: Path,
    tmp_path: Path,
) -> None:
    factory = FakeStagesFactory(fail_relations_once=True)
    config = _config(miniature_corpus, tmp_path)
    with pytest.raises(RuntimeError, match="relation provider interrupted"):
        run_build(
            config,
            definition=_definition(),
            dependencies=_dependencies(),
            stages=factory.stages(),
            formal_validator=_validator([]),
        )
    (config.working_workspace / "graph" / "bm25.sqlite").unlink()

    with pytest.raises(CandidateCheckpointError, match="input artifact is missing"):
        run_build(
            replace(config, resume=True),
            definition=_definition(),
            dependencies=_dependencies(),
            stages=factory.stages(),
            formal_validator=_validator([]),
        )

    assert factory.calls.count("bm25") == 1
    assert factory.calls.count("candidates") == 1


def test_resume_discards_unpublished_embedding_staging(
    miniature_corpus: Path,
    tmp_path: Path,
) -> None:
    factory = FakeStagesFactory(fail_contracts_once=True)
    config = _config(miniature_corpus, tmp_path)
    with pytest.raises(RuntimeError, match="provider failed"):
        run_build(
            config,
            definition=_definition(),
            dependencies=_dependencies(),
            stages=factory.stages(),
            formal_validator=_validator([]),
        )

    graph = config.working_workspace / "graph"
    metadata_temp = graph / "embeddings.json.tmp"
    matrix_temp = graph / "embeddings.npy.tmp"
    metadata_temp.write_text("stale metadata\n", encoding="utf-8")
    matrix_temp.write_bytes(b"stale matrix")

    result = run_build(
        replace(config, resume=True),
        definition=_definition(),
        dependencies=_dependencies(),
        stages=factory.stages(),
        formal_validator=_validator([]),
    )

    assert result.workspace.is_dir()
    assert not metadata_temp.exists()
    assert not matrix_temp.exists()


def test_resume_revalidates_and_publishes_ready_work_without_rerunning_stages(
    miniature_corpus: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory = FakeStagesFactory()
    config = _config(miniature_corpus, tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(
            runner_module,
            "_publish_workspace",
            lambda *_args: (_ for _ in ()).throw(KeyboardInterrupt()),
        )
        with pytest.raises(KeyboardInterrupt):
            run_build(
                config,
                definition=_definition(),
                dependencies=_dependencies(),
                stages=factory.stages(),
                formal_validator=_validator([]),
            )

    work = config.working_workspace
    assert json.loads((work / "build_state.json").read_text(encoding="utf-8")) == {
        "state": "ready",
        "stage": "complete",
        "build_id": config.build_id,
    }
    completed_calls = list(factory.calls)

    result = run_build(
        replace(config, resume=True),
        definition=_definition(),
        dependencies=_dependencies(),
        stages=factory.stages(),
        formal_validator=_validator([]),
    )

    assert result.workspace == config.final_workspace
    assert result.workspace.is_dir()
    assert not work.exists()
    assert factory.calls == completed_calls


def test_resume_rejects_invalid_ready_work_without_publication(
    miniature_corpus: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory = FakeStagesFactory()
    config = _config(miniature_corpus, tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(
            runner_module,
            "_publish_workspace",
            lambda *_args: (_ for _ in ()).throw(KeyboardInterrupt()),
        )
        with pytest.raises(KeyboardInterrupt):
            run_build(
                config,
                definition=_definition(),
                dependencies=_dependencies(),
                stages=factory.stages(),
                formal_validator=_validator([]),
            )

    work = config.working_workspace
    summary_path = work / "reports" / "build_summary.json"
    summary_path.chmod(0o644)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["skill_count"] = 0
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    completed_calls = list(factory.calls)

    with pytest.raises(ValueError, match="summary identity"):
        run_build(
            replace(config, resume=True),
            definition=_definition(),
            dependencies=_dependencies(),
            stages=factory.stages(),
            formal_validator=_validator([]),
        )

    assert not config.final_workspace.exists()
    failed = json.loads((work / "build_state.json").read_text(encoding="utf-8"))
    assert failed["state"] == "failed"
    assert factory.calls == completed_calls


def test_rebuild_discards_existing_candidate_and_work_before_starting_fresh(
    miniature_corpus: Path, tmp_path: Path
) -> None:
    first_factory = FakeStagesFactory()
    config = _config(miniature_corpus, tmp_path)
    first = run_build(
        config,
        definition=_definition(),
        dependencies=_dependencies(),
        stages=first_factory.stages(),
        formal_validator=_validator([]),
    )
    stale_marker = first.workspace / "stale.txt"
    first.workspace.chmod(first.workspace.stat().st_mode | 0o700)
    stale_marker.write_text("old candidate\n", encoding="utf-8")
    failed_work = config.working_workspace
    failed_work.mkdir(parents=True)
    (failed_work / "stale.txt").write_text("old work\n", encoding="utf-8")

    second_factory = FakeStagesFactory()
    rebuilt = run_build(
        replace(config, rebuild=True),
        definition=_definition(),
        dependencies=_dependencies(),
        stages=second_factory.stages(),
        formal_validator=_validator([]),
    )

    assert rebuilt.reused is False
    assert not (rebuilt.workspace / "stale.txt").exists()
    assert not failed_work.exists()
    assert second_factory.calls == [
        "contracts",
        "bm25",
        "candidates",
        "relations",
        "projection",
        "wiki",
    ]


def test_build_config_rejects_resume_with_rebuild(miniature_corpus: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        _config(miniature_corpus, tmp_path, resume=True, rebuild=True)


def test_gsb_orphan_allowlist_comes_from_frozen_parent_snapshot(tmp_path: Path) -> None:
    snapshot = tmp_path / "snapshot"
    relation_cache = snapshot / "cache" / "relation_decisions.json"
    relation_cache.parent.mkdir(parents=True)
    relation_cache.write_text(
        json.dumps({"seed-a": {"relation": "none"}, "seed-b": {"relation": "none"}}) + "\n",
        encoding="utf-8",
    )
    config = BuildConfig(
        graph=GraphKind.G_SB,
        build_id="gsb-build",
        corpus_root=tmp_path / "corpus",
        manifest_root=tmp_path / "manifest",
        graph_root=tmp_path / "graphs",
        work_root=tmp_path / "work",
        env_file=tmp_path / "unused.env",
        cache_snapshot=snapshot,
        parent_build_id="gsr-build",
    )

    assert runner_module._allowed_relation_cache_orphans(config) == {"seed-a", "seed-b"}


def test_rebuild_rejects_a_symlinked_candidate_workspace(
    miniature_corpus: Path, tmp_path: Path
) -> None:
    config = _config(miniature_corpus, tmp_path, rebuild=True)
    real_candidate = tmp_path / "outside"
    real_candidate.mkdir()
    config.final_workspace.parent.mkdir(parents=True)
    config.final_workspace.symlink_to(real_candidate, target_is_directory=True)

    with pytest.raises(ResumeError, match=r"candidate.*symlink"):
        run_build(
            config,
            definition=_definition(),
            dependencies=_dependencies(),
            stages=FakeStagesFactory().stages(),
            formal_validator=_validator([]),
        )

    assert real_candidate.is_dir()


def test_resume_rejects_legacy_embedding_json(miniature_corpus: Path, tmp_path: Path) -> None:
    factory = FakeStagesFactory(fail_contracts_once=True)
    config = _config(miniature_corpus, tmp_path)
    with pytest.raises(RuntimeError, match="provider failed"):
        run_build(
            config,
            definition=_definition(),
            dependencies=_dependencies(),
            stages=factory.stages(),
            formal_validator=_validator([]),
        )
    embedding_path = config.working_workspace / "graph" / "embeddings.json"
    embedding_path.parent.mkdir(parents=True, exist_ok=True)
    embedding_path.write_text(
        json.dumps(
            {
                "model_id": FORMAL_BUILD_PROTOCOL.embedding_model,
                "dimension": FORMAL_BUILD_PROTOCOL.embedding_dimension,
                "records": [],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ResumeError, match="binary embedding"):
        run_build(
            replace(config, resume=True),
            definition=_definition(),
            dependencies=_dependencies(),
            stages=factory.stages(),
            formal_validator=_validator([]),
        )


@pytest.mark.parametrize(
    "interruption",
    [
        "before-store-update",
        "after-store-update",
        "between-store-renames",
        "during-matrix-restore",
        "modified-full-store",
        "modified-staging-during-resume",
        "after-backup-cleanup",
        "journal-staging-only",
        "scale-report-staging-only",
    ],
)
def test_resume_repairs_route_only_embeddings_without_recomputing_candidates(
    miniature_corpus: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    interruption: str,
) -> None:
    empty_skill_id = "skill:base-alpha-1111111111111111"
    _empty_indexed_skill_source(miniature_corpus, empty_skill_id)
    factory = FakeStagesFactory(
        fail_wiki_once=True,
        legacy_semantic_embeddings=True,
    )
    dependencies = _dependencies()
    config = _config(miniature_corpus, tmp_path)

    with pytest.raises(RuntimeError, match="wiki provider interrupted"):
        run_build(
            config,
            definition=_definition(),
            dependencies=dependencies,
            stages=factory.stages(),
            formal_validator=_validator([]),
        )

    candidate_path = config.working_workspace / "cache" / "candidate_pairs.jsonl"
    relation_cache_path = config.working_workspace / "cache" / "relation_decisions.json"
    cycle_state_path = config.working_workspace / "cache" / "cycle_projection" / "state.json"
    candidate_sha256 = file_sha256(candidate_path)
    relation_cache = json.loads(relation_cache_path.read_text(encoding="utf-8"))
    cycle_state = json.loads(cycle_state_path.read_text(encoding="utf-8"))

    if interruption == "journal-staging-only":
        matrix_path = config.working_workspace / "graph" / "embeddings.npy"
        backup_path = (
            config.working_workspace / "cache" / runner_module._ROUTE_ONLY_EMBEDDING_MATRIX_BACKUP
        )
        backup_path.hardlink_to(matrix_path)
        (
            config.working_workspace
            / "cache"
            / f"{runner_module._ROUTE_ONLY_EMBEDDING_JOURNAL}.tmp"
        ).write_text("{", encoding="utf-8")

    if interruption not in {
        "before-store-update",
        "modified-staging-during-resume",
        "journal-staging-only",
    }:
        skills = runner_module.load_skill_nodes(
            config.corpus_root,
            config.manifest_root,
            definition=_definition(),
        )
        contracts = {
            skill.id: (
                SkillContract.from_extraction(
                    skill,
                    {
                        "capability": f"Use {skill.name}.",
                        "when_to_use": skill.description or f"Use {skill.name}.",
                        "requires": [],
                        "produces": [],
                        "tools": [],
                        "evidence": [{"line": 1}],
                    },
                )
                if skill.raw_text.strip()
                else SkillContract.from_empty_source(skill)
            )
            for skill in skills
        }
        identity = runner_module._candidate_checkpoint_identity(
            config.working_workspace,
            contracts,
        )
        assert identity is not None
        journal_path = runner_module._prepare_route_only_embedding_journal(
            config.working_workspace / "cache",
            identity=identity,
            route_only_skill_ids=frozenset({empty_skill_id}),
            matrix_path=config.working_workspace / "graph" / "embeddings.npy",
        )

        def record_replacement(
            metadata_path: Path,
            matrix_path: Path,
        ) -> None:
            runner_module._record_route_only_embedding_replacement(
                journal_path,
                current_identity=identity,
                route_only_skill_ids=frozenset({empty_skill_id}),
                metadata_path=metadata_path,
                matrix_path=matrix_path,
            )

        if interruption in {
            "after-store-update",
            "modified-full-store",
            "after-backup-cleanup",
            "scale-report-staging-only",
        }:
            store, cache_hits, embedded_count, route_only_skill_ids = (
                runner_module.repair_route_only_embedding_extension_large_scale(
                    contracts,
                    skills,
                    provider=dependencies.embedding_provider,
                    store_path=config.working_workspace / "graph" / "embeddings.json",
                    scale_report_path=(
                        config.working_workspace / "reports" / "candidate_scale.json"
                    ),
                    before_publish=record_replacement,
                )
            )
            if interruption == "after-backup-cleanup":
                retrieval = load_candidate_checkpoint(
                    config.working_workspace / "cache",
                    identity=identity,
                )
                assert retrieval is not None
                replacement_identity = runner_module._candidate_checkpoint_identity(
                    config.working_workspace,
                    contracts,
                )
                assert replacement_identity is not None
                repaired = replace(
                    retrieval,
                    metrics={
                        **dict(retrieval.metrics),
                        "embedded_record_count": len(store.rows),
                        "cache_hit_count": cache_hits,
                        "new_embedding_count": embedded_count,
                        "empty_source_contract_count": len(route_only_skill_ids),
                    },
                )
                runner_module.rebind_route_only_embedding_extension(
                    config.working_workspace / "cache",
                    current_identity=identity,
                    replacement_identity=replacement_identity,
                    retrieval=repaired,
                    added_skill_ids=route_only_skill_ids,
                )
                (
                    config.working_workspace
                    / "cache"
                    / runner_module._ROUTE_ONLY_EMBEDDING_MATRIX_BACKUP
                ).unlink()
            if interruption == "modified-full-store":
                matrix_path = config.working_workspace / "graph" / "embeddings.npy"
                matrix = np.load(matrix_path, mmap_mode="r+")
                matrix[0, 0] = 0.5
                matrix.flush()
                del matrix
            if interruption == "scale-report-staging-only":
                (config.working_workspace / "reports" / "candidate_scale.json.tmp").write_text(
                    "{", encoding="utf-8"
                )
        else:
            staged_store = tmp_path / "staged" / "embeddings.json"
            staged_store.parent.mkdir()
            write_binary_embedding_store(
                staged_store,
                model_id=dependencies.embedding_provider.model_id,
                dimension=dependencies.embedding_provider.dimension,
                records=[
                    EmbeddingRecord(
                        key=f"skill:{skill.id}",
                        skill_id=skill.id,
                        kind="skill",
                        field_name="",
                        text_hash=hash_text(contract_skill_text(skill, contracts[skill.id])),
                        vector=(1.0, *(0.0 for _ in range(1023))),
                    )
                    for skill in sorted(skills, key=lambda item: item.id)
                ],
            )
            record_replacement(
                staged_store,
                staged_store.with_suffix(".npy"),
            )
            staged_store.with_suffix(".npy").replace(
                config.working_workspace / "graph" / "embeddings.npy"
            )
            if interruption == "during-matrix-restore":
                restore_path = (
                    config.working_workspace / "graph" / "embeddings.npy.route-only-restore.tmp"
                )
                restore_path.hardlink_to(
                    config.working_workspace
                    / "cache"
                    / runner_module._ROUTE_ONLY_EMBEDDING_MATRIX_BACKUP
                )

    if interruption == "modified-staging-during-resume":
        record_replacement = runner_module._record_route_only_embedding_replacement

        def record_then_modify_staging(
            journal_path: Path,
            *,
            current_identity: Any,
            route_only_skill_ids: frozenset[str],
            metadata_path: Path,
            matrix_path: Path,
        ) -> None:
            record_replacement(
                journal_path,
                current_identity=current_identity,
                route_only_skill_ids=route_only_skill_ids,
                metadata_path=metadata_path,
                matrix_path=matrix_path,
            )
            matrix = np.load(matrix_path, mmap_mode="r+")
            matrix[0, 0] = 0.5
            matrix.flush()
            del matrix

        monkeypatch.setattr(
            runner_module,
            "_record_route_only_embedding_replacement",
            record_then_modify_staging,
        )

    if interruption in {
        "modified-full-store",
        "modified-staging-during-resume",
    }:
        with pytest.raises(
            CandidateCheckpointError,
            match="replacement artifacts",
        ):
            run_build(
                replace(config, resume=True),
                definition=_definition(),
                dependencies=dependencies,
                stages=factory.stages(),
                formal_validator=_validator([]),
            )
        assert file_sha256(candidate_path) == candidate_sha256
        assert json.loads(relation_cache_path.read_text(encoding="utf-8")) == relation_cache
        assert json.loads(cycle_state_path.read_text(encoding="utf-8")) == cycle_state
        return

    result = run_build(
        replace(config, resume=True),
        definition=_definition(),
        dependencies=dependencies,
        stages=factory.stages(),
        formal_validator=_validator([]),
    )

    provider = dependencies.embedding_provider
    assert isinstance(provider, FakeEmbeddingProvider)
    assert sum(len(batch) for batch in provider.calls) == 1
    assert factory.calls.count("bm25") == 1
    assert factory.calls.count("candidates") == 1
    assert file_sha256(result.workspace / "cache" / candidate_path.name) == candidate_sha256
    assert (
        json.loads(
            (result.workspace / "cache" / relation_cache_path.name).read_text(encoding="utf-8")
        )
        == relation_cache
    )
    assert (
        json.loads(
            (result.workspace / "cache" / "cycle_projection" / cycle_state_path.name).read_text(
                encoding="utf-8"
            )
        )
        == cycle_state
    )
    store = load_binary_embedding_store(result.workspace / "graph" / "embeddings.json")
    assert {row.skill_id for row in store.rows if row.kind == "skill"} == {
        "skill:base-alpha-1111111111111111",
        "skill:base-beta-2222222222222222",
        "skill:legacy-gold-3333333333333333",
    }
    summary = json.loads(
        (result.workspace / "reports" / "build_summary.json").read_text(encoding="utf-8")
    )
    assert summary["embedding"]["embedded_record_count"] == 3
    assert summary["embedding"]["cache_hit_count"] == (
        3 if interruption in {"after-store-update", "scale-report-staging-only"} else 2
    )
    assert summary["embedding"]["new_embedding_count"] == (
        0 if interruption in {"after-store-update", "scale-report-staging-only"} else 1
    )
    assert not (result.workspace / "cache" / runner_module._ROUTE_ONLY_EMBEDDING_JOURNAL).exists()
    assert not (
        result.workspace / "cache" / runner_module._ROUTE_ONLY_EMBEDDING_MATRIX_BACKUP
    ).exists()
    contracts = {
        payload["skill_id"]: SkillContract.from_dict(payload)
        for payload in (
            json.loads(line)
            for line in (result.workspace / "graph" / "contracts.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        )
    }
    identity = runner_module._candidate_checkpoint_identity(result.workspace, contracts)
    assert identity is not None
    assert load_candidate_checkpoint(result.workspace / "cache", identity=identity) is not None


def test_resume_allows_runtime_tuning_changes_and_preserves_attempt_history(
    miniature_corpus: Path, tmp_path: Path
) -> None:
    factory = FakeStagesFactory(fail_contracts_once=True)
    config = _config(miniature_corpus, tmp_path)
    first_tuning = DEFAULT_RUNTIME_TUNING
    resumed_tuning = replace(
        DEFAULT_RUNTIME_TUNING,
        embedding_batch_size=32,
        embedding_concurrency=2,
        relation_llm_concurrency=3,
        llm_rate_limit_per_minute=180.0,
    )

    with pytest.raises(RuntimeError, match="provider failed"):
        run_build(
            config,
            definition=_definition(),
            dependencies=_dependencies(first_tuning),
            stages=factory.stages(),
            formal_validator=_validator([]),
            runtime_tuning=first_tuning,
        )

    request = json.loads(
        (config.working_workspace / "build_request.json").read_text(encoding="utf-8")
    )
    assert request["protocol"] == FORMAL_BUILD_PROTOCOL.to_dict()
    assert "runtime_tuning" not in request

    result = run_build(
        replace(config, resume=True),
        definition=_definition(),
        dependencies=_dependencies(resumed_tuning),
        stages=factory.stages(),
        formal_validator=_validator([]),
        runtime_tuning=resumed_tuning,
    )

    attempts = [
        json.loads(line)
        for line in (result.workspace / "reports" / "runtime_attempts.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert attempts == [
        {
            "schema_version": 2,
            "attempt": 1,
            "resume": False,
            "runtime_tuning": first_tuning.to_dict(),
            "cycle_projection": {
                "strategy_version": "scc-edge-disjoint-v1",
                "checkpoint_schema_version": 1,
            },
        },
        {
            "schema_version": 2,
            "attempt": 2,
            "resume": True,
            "runtime_tuning": resumed_tuning.to_dict(),
            "cycle_projection": {
                "strategy_version": "scc-edge-disjoint-v1",
                "checkpoint_schema_version": 1,
            },
        },
    ]
    assert result.summary["runtime_tuning"] == resumed_tuning.to_dict()
    assert result.summary["runtime_attempts"] == {
        "count": 2,
        "path": "reports/runtime_attempts.jsonl",
    }
    resource_attempts = {
        json.loads(line)["attempt"]
        for line in (result.workspace / "reports" / "resource_usage.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    }
    assert resource_attempts == {1, 2}


def test_ready_build_is_validated_and_reused_without_calling_stages(
    miniature_corpus: Path, tmp_path: Path
) -> None:
    factory = FakeStagesFactory()
    config = _config(miniature_corpus, tmp_path)
    first = run_build(
        config,
        definition=_definition(),
        dependencies=_dependencies(),
        stages=factory.stages(),
        formal_validator=_validator([]),
    )
    first_calls = list(factory.calls)

    second = run_build(
        config,
        definition=_definition(),
        dependencies=_dependencies(),
        stages=factory.stages(),
        formal_validator=_validator([]),
    )

    assert second.reused is True
    assert second.workspace == first.workspace
    assert factory.calls == first_calls


def test_validator_failure_never_publishes_final_workspace(
    miniature_corpus: Path, tmp_path: Path
) -> None:
    def reject(_workspace: Path, _config: BuildConfig, _prepared: Any) -> object:
        raise ValueError("provenance rejected")

    with pytest.raises(ValueError, match="provenance rejected"):
        run_build(
            _config(miniature_corpus, tmp_path),
            definition=_definition(),
            dependencies=_dependencies(),
            stages=FakeStagesFactory().stages(),
            formal_validator=reject,
        )

    assert not (tmp_path / "graphs" / "G_SR").exists()
    work = tmp_path / ".work" / "G_SR" / "build-1"
    assert json.loads((work / "build_state.json").read_text(encoding="utf-8"))["state"] == "failed"


@pytest.mark.parametrize("rejected_stage", ["contracts", "wiki"])
def test_resource_rejection_records_the_current_stage_without_publication(
    miniature_corpus: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rejected_stage: str,
) -> None:
    class RejectingResourceRecorder:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def stage_start(self, stage: str) -> None:
            if stage == rejected_stage:
                raise RuntimeError(f"resource gate rejected {stage}")

        def stage_end(self, _stage: str, *, wall_time_seconds: float) -> None:
            assert wall_time_seconds >= 0

    monkeypatch.setattr(runner_module, "ResourceUsageRecorder", RejectingResourceRecorder)
    config = _config(miniature_corpus, tmp_path)

    with pytest.raises(RuntimeError, match=f"rejected {rejected_stage}"):
        run_build(
            config,
            definition=_definition(),
            dependencies=_dependencies(),
            stages=FakeStagesFactory().stages(),
            formal_validator=_validator([]),
        )

    assert not config.final_workspace.exists()
    failure = json.loads(
        (config.working_workspace / "build_state.json").read_text(encoding="utf-8")
    )
    assert failure["state"] == "failed"
    assert failure["failed_stage"] == rejected_stage


def test_default_stage_table_points_to_current_skillfabric_stage_functions() -> None:
    assert DEFAULT_STAGES.extract_contracts is extract_skill_contracts_large_scale
    assert DEFAULT_STAGES.build_bm25 is build_bm25_index
    assert DEFAULT_STAGES.retrieve_candidates is retrieve_candidate_pairs_large_scale
    assert DEFAULT_STAGES.validate_relations is validate_candidate_pairs_batched
    assert DEFAULT_STAGES.project_relations is project_relation_decisions_large_scale
    assert DEFAULT_STAGES.build_wiki is build_wiki_large_scale


def test_ready_build_ignores_nonessential_artifact_changes(
    miniature_corpus: Path,
    tmp_path: Path,
) -> None:
    factory = FakeStagesFactory()
    config = _config(miniature_corpus, tmp_path)
    result = run_build(
        config,
        definition=_definition(),
        dependencies=_dependencies(),
        stages=factory.stages(),
        formal_validator=_validator([]),
    )
    result.workspace.chmod(0o755)
    note = result.workspace / "operator-note.txt"
    note.write_text("current workspace annotation\n", encoding="utf-8")

    reused = run_build(
        config,
        definition=_definition(),
        dependencies=_dependencies(),
        stages=factory.stages(),
        formal_validator=_validator([]),
    )

    assert reused.reused is True
    assert note.read_text(encoding="utf-8") == "current workspace annotation\n"


def test_ready_build_rejects_missing_required_graph_artifact(
    miniature_corpus: Path, tmp_path: Path
) -> None:
    factory = FakeStagesFactory()
    config = _config(miniature_corpus, tmp_path)
    result = run_build(
        config,
        definition=_definition(),
        dependencies=_dependencies(),
        stages=factory.stages(),
        formal_validator=_validator([]),
    )
    graph = result.workspace / "graph"
    graph.chmod(0o755)
    registry = graph / "registry.jsonl"
    registry.chmod(0o644)
    registry.unlink()

    with pytest.raises(ValueError, match="required graph file"):
        run_build(
            config,
            definition=_definition(),
            dependencies=_dependencies(),
            stages=factory.stages(),
            formal_validator=_validator([]),
        )


def test_resume_rejects_live_build_lock(miniature_corpus: Path, tmp_path: Path) -> None:
    factory = FakeStagesFactory(fail_contracts_once=True)
    config = _config(miniature_corpus, tmp_path)
    with pytest.raises(RuntimeError):
        run_build(
            config,
            definition=_definition(),
            dependencies=_dependencies(),
            stages=factory.stages(),
            formal_validator=_validator([]),
        )
    work = config.working_workspace
    (work / "build.lock").write_text(str(os.getpid()), encoding="utf-8")

    with pytest.raises(RuntimeError, match="build lock already exists"):
        run_build(
            replace(config, resume=True),
            definition=_definition(),
            dependencies=_dependencies(),
            stages=factory.stages(),
            formal_validator=_validator([]),
        )


def test_validate_published_workspace_is_read_only_and_does_not_need_cache_inputs(
    miniature_corpus: Path, tmp_path: Path
) -> None:
    config = _config(miniature_corpus, tmp_path)
    result = run_build(
        config,
        definition=_definition(),
        dependencies=_dependencies(),
        stages=FakeStagesFactory().stages(),
        formal_validator=_validator([]),
    )
    before = {
        path.relative_to(result.workspace).as_posix(): (
            path.stat().st_mtime_ns,
            path.stat().st_size,
        )
        for path in result.workspace.rglob("*")
        if path.is_file()
    }

    report = validate_published_workspace(
        result.workspace,
        graph=GraphKind.G_SR,
        build_id="build-1",
        corpus_root=miniature_corpus,
        manifest_root=config.manifest_root,
        definition=_definition(),
        formal_validator=_validator([]),
    )

    after = {
        path.relative_to(result.workspace).as_posix(): (
            path.stat().st_mtime_ns,
            path.stat().st_size,
        )
        for path in result.workspace.rglob("*")
        if path.is_file()
    }
    assert report["generic"]["node_count"] == 3
    assert before == after


def test_gsb_build_rejects_snapshot_from_a_different_gsr_corpus(
    miniature_corpus: Path, tmp_path: Path
) -> None:
    manifests = tmp_path / "manifests"
    prepare_corpora(
        miniature_corpus,
        manifests,
        definitions={GraphKind.G_SR: _definition(), GraphKind.G_SB: _gsb_definition()},
    )
    gsr_config = BuildConfig(
        graph=GraphKind.G_SR,
        build_id="gsr-1",
        corpus_root=miniature_corpus,
        manifest_root=manifests / "G_SR",
        graph_root=tmp_path / "graphs",
        work_root=tmp_path / ".work",
        env_file=tmp_path / "unused.env",
    )
    gsr = run_build(
        gsr_config,
        definition=_definition(),
        dependencies=_dependencies(),
        stages=FakeStagesFactory().stages(),
        formal_validator=lambda *_args: {"ready": True},
    )
    snapshot_root = tmp_path / "snapshot"
    create_cache_snapshot(
        gsr.workspace,
        snapshot_root,
        source_graph=GraphKind.G_SR,
        expected_build_id="gsr-1",
        protocol=FORMAL_BUILD_PROTOCOL,
    )
    snapshot_manifest = snapshot_root / "cache_snapshot.json"
    payload = json.loads(snapshot_manifest.read_text(encoding="utf-8"))
    payload["source"]["corpus_manifest_sha256"] = "sha256:" + "0" * 64
    snapshot_manifest.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    gsb_config = BuildConfig(
        graph=GraphKind.G_SB,
        build_id="gsb-1",
        corpus_root=miniature_corpus,
        manifest_root=manifests / "G_SB",
        graph_root=tmp_path / "graphs",
        work_root=tmp_path / ".work",
        env_file=tmp_path / "unused.env",
        cache_snapshot=snapshot_root,
        parent_build_id="gsr-1",
    )

    with pytest.raises(ResumeError, match="source corpus"):
        run_build(
            gsb_config,
            definition=_gsb_definition(),
            dependencies=_dependencies(),
            stages=FakeStagesFactory().stages(),
            formal_validator=lambda *_args: {"ready": True},
            parent_definition=_definition(),
        )


def test_dependency_protocol_failure_records_failed_initialization(
    miniature_corpus: Path, tmp_path: Path
) -> None:
    config = _config(miniature_corpus, tmp_path)
    dependencies = replace(
        _dependencies(),
        contract_extractor=SimpleNamespace(model_id="wrong-model"),
    )

    with pytest.raises(ValueError, match="formal protocol"):
        run_build(
            config,
            definition=_definition(),
            dependencies=dependencies,
            stages=FakeStagesFactory().stages(),
            formal_validator=_validator([]),
        )

    state = json.loads((config.working_workspace / "build_state.json").read_text(encoding="utf-8"))
    assert state["state"] == "failed"
    assert state["failed_stage"] == "initialization"


@pytest.mark.parametrize("mutation", ["missing", "drift"])
def test_gsb_resume_rejects_missing_or_drifted_seeded_cache_file(
    miniature_corpus: Path, tmp_path: Path, mutation: str
) -> None:
    manifests = tmp_path / "manifests"
    prepare_corpora(
        miniature_corpus,
        manifests,
        definitions={GraphKind.G_SR: _definition(), GraphKind.G_SB: _gsb_definition()},
    )
    gsr_config = BuildConfig(
        graph=GraphKind.G_SR,
        build_id="gsr-1",
        corpus_root=miniature_corpus,
        manifest_root=manifests / "G_SR",
        graph_root=tmp_path / "graphs",
        work_root=tmp_path / ".work",
        env_file=tmp_path / "unused.env",
    )
    gsr = run_build(
        gsr_config,
        definition=_definition(),
        dependencies=_dependencies(),
        stages=FakeStagesFactory().stages(),
        formal_validator=lambda *_args: {"ready": True},
    )
    snapshot_root = tmp_path / "snapshot"
    create_cache_snapshot(
        gsr.workspace,
        snapshot_root,
        source_graph=GraphKind.G_SR,
        expected_build_id="gsr-1",
        protocol=FORMAL_BUILD_PROTOCOL,
    )
    gsb_config = BuildConfig(
        graph=GraphKind.G_SB,
        build_id="gsb-1",
        corpus_root=miniature_corpus,
        manifest_root=manifests / "G_SB",
        graph_root=tmp_path / "graphs",
        work_root=tmp_path / ".work",
        env_file=tmp_path / "unused.env",
        cache_snapshot=snapshot_root,
        parent_build_id="gsr-1",
    )
    factory = FakeStagesFactory(fail_contracts_once=True)
    with pytest.raises(RuntimeError, match="provider failed"):
        run_build(
            gsb_config,
            definition=_gsb_definition(),
            dependencies=_dependencies(),
            stages=factory.stages(),
            formal_validator=lambda *_args: {"ready": True},
            parent_definition=_definition(),
        )
    contracts_path = gsb_config.working_workspace / "cache" / "contracts.json"
    if mutation == "missing":
        contracts_path.unlink()
    else:
        contracts = json.loads(contracts_path.read_text(encoding="utf-8"))
        contracts["fixture"] = {"accepted": False}
        contracts_path.write_text(json.dumps(contracts) + "\n", encoding="utf-8")

    with pytest.raises(ResumeError, match="seeded cache"):
        run_build(
            replace(gsb_config, resume=True),
            definition=_gsb_definition(),
            dependencies=_dependencies(),
            stages=factory.stages(),
            formal_validator=lambda *_args: {"ready": True},
            parent_definition=_definition(),
        )


def test_production_dependencies_ignore_noncredential_env_protocol_overrides(
    miniature_corpus: Path, tmp_path: Path
) -> None:
    config = _config(miniature_corpus, tmp_path)
    config.env_file.write_text(
        "\n".join(
            (
                "API_KEY=fixture-key",
                "EMBEDDING_BATCH_SIZE=99",
                "EMBEDDING_CONCURRENCY=9",
                "EMBEDDING_TIMEOUT=999",
                "EMBEDDING_MAX_RETRIES=3",
                "SKILLFABRIC_LLM_CONCURRENCY=9",
                "SKILLFABRIC_LLM_MAX_RETRIES=7",
                "SKILLFABRIC_LLM_CHECKPOINT_INTERVAL=7",
                "SKILLFABRIC_LLM_CIRCUIT_BREAKER_THRESHOLD=3",
            )
        )
        + "\n",
        encoding="utf-8",
    )
    factory = FakeStagesFactory()

    result = run_build(
        config,
        definition=_definition(),
        stages=factory.stages(),
        formal_validator=_validator([]),
    )

    assert result.summary["embedding"] == {
        "model_id": "openai/bge-m3",
        "dimension": 1024,
        "batch_size": 64,
        "concurrency": 16,
        "timeout_seconds": 60.0,
        "max_retries": 8,
        "embedded_record_count": 3,
        "new_embedding_count": 3,
        "cache_hit_count": 0,
        "candidate_pair_count": 0,
        "empty_source_contract_count": 0,
    }
    assert result.summary["llm_reliability"] == {
        "timeout_seconds": 300.0,
        "contract": {
            "concurrency": 96,
            "pending_queue_size": 384,
        },
        "relation": {
            "concurrency": 64,
            "pending_queue_size": 256,
            "max_pairs_per_request": 4,
            "max_prompt_tokens": 48_000,
        },
        "transport": {
            "max_retries": 8,
            "retry_backoff_seconds": 8.0,
            "rate_limit_per_minute": 180.0,
            "progress_every": 100,
            "checkpoint_interval": 100,
            "circuit_breaker_threshold": 10,
        },
    }

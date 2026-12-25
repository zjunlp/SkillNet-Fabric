from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from skillfabric_experiments.graph_build.cli import (
    CliDependencies,
    build_parser,
    default_dependencies,
    main,
)
from skillfabric_experiments.graph_build.models import (
    FORMAL_GRAPH_DEFINITIONS,
    BuildRuntimeTuning,
    GraphDefinition,
    GraphKind,
)


def _json_output(capsys: pytest.CaptureFixture[str]) -> tuple[Any, Any]:
    captured = capsys.readouterr()
    stdout = json.loads(captured.out) if captured.out else None
    stderr = json.loads(captured.err) if captured.err else None
    return stdout, stderr


def test_cli_exposes_current_graph_commands() -> None:
    parser = build_parser()
    subparsers = next(action for action in parser._actions if action.dest == "command")
    assert set(subparsers.choices) == {
        "prepare-corpora",
        "validate-corpus",
        "build",
        "reproduce",
        "snapshot-cache",
        "validate-workspace",
        "validate-resources",
        "quality-replay",
        "blind-review",
        "build-agentskillos",
    }


def test_reproduce_resolves_profile_and_forwards_configured_protocol(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    captured: dict[str, Any] = {}

    def prepare(_corpus: Path, output: Path) -> dict[GraphKind, Any]:
        output.mkdir(parents=True)
        captured["prepared"] = output
        return {}

    def build(config: Any, **kwargs: Any) -> Any:
        captured["config"] = config
        captured.update(kwargs)
        return SimpleNamespace(
            workspace=config.final_workspace,
            build_id=config.build_id,
            graph=config.graph,
            reused=False,
            summary={
                "skill_count": 79_141,
                "runtime_tuning": kwargs["runtime_tuning"].to_dict(),
            },
        )

    def snapshot(
        source: Path,
        output: Path,
        *,
        expected_build_id: str,
        protocol: Any,
    ) -> Any:
        captured["snapshot"] = (source, output, expected_build_id, protocol)
        return SimpleNamespace(
            reused=False,
            snapshot=SimpleNamespace(
                source_build_id=expected_build_id,
                snapshot_sha256="sha256:" + "a" * 64,
                files=(),
            ),
        )

    dependencies = replace(
        default_dependencies(),
        prepare_corpora=prepare,
        run_build=build,
        ensure_cache_snapshot=snapshot,
    )
    code = main(
        [
            "reproduce",
            "--profile",
            "graph_build/gsr",
            "--build-id",
            "gsr-current",
            "--set",
            'builder.model="custom-builder"',
            "--set",
            "runtime.relation_llm_concurrency=7",
            "--set",
            f'paths.manifest_root="{tmp_path / "manifests"}"',
            "--set",
            f'paths.graph_root="{tmp_path / "graphs"}"',
            "--set",
            f'paths.work_root="{tmp_path / ".work"}"',
            "--set",
            f'paths.snapshot_root="{tmp_path / "snapshots"}"',
        ],
        dependencies=dependencies,
    )

    stdout, stderr = _json_output(capsys)
    assert code == 0
    assert stderr is None
    assert captured["prepared"] == tmp_path / "manifests"
    assert captured["protocol"].builder_model == "custom-builder"
    assert captured["runtime_tuning"].relation_llm_concurrency == 7
    assert captured["config"].graph is GraphKind.G_SR
    assert captured["snapshot"][2] == "gsr-current"
    assert stdout["graph"] == "G_SR"
    assert stdout["snapshot"]["created"] is True


def test_reproduce_dry_run_validates_profile_without_touching_dependencies(
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("dry-run called an execution dependency")

    dependencies = replace(
        default_dependencies(),
        prepare_corpora=fail,
        validate_prepared_corpus=fail,
        run_build=fail,
        ensure_cache_snapshot=fail,
        validate_published_workspace=fail,
    )
    code = main(
        [
            "reproduce",
            "--profile",
            "graph_build/gsr",
            "--build-id",
            "gsr-current",
            "--dry-run",
        ],
        dependencies=dependencies,
    )

    stdout, stderr = _json_output(capsys)
    assert code == 0
    assert stderr is None
    assert stdout["dry_run"] is True
    assert stdout["graph"] == "G_SR"
    assert stdout["configuration"]["builder_model"] == "gpt-5.6-luna"
    assert stdout["configuration"]["relation_llm_concurrency"] == 64


def test_validate_resources_uses_explicit_workspace_root(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[Path] = []

    def validate(path: Path) -> dict[str, object]:
        calls.append(path)
        return {"schema_version": 1, "ok": True}

    dependencies = replace(default_dependencies(), validate_formal_resources=validate)
    code = main(
        ["validate-resources", "--workspace-root", str(tmp_path / ".work")],
        dependencies=dependencies,
    )

    stdout, stderr = _json_output(capsys)
    assert code == 0
    assert stderr is None
    assert calls == [tmp_path / ".work"]
    assert stdout["report"]["ok"] is True


def test_build_agentskillos_uses_the_direct_canonical_skill_pool(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    definition = GraphDefinition(
        graph=GraphKind.G_SR,
        corpus_id="agentskillos-seeds@locked",
        included_layers=("agentskillos-seeds",),
        excluded_layers=("skillrouter-gold", "skillsbench-v1.1-gold"),
        skill_count=53,
    )
    captured: dict[str, Any] = {}
    prepared = object()
    skills = (object(),)

    def load(tier: str, skill_root: Path) -> Any:
        captured["load"] = (tier, skill_root)
        return SimpleNamespace(
            skill_root=skill_root,
            definition=definition,
            prepared=prepared,
            skills=skills,
        )

    def build(config: Any, **kwargs: Any) -> Any:
        captured["config"] = config
        captured.update(kwargs)
        return SimpleNamespace(
            workspace=config.final_workspace,
            build_id=config.build_id,
            graph=GraphKind.G_SR,
            reused=False,
            summary={"skill_count": 53, "runtime_tuning": kwargs["runtime_tuning"].to_dict()},
        )

    dependencies = replace(
        default_dependencies(),
        load_agentskillos_corpus=load,
        run_build=build,
    )
    skill_root = tmp_path / "skill-pool"
    graph_root = tmp_path / "candidates"
    work_root = tmp_path / ".work"
    code = main(
        [
            "build-agentskillos",
            "--tier",
            "seeds",
            "--skill-root",
            str(skill_root),
            "--build-id",
            "seeds",
            "--graph-root",
            str(graph_root),
            "--work-root",
            str(work_root),
            "--env-file",
            str(tmp_path / ".env"),
            "--rebuild",
        ],
        dependencies=dependencies,
    )

    stdout, stderr = _json_output(capsys)
    assert code == 0
    assert stderr is None
    assert captured["load"] == ("seeds", skill_root)
    config = captured["config"]
    assert config.corpus_root == skill_root
    assert config.manifest_root == skill_root
    assert config.graph_root == graph_root
    assert config.work_root == work_root
    assert config.rebuild is True
    assert captured["definition"] == definition
    assert captured["prepared_corpus"] is prepared
    assert captured["skill_nodes"] is skills
    assert callable(captured["formal_validator"])
    assert captured["runtime_tuning"] == BuildRuntimeTuning()
    assert stdout["skill_count"] == 53


def test_quality_replay_writes_report_without_creating_a_judge(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[tuple[Path, Path, int]] = []

    def evaluate(baseline: Path, candidate: Path, *, expected_pair_count: int) -> Any:
        calls.append((baseline, candidate, expected_pair_count))
        return {"schema_version": 1, "offline_gate": {"passed": True}}

    dependencies = replace(default_dependencies(), evaluate_quality_replay=evaluate)
    output = tmp_path / "quality.json"
    code = main(
        [
            "quality-replay",
            "--baseline-workspace",
            str(tmp_path / "baseline"),
            "--candidate-workspace",
            str(tmp_path / "candidate"),
            "--expected-pair-count",
            "5074",
            "--output",
            str(output),
        ],
        dependencies=dependencies,
    )

    stdout, stderr = _json_output(capsys)
    assert code == 0
    assert stderr is None
    assert calls == [(tmp_path / "baseline", tmp_path / "candidate", 5_074)]
    assert json.loads(output.read_text(encoding="utf-8"))["offline_gate"]["passed"] is True
    assert stdout["passed"] is True


def test_blind_review_uses_fixed_judge_factory_and_writes_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    quality = tmp_path / "quality.json"
    quality.write_text(
        json.dumps({"schema_version": 1, "offline_gate": {"passed": True}}) + "\n",
        encoding="utf-8",
    )
    judge = SimpleNamespace(model_id="gpt-5.6-terra", reasoning_effort="medium")
    seen: dict[str, Any] = {}

    def judge_factory(env_file: Path) -> Any:
        seen["env_file"] = env_file
        return judge

    def review(report: Any, baseline: Path, candidate: Path, *, judge: Any) -> Any:
        seen.update(
            {"report": report, "baseline": baseline, "candidate": candidate, "judge": judge}
        )
        return {"schema_version": 1, "summary": {"passed": True}}

    dependencies = replace(
        default_dependencies(),
        terra_judge_factory=judge_factory,
        run_blind_relation_review=review,
    )
    output = tmp_path / "blind.json"
    code = main(
        [
            "blind-review",
            "--quality-report",
            str(quality),
            "--baseline-workspace",
            str(tmp_path / "baseline"),
            "--candidate-workspace",
            str(tmp_path / "candidate"),
            "--env-file",
            str(tmp_path / ".env"),
            "--output",
            str(output),
        ],
        dependencies=dependencies,
    )

    stdout, stderr = _json_output(capsys)
    assert code == 0
    assert stderr is None
    assert seen["env_file"] == tmp_path / ".env"
    assert seen["judge"] is judge
    assert json.loads(output.read_text(encoding="utf-8"))["summary"]["passed"] is True
    assert stdout["passed"] is True


def test_prepare_corpora_is_idempotent_only_through_strict_validation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[tuple[str, object]] = []
    manifests = tmp_path / "manifests"

    def prepare(corpus: Path, output: Path) -> dict[GraphKind, Any]:
        seen.append(("prepare", (corpus, output)))
        output.mkdir()
        return {
            graph: SimpleNamespace(
                graph=graph,
                definition=definition,
                manifest_sha256="sha256:" + "a" * 64,
                build_records_sha256="sha256:" + "b" * 64,
            )
            for graph, definition in FORMAL_GRAPH_DEFINITIONS.items()
        }

    def validate(corpus: Path, root: Path, *, definition: Any) -> Any:
        seen.append(("validate", (corpus, root, definition.graph)))
        return SimpleNamespace(
            graph=definition.graph,
            definition=definition,
            manifest_sha256="sha256:" + "a" * 64,
            build_records_sha256="sha256:" + "b" * 64,
        )

    dependencies = replace(
        default_dependencies(),
        prepare_corpora=prepare,
        validate_prepared_corpus=validate,
    )
    arguments = [
        "prepare-corpora",
        "--corpus-root",
        str(tmp_path / "corpus"),
        "--manifest-root",
        str(manifests),
    ]
    assert main(arguments, dependencies=dependencies) == 0
    first, error = _json_output(capsys)
    assert error is None
    assert first["reused"] is False

    assert main(arguments, dependencies=dependencies) == 0
    second, error = _json_output(capsys)
    assert error is None
    assert second["reused"] is True
    assert [entry[0] for entry in seen] == ["prepare", "validate", "validate"]


def test_validate_corpus_checks_both_graphs_by_default(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[GraphKind] = []

    def validate(_corpus: Path, _root: Path, *, definition: Any) -> Any:
        seen.append(definition.graph)
        return SimpleNamespace(
            graph=definition.graph,
            definition=definition,
            manifest_sha256="sha256:" + "a" * 64,
            build_records_sha256="sha256:" + "b" * 64,
        )

    dependencies = replace(default_dependencies(), validate_prepared_corpus=validate)
    code = main(
        [
            "validate-corpus",
            "--corpus-root",
            str(tmp_path / "corpus"),
            "--manifest-root",
            str(tmp_path / "manifests"),
        ],
        dependencies=dependencies,
    )

    stdout, stderr = _json_output(capsys)
    assert code == 0
    assert stderr is None
    assert seen == [GraphKind.G_SB, GraphKind.G_SR]
    assert set(stdout["graphs"]) == {"G_SR", "G_SB"}


def test_build_constructs_the_locked_gsb_request(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    captured: dict[str, object] = {}

    def build(config: Any, **kwargs: Any) -> Any:
        captured["config"] = config
        captured.update(kwargs)
        return SimpleNamespace(
            workspace=tmp_path / "graphs" / "G_SB" / "gsb-1",
            build_id="gsb-1",
            graph=GraphKind.G_SB,
            reused=False,
            summary={"skill_count": 79_154},
        )

    dependencies = replace(default_dependencies(), run_build=build)
    code = main(
        [
            "build",
            "--graph",
            "G_SB",
            "--build-id",
            "gsb-1",
            "--corpus-root",
            str(tmp_path / "corpus"),
            "--manifest-root",
            str(tmp_path / "manifests"),
            "--graph-root",
            str(tmp_path / "graphs"),
            "--work-root",
            str(tmp_path / ".work"),
            "--env-file",
            str(tmp_path / "runtime.env"),
            "--cache-snapshot",
            str(tmp_path / "snapshot"),
            "--parent-build-id",
            "gsr-1",
            "--resume",
        ],
        dependencies=dependencies,
    )

    stdout, stderr = _json_output(capsys)
    assert code == 0
    assert stderr is None
    config = captured["config"]
    assert config.graph is GraphKind.G_SB
    assert config.manifest_root == tmp_path / "manifests" / "G_SB"
    assert config.cache_snapshot == tmp_path / "snapshot"
    assert config.parent_build_id == "gsr-1"
    assert config.resume is True
    assert captured["definition"] == FORMAL_GRAPH_DEFINITIONS[GraphKind.G_SB]
    assert stdout["skill_count"] == 79_154


def test_build_passes_explicit_runtime_tuning_to_runner(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    captured: dict[str, object] = {}

    def build(_config: Any, **kwargs: Any) -> Any:
        captured.update(kwargs)
        return SimpleNamespace(
            workspace=tmp_path / "graph",
            build_id="gsr-1",
            graph=GraphKind.G_SR,
            reused=False,
            summary={"skill_count": 79_141},
        )

    dependencies = replace(default_dependencies(), run_build=build)
    code = main(
        [
            "build",
            "--graph",
            "G_SR",
            "--build-id",
            "gsr-1",
            "--embedding-batch-size",
            "32",
            "--embedding-concurrency",
            "7",
            "--embedding-timeout-seconds",
            "45.5",
            "--embedding-max-retries",
            "9",
            "--contract-llm-concurrency",
            "80",
            "--relation-llm-concurrency",
            "48",
            "--cycle-llm-concurrency",
            "320",
            "--llm-timeout-seconds",
            "240",
            "--llm-max-retries",
            "4",
            "--llm-retry-backoff-seconds",
            "2.5",
            "--llm-rate-limit-per-minute",
            "180",
            "--llm-progress-every",
            "25",
            "--llm-checkpoint-interval",
            "250",
            "--llm-circuit-breaker-threshold",
            "12",
            "--faiss-threads",
            "32",
            "--faiss-query-batch-rows",
            "2048",
            "--resource-min-available-memory-gib",
            "12.5",
            "--bm25-workers",
            "24",
        ],
        dependencies=dependencies,
    )

    _stdout, stderr = _json_output(capsys)
    assert code == 0
    assert stderr is None
    assert captured["runtime_tuning"] == BuildRuntimeTuning(
        embedding_batch_size=32,
        embedding_concurrency=7,
        embedding_timeout_seconds=45.5,
        embedding_max_retries=9,
        contract_llm_concurrency=80,
        relation_llm_concurrency=48,
        cycle_llm_concurrency=320,
        llm_timeout_seconds=240.0,
        llm_max_retries=4,
        llm_retry_backoff_seconds=2.5,
        llm_rate_limit_per_minute=180.0,
        llm_progress_every=25,
        llm_checkpoint_interval=250,
        llm_circuit_breaker_threshold=12,
        faiss_threads=32,
        faiss_query_batch_rows=2048,
        resource_min_available_memory_gib=12.5,
        bm25_workers=24,
    )


def test_reused_build_reports_actual_and_requested_runtime_tuning_separately(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    actual = BuildRuntimeTuning(relation_llm_concurrency=2)

    def build(_config: Any, **_kwargs: Any) -> Any:
        return SimpleNamespace(
            workspace=tmp_path / "graph",
            build_id="gsr-1",
            graph=GraphKind.G_SR,
            reused=True,
            summary={
                "skill_count": 79_141,
                "runtime_tuning": actual.to_dict(),
            },
        )

    dependencies = replace(default_dependencies(), run_build=build)
    code = main(
        [
            "build",
            "--graph",
            "G_SR",
            "--build-id",
            "gsr-1",
            "--relation-llm-concurrency",
            "6",
        ],
        dependencies=dependencies,
    )

    stdout, stderr = _json_output(capsys)
    assert code == 0
    assert stderr is None
    assert stdout["reused"] is True
    assert stdout["runtime_tuning"] == actual.to_dict()
    assert stdout["requested_runtime_tuning"]["relation_llm_concurrency"] == 6


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("--embedding-concurrency", "0"),
        ("--embedding-timeout-seconds", "nan"),
        ("--llm-rate-limit-per-minute", "-1"),
    ],
)
def test_build_rejects_invalid_runtime_tuning_as_usage_error(
    flag: str,
    value: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(["build", "--graph", "G_SR", "--build-id", "gsr-1", flag, value])

    stdout, stderr = _json_output(capsys)
    assert code == 2
    assert stdout is None
    assert stderr["error"]["kind"] == "usage"


def test_build_rejects_removed_llm_batch_size_flag_as_usage_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(
        [
            "build",
            "--graph",
            "G_SR",
            "--build-id",
            "gsr-1",
            "--llm-batch-size",
            "4",
        ]
    )

    stdout, stderr = _json_output(capsys)
    assert code == 2
    assert stdout is None
    assert stderr["error"]["kind"] == "usage"
    assert "unrecognized arguments" in stderr["error"]["message"]


def test_snapshot_cache_reports_create_then_reuse(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[tuple[object, ...]] = []

    def validate(source: Path, **kwargs: Any) -> dict[str, object]:
        seen.append(("validate", source, kwargs["graph"], kwargs["build_id"]))
        return {"generic": {"node_count": 79_141}}

    def ensure(source: Path, output: Path, *, expected_build_id: str, protocol: Any) -> Any:
        del protocol
        seen.append(("snapshot", source, output, expected_build_id))
        return SimpleNamespace(
            reused=True,
            snapshot=SimpleNamespace(
                source_build_id=expected_build_id,
                snapshot_sha256="sha256:" + "c" * 64,
                files=(1, 2, 3),
            ),
        )

    dependencies = replace(
        default_dependencies(),
        ensure_cache_snapshot=ensure,
        validate_published_workspace=validate,
    )
    code = main(
        [
            "snapshot-cache",
            "--build-id",
            "gsr-1",
            "--source-workspace",
            str(tmp_path / "graph"),
            "--output",
            str(tmp_path / "snapshot"),
            "--corpus-root",
            str(tmp_path / "corpus"),
            "--manifest-root",
            str(tmp_path / "manifests"),
        ],
        dependencies=dependencies,
    )
    stdout, stderr = _json_output(capsys)
    assert code == 0
    assert stderr is None
    assert stdout["reused"] is True
    assert stdout["file_count"] == 3
    assert seen == [
        ("validate", tmp_path / "graph", GraphKind.G_SR, "gsr-1"),
        ("snapshot", tmp_path / "graph", tmp_path / "snapshot", "gsr-1"),
    ]


def test_validate_workspace_is_independent_of_gsb_cache_arguments(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[dict[str, object]] = []

    def validate(workspace: Path, **kwargs: Any) -> dict[str, object]:
        seen.append({"workspace": workspace, **kwargs})
        return {"generic": {"node_count": 79_154}, "benchmark": {"ready": True}}

    dependencies = replace(default_dependencies(), validate_published_workspace=validate)
    code = main(
        [
            "validate-workspace",
            "--graph",
            "G_SB",
            "--build-id",
            "gsb-1",
            "--workspace",
            str(tmp_path / "graph"),
            "--corpus-root",
            str(tmp_path / "corpus"),
            "--manifest-root",
            str(tmp_path / "manifests"),
        ],
        dependencies=dependencies,
    )
    stdout, stderr = _json_output(capsys)
    assert code == 0
    assert stderr is None
    assert stdout["report"]["generic"]["node_count"] == 79_154
    assert seen[0]["manifest_root"] == tmp_path / "manifests" / "G_SB"


def test_cli_redacts_env_secret_and_local_roots(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    secret = "sk-super-secret-value"

    def fail(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError(f"OPENAI_API_KEY={secret} failed below {tmp_path}")

    dependencies = replace(default_dependencies(), validate_prepared_corpus=fail)
    code = main(
        [
            "validate-corpus",
            "--corpus-root",
            str(tmp_path),
            "--manifest-root",
            str(tmp_path / "manifests"),
        ],
        dependencies=dependencies,
    )
    stdout, stderr = _json_output(capsys)
    assert code == 2
    assert stdout is None
    serialized = json.dumps(stderr)
    assert secret not in serialized
    assert str(tmp_path) not in serialized
    assert "[redacted]" in serialized


def test_cli_dependencies_reject_noncallable_operations() -> None:
    with pytest.raises(ValueError, match="must be callable"):
        CliDependencies(run_build=None)  # type: ignore[arg-type]

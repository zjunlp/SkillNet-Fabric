from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from skillfabric_experiments.skillrouter.localization_analysis.cli import (
    AnalysisCliDependencies,
    default_dependencies,
    main,
)
from skillfabric_experiments.skillrouter.localization_analysis.protocol import (
    PAPER_ANALYSIS_PROTOCOL,
)
from skillfabric_experiments.skillrouter.models import BenchmarkTask


def _output(capsys: pytest.CaptureFixture[str]) -> tuple[Any, Any]:
    captured = capsys.readouterr()
    return (
        json.loads(captured.out) if captured.out else None,
        json.loads(captured.err) if captured.err else None,
    )


def _context() -> SimpleNamespace:
    tasks = tuple(
        BenchmarkTask(task_id=f"task-{index:02d}", instruction_text=f"Task {index}")
        for index in range(75)
    )
    manifest = SimpleNamespace(
        protocol_id="localization-exploration-v3",
        store_sha256="a" * 64,
        graph_build_id="graph-build",
        graph_fingerprint="b" * 64,
        task_ids=tuple(task.task_id for task in tasks),
        to_dict=lambda: {
            "protocol_id": "localization-exploration-v3",
            "store_sha256": "a" * 64,
        },
    )
    return SimpleNamespace(
        tasks=tasks,
        identities=object(),
        graph_report=SimpleNamespace(to_dict=lambda: {"build_id": "graph-build"}),
        graph_fingerprint="b" * 64,
        source=SimpleNamespace(build_id="graph-build"),
        store=SimpleNamespace(manifest=manifest),
        protocol=PAPER_ANALYSIS_PROTOCOL,
    )


def _base(tmp_path: Path) -> list[str]:
    return [
        "--store-root",
        str(tmp_path / "store"),
        "--graph-workspace",
        str(tmp_path / "graph"),
        "--data-root",
        str(tmp_path / "data"),
        "--identity-root",
        str(tmp_path / "identity"),
    ]


def _run_args(tmp_path: Path) -> list[str]:
    return [
        *_base(tmp_path),
        "--model",
        "gpt-5.6-luna",
        "--localization-budget",
        "100",
        "--repetition",
        "1",
        "--env-file",
        str(tmp_path / ".env"),
        "--runs-root",
        str(tmp_path / "runs"),
    ]


def test_validate_is_local_read_only_and_json_only(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[dict[str, Any]] = []

    def load_context(**kwargs: Any) -> SimpleNamespace:
        calls.append(kwargs)
        return _context()

    dependencies = replace(default_dependencies(), load_context=load_context)
    code = main(["validate", *_base(tmp_path)], dependencies=dependencies)

    stdout, stderr = _output(capsys)
    assert code == 0
    assert stderr is None
    assert stdout == {
        "command": "validate",
        "graph_build_id": "graph-build",
        "graph_fingerprint": "b" * 64,
        "ok": True,
        "protocol_id": "localization-exploration-v3",
        "schema_version": 1,
        "store_sha256": "a" * 64,
        "task_count": 75,
    }
    assert "env_file" not in calls[0]


def test_prepare_is_the_only_command_that_calls_store_preparation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[dict[str, Any]] = []

    def prepare_store(**kwargs: Any) -> SimpleNamespace:
        calls.append(kwargs)
        return _context().store.manifest

    dependencies = replace(default_dependencies(), prepare_store=prepare_store)
    code = main(
        [
            "prepare",
            *_base(tmp_path),
            "--env-file",
            str(tmp_path / "private.env"),
            "--parallel",
            "6",
        ],
        dependencies=dependencies,
    )

    stdout, stderr = _output(capsys)
    assert code == 0
    assert stderr is None
    assert stdout["command"] == "prepare"
    assert stdout["parallel"] == 6
    assert stdout["store_sha256"] == "a" * 64
    assert calls[0]["env_file"] == tmp_path / "private.env"
    assert calls[0]["parallel"] == 6
    assert "private.env" not in json.dumps(stdout)


def test_prepare_rejects_non_positive_parallelism(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(
        [
            "prepare",
            *_base(tmp_path),
            "--env-file",
            str(tmp_path / ".env"),
            "--parallel",
            "0",
        ],
        dependencies=default_dependencies(),
    )

    stdout, stderr = _output(capsys)
    assert code == 2
    assert stdout is None
    assert stderr["error"]["kind"] == "usage"
    assert "positive integer" in stderr["error"]["message"]


def test_preflight_constructs_the_configured_analysis_run(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen: list[tuple[Any, dict[str, Any]]] = []
    context_calls: list[dict[str, Any]] = []
    context = _context()

    def prepare_run(config: Any, **kwargs: Any) -> SimpleNamespace:
        seen.append((config, kwargs))
        kwargs["preflight_runner"](config)
        return SimpleNamespace(
            preflight_report=SimpleNamespace(ready=True),
            capability=SimpleNamespace(capable=True),
            method_metadata=SimpleNamespace(to_dict=lambda: {"method": "skillfabric"}),
            config=config,
            run_root=config.run_root,
        )

    def load_context(**kwargs: Any) -> SimpleNamespace:
        context_calls.append(kwargs)
        return context

    def preflight(_config: Any, **kwargs: Any) -> object:
        identities = kwargs["identity_loader"]()
        assert identities is context.identities
        assert kwargs["graph_validator"](tmp_path / "graph", identities) is context.graph_report
        return object()

    def unexpected_graph_validation(*_args: Any, **_kwargs: Any) -> object:
        pytest.fail("preflight must reuse the graph report loaded with the analysis context")

    dependencies = replace(
        default_dependencies(),
        load_context=load_context,
        prepare_run=prepare_run,
        preflight=preflight,
        validate_graph_workspace=unexpected_graph_validation,
    )
    code = main(["preflight", *_run_args(tmp_path)], dependencies=dependencies)

    stdout, stderr = _output(capsys)
    assert code == 0
    assert stderr is None
    config = seen[0][0]
    assert config.condition == "K00100"
    assert config.budget == 10
    assert config.seed_limit == 100
    assert config.expanded_limit == 100
    assert config.max_depth == 2
    assert stdout["ready"] is True
    assert stdout["run_id"] == "run-01"
    assert context_calls[0]["verify_store_content"] is False


def test_run_requires_all_75_terminals_and_score_reuses_official_scorer(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    terminals = tuple(
        SimpleNamespace(task_id=f"task-{index:02d}", status="completed_nonempty")
        for index in range(75)
    )
    score_calls: list[Path] = []
    context_calls: list[dict[str, Any]] = []

    def run_experiment(_config: Any, **_kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(results=terminals, executed_count=75, resumed_count=0)

    def score_run(path: Path, **_kwargs: Any) -> SimpleNamespace:
        score_calls.append(path)
        return SimpleNamespace(per_task=terminals, summary={"task_count": 75})

    def load_context(**kwargs: Any) -> SimpleNamespace:
        context_calls.append(kwargs)
        return _context()

    dependencies = replace(
        default_dependencies(),
        load_context=load_context,
        run_experiment=run_experiment,
        score_run=score_run,
    )
    code = main(["run", *_run_args(tmp_path)], dependencies=dependencies)
    stdout, stderr = _output(capsys)
    assert code == 0
    assert stderr is None
    assert stdout["terminal_count"] == 75
    assert context_calls[0]["verify_store_content"] is False

    run_root = tmp_path / "one-run"
    code = main(
        [
            "score",
            "--run-root",
            str(run_root),
            "--data-root",
            str(tmp_path / "data"),
            "--identity-root",
            str(tmp_path / "identity"),
        ],
        dependencies=dependencies,
    )
    stdout, stderr = _output(capsys)
    assert code == 0
    assert stderr is None
    assert stdout["task_count"] == 75
    assert score_calls == [run_root]


def test_cli_failure_is_sanitized_and_never_renders_env_content(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dependencies = replace(
        default_dependencies(),
        load_context=lambda **_kwargs: (_ for _ in ()).throw(
            ValueError("OPENAI_API_KEY=secret-value")
        ),
    )
    code = main(["validate", *_base(tmp_path)], dependencies=dependencies)

    stdout, stderr = _output(capsys)
    assert code == 2
    assert stdout is None
    assert "secret-value" not in json.dumps(stderr)
    assert "[REDACTED]" in stderr["error"]["message"]


def test_dependency_bundle_rejects_noncallables() -> None:
    with pytest.raises(ValueError, match="must be callable"):
        AnalysisCliDependencies(load_context=None)  # type: ignore[arg-type]


def test_aggregate_uses_local_context_labels_and_frozen_run_root(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[dict[str, Any]] = []
    label_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def aggregate_analysis(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return {
            "schema_version": 1,
            "task_count": 75,
            "panels": {"localization": [{}], "routing": [{}], "efficiency": [{}]},
        }

    labels = SimpleNamespace(records=tuple(range(75)))
    context = _context()

    def load_labels(*args: Any, **kwargs: Any) -> Any:
        label_calls.append((args, kwargs))
        return labels

    dependencies = replace(
        default_dependencies(),
        load_context=lambda **_kwargs: context,
        load_scoring_labels=load_labels,
        aggregate_analysis=aggregate_analysis,
    )
    output_root = tmp_path / "reports"
    runs_root = tmp_path / "runs"
    code = main(
        [
            "aggregate",
            *_base(tmp_path),
            "--runs-root",
            str(runs_root),
            "--output-root",
            str(output_root),
        ],
        dependencies=dependencies,
    )

    stdout, stderr = _output(capsys)
    assert code == 0
    assert stderr is None
    assert stdout == {
        "command": "aggregate",
        "condition_count": 6,
        "model_count": 3,
        "ok": True,
        "output_root": str(output_root),
        "schema_version": 1,
        "task_count": 75,
    }
    assert calls[0]["runs_root"] == runs_root
    assert calls[0]["store"] is context.store
    assert calls[0]["labels"] is labels
    assert label_calls[0][1]["select_expected"] is True


def test_reproduce_dry_run_resolves_the_profile_matrix(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("dry-run called an execution dependency")

    dependencies = replace(
        default_dependencies(),
        load_context=fail,
        run_experiment=fail,
        score_run=fail,
        aggregate_analysis=fail,
    )
    code = main(
        [
            "reproduce",
            "--profile",
            "skillrouter/localization",
            "--graph-workspace",
            str(tmp_path / "graph"),
            "--model",
            "gpt-5.6-luna",
            "--localization-budget",
            "10",
            "--repetition",
            "1",
            "--set",
            "execution.parallel=4",
            "--dry-run",
        ],
        dependencies=dependencies,
    )

    stdout, stderr = _output(capsys)
    assert code == 0
    assert stderr is None
    assert len(stdout["runs"]) == 1
    assert stdout["runs"][0]["model"] == "gpt-5.6-luna"
    assert stdout["runs"][0]["expanded_limit"] == 10
    assert stdout["runs"][0]["parallel"] == 4
    assert stdout["dry_run"] is True


def test_reproduce_profile_overrides_the_complete_analysis_protocol(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(
        [
            "reproduce",
            "--profile",
            "skillrouter/localization",
            "--graph-workspace",
            str(tmp_path / "graph"),
            "--model",
            "custom-model",
            "--localization-budget",
            "20",
            "--repetition",
            "2",
            "--set",
            'run.models=["custom-model"]',
            "--set",
            "run.localization_budgets=[20,200]",
            "--set",
            "run.repetitions=[2]",
            "--set",
            "run.selection_budget=7",
            "--set",
            "routing.seed_limit=20",
            "--set",
            "routing.max_depth=1",
            "--set",
            "graph.full_pool_size=200",
            "--set",
            "dataset.scored_task_count=2",
            "--set",
            'experiment.protocol_id="custom-analysis"',
            "--dry-run",
        ]
    )

    stdout, stderr = _output(capsys)
    assert code == 0
    assert stderr is None
    assert stdout["protocol"] == {
        "full_pool_size": 200,
        "localization_budgets": [20, 200],
        "max_depth": 1,
        "protocol_id": "custom-analysis",
        "reasoning_effort": "medium",
        "repetitions": [2],
        "retrieval_anchor_limit": 20,
        "routing_models": ["custom-model"],
        "scored_task_count": 2,
        "selection_budget": 7,
    }
    assert stdout["runs"][0]["budget"] == 7
    assert stdout["runs"][0]["seed_limit"] == 20
    assert stdout["runs"][0]["condition"] == "K00020"

from __future__ import annotations

from pathlib import Path

import pytest

import skillfabric_experiments.agentskillos.cli as cli_module


@pytest.fixture(autouse=True)
def isolated_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(cli_module, "EXPERIMENT_ROOT", tmp_path)


def test_default_ablation_root_is_canonical() -> None:
    assert cli_module.DEFAULT_ABLATION_ROOT == (cli_module.AGENTSKILLOS_ROOT / "runs" / "ablation")


def test_run_cli_resolves_layered_profiles_and_overrides(
    tmp_path: Path,
    monkeypatch,
) -> None:
    captured = {}

    monkeypatch.setattr(cli_module, "load_tasks", lambda *_args, **_kwargs: [])

    def run_experiment(config, _tasks):
        captured["config"] = config
        return []

    monkeypatch.setattr(cli_module, "run_experiment", run_experiment)

    cli_module.main(
        [
            "run",
            "--profile",
            "agentskillos/seeds",
            "--workspace",
            str(tmp_path / "workspace"),
            "--run-id",
            "profile-run",
            "--executor-index",
            "1",
            "--set",
            f'paths.env_file="{tmp_path / "runtime.env"}"',
            "--set",
            "run.parallel=3",
            "--set",
            "planning.timeout_seconds=17",
        ]
    )

    config = captured["config"]
    assert config.tier == "seeds"
    assert config.model == "gpt-5.6-terra"
    assert config.reasoning_effort == "xhigh"
    assert config.parallel == 3
    assert config.planner_timeout_seconds == 17.0
    assert config.env_file == (tmp_path / "runtime.env").resolve()


def test_run_cli_requires_explicit_failure_sealing(tmp_path: Path, monkeypatch) -> None:
    result = type("Result", (), {"status": "failed"})()
    monkeypatch.setattr(cli_module, "load_tasks", lambda *_args, **_kwargs: [object()])
    monkeypatch.setattr(cli_module, "run_experiment", lambda *_args, **_kwargs: [result])
    common = [
        "run",
        "--profile",
        "agentskillos/seeds",
        "--workspace",
        str(tmp_path / "workspace"),
        "--run-id",
        "formal-run",
        "--set",
        f'paths.env_file="{tmp_path / "runtime.env"}"',
    ]

    with pytest.raises(SystemExit):
        cli_module.main(common)

    cli_module.main([*common, "--seal-terminal-failures"])


def test_run_cli_requires_explicit_resume_for_existing_run(
    tmp_path: Path,
    monkeypatch,
) -> None:
    captured = {"calls": 0}
    monkeypatch.setattr(cli_module, "load_tasks", lambda *_args, **_kwargs: [object()])

    def run_experiment(*_args, **_kwargs):
        captured["calls"] += 1
        return []

    monkeypatch.setattr(cli_module, "run_experiment", run_experiment)
    runs_root = tmp_path / "runs"
    run_root = runs_root / "gpt-5.4-mini" / "seeds" / "existing-run"
    run_root.mkdir(parents=True)
    common = [
        "run",
        "--profile",
        "agentskillos/seeds",
        "--workspace",
        str(tmp_path / "workspace"),
        "--run-id",
        "existing-run",
        "--set",
        f'paths.env_file="{tmp_path / "runtime.env"}"',
        "--set",
        f'paths.runs_root="{runs_root}"',
    ]

    with pytest.raises(ValueError, match="pass --resume"):
        cli_module.main(common)
    assert captured["calls"] == 0

    cli_module.main([*common, "--resume"])
    assert captured["calls"] == 1


def test_aggregate_ablation_cli_uses_configured_analysis_root(
    tmp_path: Path,
    monkeypatch,
) -> None:
    captured = {}

    def aggregate(root, **options):
        captured["root"] = root
        captured.update(options)
        return {"task_count": 30}

    monkeypatch.setattr(cli_module, "aggregate_ablation", aggregate)

    cli_module.main(
        [
            "aggregate-ablation",
            "--analysis-root",
            str(tmp_path / "analysis"),
            "--run-id",
            "formal",
            "--set",
            'judge.model="custom-judge"',
            "--set",
            'judge.reasoning_effort="high"',
            "--set",
            "judge.alpha=0.25",
        ]
    )

    assert captured["root"] == tmp_path / "analysis"
    assert captured["run_id"] == "formal"
    assert captured["judge_model"] == "custom-judge"
    assert captured["reasoning_effort"] == "high"
    assert captured["alpha"] == 0.25


def test_evaluate_ablation_cli_runs_one_five_variant_ranking(
    tmp_path: Path,
    monkeypatch,
) -> None:
    captured = {}

    def rank(root, **options):
        captured["root"] = root
        captured.update(options)
        return {"methods": [{}] * 5, "pairwise_details": [{}] * 600}

    monkeypatch.setattr(cli_module, "run_ablation_bradley_terry", rank)

    cli_module.main(
        [
            "evaluate-ablation",
            "--analysis-root",
            str(tmp_path / "analysis"),
            "--run-id",
            "formal",
            "--env-file",
            str(tmp_path / "runtime.env"),
            "--set",
            'judge.model="custom-judge"',
            "--set",
            'judge.reasoning_effort="high"',
            "--set",
            "judge.concurrency=7",
            "--set",
            "judge.alpha=0.25",
        ]
    )

    assert captured["root"] == tmp_path / "analysis"
    assert captured["run_id"] == "formal"
    assert captured["env_file"] == tmp_path / "runtime.env"
    assert captured["judge_model"] == "custom-judge"
    assert captured["reasoning_effort"] == "high"
    assert captured["concurrency"] == 7
    assert captured["alpha"] == 0.25


def test_run_ablation_cli_resolves_ablation_profile(
    tmp_path: Path,
    monkeypatch,
) -> None:
    captured = {}

    monkeypatch.setattr(cli_module, "load_tasks", lambda *_args, **_kwargs: [])

    def run_ablation(config, _tasks, **options):
        captured["parallel"] = config.parallel
        captured["explorer_timeout_seconds"] = config.explorer_timeout_seconds
        captured.update(options)
        return []

    monkeypatch.setattr(cli_module, "run_ablation_experiment", run_ablation)

    cli_module.main(
        [
            "run-ablation",
            "--workspace",
            str(tmp_path / "workspace"),
            "--set",
            f'paths.env_file="{tmp_path / "runtime.env"}"',
            "--run-id",
            "formal",
            "--variant",
            "full",
        ]
    )

    assert captured["parallel"] == 12
    assert captured["explorer_timeout_seconds"] == 0.0
    assert captured["run_id"] == "formal"
    assert captured["variant"] == "full"

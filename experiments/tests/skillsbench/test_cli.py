from __future__ import annotations

import json
from pathlib import Path

import pytest

import skillfabric_experiments.skillsbench.cli as cli


def test_cli_exposes_only_current_lifecycle_commands() -> None:
    parser = cli.build_parser()
    commands = parser._subparsers._group_actions[0].choices

    assert set(commands) == {
        "validate",
        "prepare",
        "package-check",
        "execute",
        "aggregate",
    }
    assert "probe-acp" not in commands
    assert "probe-api" not in commands


def test_new_runs_resolve_condition_and_executor_from_profiles() -> None:
    args = cli.build_parser().parse_args(
        [
            "validate",
            "--profile",
            "skillsbench/without_skills",
            "--executor-index",
            "1",
            "--set",
            "run.trial_slots=[2,4]",
        ]
    )

    settings = cli._resolve_new_run_arguments(args)

    assert settings.condition_id == "without_skills"
    assert settings.model == "gpt-5.6-terra"
    assert settings.reasoning_effort == "xhigh"
    assert settings.trial_slots == (2, 4)
    assert args.method == "without_skills"
    assert args.corpus_manifest is None
    assert args.graph_workspace is None
    assert settings.route_parallel == 8 and settings.execute_parallel == 20
    assert settings.seed_limit == 24 and settings.expanded_limit == 100


@pytest.mark.parametrize(
    ("method", "parallel"), [("skillsvote", 32), ("skillrouter", 20), ("golden_skills", 20)]
)
def test_baseline_profiles_have_independent_parallelism(method, parallel):
    args = cli.build_parser().parse_args(
        ["prepare", "--run-id", "check", "--profile", f"skillsbench/{method}"]
    )
    settings = cli._resolve_new_run_arguments(args)
    assert settings.route_parallel == 8
    assert settings.execute_parallel == parallel
    assert settings.condition_id == method


def test_prepare_derives_a_stable_run_root_from_the_profile() -> None:
    args = cli.build_parser().parse_args(
        [
            "prepare",
            "--profile",
            "skillsbench/without_skills",
            "--run-id",
            "paper-r1",
        ]
    )

    settings = cli._resolve_new_run_arguments(args)

    assert args.run_root == (settings.runs_root / "without_skills" / settings.model / "paper-r1")


def test_skillfabric_profile_requires_an_explicit_graph_workspace() -> None:
    args = cli.build_parser().parse_args(["validate"])

    with pytest.raises(ValueError, match="requires a graph workspace"):
        cli._resolve_new_run_arguments(args)


def test_runtime_environment_accepts_configured_model_without_global_model_lock(
    tmp_path: Path,
) -> None:
    env_file = tmp_path / "runtime.env"
    env_file.write_text(
        "OPENAI_API_KEY=test-key\nOPENAI_BASE_URL=https://provider.example/v1\n",
        encoding="utf-8",
    )

    source, resolved = cli._runtime_source_env(
        env_file,
        model="future-model",
        reasoning_effort="custom-effort",
    )

    assert resolved == env_file.resolve()
    assert source["OPENAI_API_KEY"] == "test-key"
    assert source["OPENAI_BASE_URL"] == "https://provider.example/v1"


def test_cli_redacts_credentials_at_the_process_boundary(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail(_args: object) -> object:
        raise RuntimeError("OPENAI_API_KEY=sk-super-secret-token")

    parser = cli.build_parser()
    args = parser.parse_args(
        [
            "aggregate",
            "--run-root",
            "/missing/run",
        ]
    )
    monkeypatch.setattr(args, "handler", fail)
    monkeypatch.setattr(cli, "build_parser", lambda: _FixedParser(args))

    assert cli.main([]) == 2
    error = json.loads(capsys.readouterr().err)
    assert "super-secret" not in error["message"]
    assert "[redacted]" in error["message"].lower()


class _FixedParser:
    def __init__(self, namespace: object) -> None:
        self.namespace = namespace

    def parse_args(self, _argv: object) -> object:
        return self.namespace

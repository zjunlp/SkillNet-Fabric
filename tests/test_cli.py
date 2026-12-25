from __future__ import annotations

import contextlib
import io
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from skillfabric.cli import PUBLIC_COMMANDS, _configuration_status
from skillfabric.cli import main as cli_main
from skillfabric.router.models import RouteResult, RouteSelectedSkill


def _route() -> RouteResult:
    return RouteResult(
        selected_skills=(
            RouteSelectedSkill(
                skill_id="skill:test",
                name="test",
                reason="Handle the test task.",
                evidence=("skills/cards/test.md",),
            ),
        ),
        relation_evidence=(),
        near_misses=(),
        coverage_gaps=(),
        wiki_pages_read=("skills/cards/test.md",),
        rationale="One skill covers the task.",
    )


def test_public_cli_surface_exposes_core_commands() -> None:
    output = io.StringIO()

    with pytest.raises(SystemExit) as raised, contextlib.redirect_stdout(output):
        cli_main(["--help"])

    assert raised.value.code == 0
    text = output.getvalue()
    assert set(PUBLIC_COMMANDS) == {
        "init",
        "help",
        "build",
        "route",
        "plan",
        "task-wiki",
    }
    assert "Generate one execution prompt" in text


def test_public_cli_help_exposes_only_user_controls() -> None:
    output = io.StringIO()

    with pytest.raises(SystemExit) as raised, contextlib.redirect_stdout(output):
        cli_main(["build", "--help"])

    assert raised.value.code == 0
    text = output.getvalue()
    for option in (
        "--llm-progress-every",
        "--llm-concurrency",
        "--llm-max-retries",
        "--llm-batch-size",
        "--llm-checkpoint-interval",
        "--llm-circuit-breaker-threshold",
    ):
        assert option not in text


def test_public_cli_rejects_removed_progress_json_option() -> None:
    with pytest.raises(SystemExit):
        cli_main(["build", "--skill-root", "skills", "--progress-json"])


def test_configuration_status_uses_canonical_service_keys(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("EMBEDDING_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "OPENAI_API_KEY=llm-key\nEMBEDDING_API_KEY=embedding-key\n",
        encoding="utf-8",
    )

    status = _configuration_status(env_file)

    assert status["configured"] is True
    assert status["missing"] == []
    assert status["present"] == {
        "OPENAI_API_KEY": True,
        "EMBEDDING_API_KEY": True,
    }


def test_build_cli_defaults_to_a_human_summary(tmp_path) -> None:
    workspace = SimpleNamespace(
        root=tmp_path / ".skillfabric",
        graph_dir=tmp_path / ".skillfabric" / "graph",
        wiki_dir=tmp_path / ".skillfabric" / "wiki",
        status_path=tmp_path / ".skillfabric" / "status.json",
    )
    result = SimpleNamespace(
        workspace=workspace,
        graph=SimpleNamespace(build_id="build-test", nodes=[None] * 7, edges=[None] * 12),
        wiki=SimpleNamespace(pages_written=19),
        stats={"edge_counts": {"depend_on": 4, "similar_to": 8}},
    )
    output = io.StringIO()

    with (
        patch("skillfabric.cli._require_api_configuration"),
        patch("skillfabric.cli.ApiEmbeddingProvider.from_env", return_value=object()),
        patch("skillfabric.cli.build_workspace", return_value=result),
        contextlib.redirect_stdout(output),
    ):
        cli_main(["build", "--skill-root", "skills"])

    text = output.getvalue()
    assert "Build complete" in text
    assert "7 skills" in text
    assert "12 edges" in text
    assert str(workspace.root) in text


def test_route_cli_constructs_only_current_router_config_fields() -> None:
    output = io.StringIO()

    with (
        patch("skillfabric.cli.route_task", return_value=_route()) as route_mock,
        contextlib.redirect_stdout(output),
    ):
        cli_main(
            [
                "route",
                "test task",
                "--workspace",
                ".skillfabric-test",
                "--max-selected-skills",
                "3",
                "--json",
            ]
        )

    config = route_mock.call_args.args[0]
    assert config.query == "test task"
    assert config.max_selected_skills == 3
    assert config.seed_limit == 24
    assert config.expanded_limit == 100
    assert config.max_depth == 2
    assert json.loads(output.getvalue())["selected_skills"][0]["skill_id"] == "skill:test"


def test_route_cli_selects_codex_explorer_backend() -> None:
    output = io.StringIO()

    with (
        patch("skillfabric.cli.route_task", return_value=_route()) as route_mock,
        contextlib.redirect_stdout(output),
    ):
        cli_main(["route", "test task", "--backend", "codex", "--json"])

    config = route_mock.call_args.args[0]
    assert config.explorer_backend == "codex"


def test_route_cli_defaults_to_a_human_summary() -> None:
    output = io.StringIO()

    with (
        patch("skillfabric.cli.route_task", return_value=_route()),
        contextlib.redirect_stdout(output),
    ):
        cli_main(["route", "test task"])

    text = output.getvalue()
    assert "Route complete" in text
    assert "Selected skills" in text
    assert "test" in text
    assert "Handle the test task." in text
    with pytest.raises(json.JSONDecodeError):
        json.loads(text)


def test_route_cli_rejects_internal_tuning_options() -> None:
    output = io.StringIO()

    with contextlib.redirect_stdout(output), pytest.raises(SystemExit):
        cli_main(["route", "unsupported task", "--seed-limit", "0"])


def test_plan_cli_calls_prompt_planner_once(tmp_path) -> None:
    package_root = tmp_path / ".skillfabric" / "runs" / "plan" / "execution_package"
    result = SimpleNamespace(
        to_dict=lambda: {
            "root": str(package_root),
            "prompt_path": str(package_root / "execution_prompt.md"),
            "estimated_prompt_tokens": 321,
        }
    )
    output = io.StringIO()

    with (
        patch(
            "skillfabric.cli._plan_route_context",
            return_value=(_route(), "test task", package_root),
        ),
        patch("skillfabric.cli.plan_execution_package", return_value=result) as planner,
        contextlib.redirect_stdout(output),
    ):
        cli_main(
            [
                "plan",
                "test task",
                "--workspace",
                str(tmp_path / ".skillfabric"),
                "--json",
            ]
        )

    planner.assert_called_once()
    assert "planner_context_max_tokens" not in planner.call_args.kwargs
    assert json.loads(output.getvalue())["estimated_prompt_tokens"] == 321


def test_plan_cli_defaults_to_a_human_summary(tmp_path) -> None:
    package_root = tmp_path / ".skillfabric" / "runs" / "plan" / "execution_package"
    result = SimpleNamespace(
        to_dict=lambda: {
            "root": str(package_root),
            "prompt_path": str(package_root / "execution_prompt.md"),
            "planner_output_path": str(package_root / "planner_output.json"),
            "planner_validation_path": str(package_root / "planner_validation.json"),
            "estimated_prompt_tokens": 321,
        }
    )
    output = io.StringIO()

    with (
        patch(
            "skillfabric.cli._plan_route_context",
            return_value=(_route(), "test task", package_root),
        ),
        patch("skillfabric.cli.plan_execution_package", return_value=result),
        contextlib.redirect_stdout(output),
    ):
        cli_main(["plan", "test task", "--workspace", str(tmp_path / ".skillfabric")])

    text = output.getvalue()
    assert "Execution plan ready" in text
    assert "321 tokens" in text
    assert str(package_root / "execution_prompt.md") in text


def test_plan_route_file_rejects_non_string_query_artifact(tmp_path) -> None:
    workspace = tmp_path / ".skillfabric"
    trace = workspace / "runs" / "bad-query"
    trace.mkdir(parents=True)
    (trace / "route.json").write_text(json.dumps(_route().to_dict()), encoding="utf-8")
    (trace / "query.json").write_text(json.dumps({"query": 123}), encoding="utf-8")

    with (
        patch("skillfabric.cli.plan_execution_package") as planner,
        pytest.raises(SystemExit, match="non-empty string query"),
    ):
        cli_main(
            [
                "plan",
                "--workspace",
                str(workspace),
                "--route-file",
                str(trace / "route.json"),
            ]
        )

    planner.assert_not_called()

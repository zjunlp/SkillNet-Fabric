from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from skillfabric import SkillFabric
from tests.support import build_fixture_workspace, sample_route


def test_build_forwards_workspace_and_env_file(tmp_path: Path) -> None:
    client = SkillFabric(workspace=tmp_path / "workspace", env_file=tmp_path / ".env")
    skills = tmp_path / "skills"
    with patch("skillfabric.api.build_workspace") as build:
        assert client.build(skills) is build.return_value
    config = build.call_args.args[0]
    assert config.skill_root == skills
    assert config.workspace == client.workspace.root
    assert config.llm_env_path == client.env_file


def test_route_forwards_backend_and_selection_budget() -> None:
    with patch("skillfabric.api.route_task") as route:
        SkillFabric().route("Extract KPIs", backend="codex", max_selected_skills=5)
    config = route.call_args.args[0]
    assert config.explorer_backend == "codex"
    assert config.max_selected_skills == 5


def test_route_rejects_boolean_budget_before_routing() -> None:
    with patch("skillfabric.api.route_task") as route, pytest.raises(ValueError):
        SkillFabric().route("Extract KPIs", max_selected_skills=True)
    route.assert_not_called()


def test_plan_reuses_route_and_preserves_original_task(tmp_path: Path) -> None:
    workspace = tmp_path / ".skillfabric"
    build_fixture_workspace(workspace)
    env = tmp_path / ".env"
    env.write_text("OPENAI_API_KEY=test-key\nOPENAI_BASE_URL=https://example.test/v1\n")
    query = "Extract financial KPIs from a PDF report"
    plan = "Use `skill:pdf-table-parser` to parse the PDF, then `skill:financial-kpi-extractor` to verify KPIs."
    with (
        patch("skillfabric.api.route_task") as route,
        patch(
            "skillfabric.planner.package.litellm_completion",
            return_value=json.dumps({"execution_prompt": plan}),
        ) as planner,
    ):
        result = SkillFabric(workspace, env).plan(query, route=sample_route())

    route.assert_not_called()
    planner.assert_called_once()
    assert result.prompt_path == result.root / "execution_prompt.md"
    prompt = result.prompt_path.read_text()
    assert query in prompt and plan in prompt


def test_plan_rejects_conflicting_route_inputs() -> None:
    client = SkillFabric()
    route = sample_route()
    with pytest.raises(TypeError, match="route and route_file"):
        client.plan("Extract KPIs", route=route, route_file="route.json")
    with pytest.raises(TypeError, match="routing options require"):
        client.plan("Extract KPIs", route=route, backend="codex")


@pytest.mark.parametrize(
    ("recorded", "message"),
    [("Another task", "differs from the route query"), (123, "non-empty string query")],
)
def test_plan_checks_saved_query(tmp_path: Path, recorded: object, message: str) -> None:
    trace = tmp_path / "runs" / "route-trace"
    trace.mkdir(parents=True)
    route_file = trace / "route.json"
    route_file.write_text(json.dumps(sample_route().to_dict()))
    (trace / "query.json").write_text(json.dumps({"query": recorded}))
    with pytest.raises(ValueError, match=message):
        SkillFabric(tmp_path).plan("Extract KPIs", route_file=route_file)


def test_plan_rejects_route_file_outside_workspace_runs(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="route_file must stay inside"):
        SkillFabric(tmp_path).plan(route_file=tmp_path / "external" / "route.json")

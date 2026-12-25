from __future__ import annotations

import json
from pathlib import Path

import pytest

from skillfabric_experiments.agentskillos.tasks import (
    AgentSkillOSTask,
    load_tasks,
    prepare_task_workspace,
    render_runtime_execution_prompt,
)


def test_loads_complete_task_fixture(tmp_path: Path) -> None:
    tasks_dir = tmp_path / "tasks"
    tasks_dir.mkdir()
    for index in range(30):
        (tasks_dir / f"task-{index:02d}.json").write_text(
            json.dumps(
                {
                    "task_id": f"task-{index:02d}",
                    "prompt": f"Create output {index}.",
                    "outputs": [f"output-{index}.txt"],
                }
            ),
            encoding="utf-8",
        )

    tasks = load_tasks(tasks_dir)

    assert len(tasks) == 30
    assert len({task.task_id for task in tasks}) == 30
    assert all(task.prompt for task in tasks)
    assert all(task.outputs for task in tasks)


@pytest.mark.parametrize(
    "outputs",
    [None, [], [""], [1], ["/tmp/output.txt"], ["../output.txt"]],
)
def test_task_loader_rejects_invalid_declared_outputs(tmp_path: Path, outputs: object) -> None:
    tasks_dir = tmp_path / "bench" / "tasks"
    tasks_dir.mkdir(parents=True)
    path = tasks_dir / "example.json"
    payload = {"task_id": "example", "prompt": "Create output.txt"}
    if outputs is not None:
        payload["outputs"] = outputs
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="outputs"):
        AgentSkillOSTask.from_file(path)


def test_runtime_prompt_declares_absolute_output_contract(tmp_path: Path) -> None:
    execution_root = tmp_path / "exec&root"
    output_dir = execution_root / "workspace"

    prompt = render_runtime_execution_prompt(
        "<original_task>Create outputs</original_task>",
        execution_root=execution_root,
        output_dir=output_dir,
        outputs=("answer.txt", "nested/report.json"),
    )

    assert f"<execution_root>{execution_root.parent}/exec&amp;root</execution_root>" in prompt
    assert (
        f"<output_directory>{execution_root.parent}/exec&amp;root/workspace</output_directory>"
        in prompt
    )
    assert "<required_output>answer.txt</required_output>" in prompt
    assert "<required_output>nested/report.json</required_output>" in prompt
    assert ".claude/skills contains runtime capabilities, not deliverables" in prompt
    assert ".env" not in prompt
    assert prompt.endswith("<original_task>Create outputs</original_task>")


@pytest.fixture
def runtime_prompt(tmp_path: Path) -> str:
    prompt = render_runtime_execution_prompt(
        "<original_task>Create output.txt</original_task>",
        execution_root=tmp_path,
        output_dir=tmp_path / "workspace",
        outputs=("output.txt",),
    )
    return " ".join(prompt.split())


def test_runtime_prompt_limits_fallback_to_observed_blockers(runtime_prompt: str) -> None:
    assert "runtime_contract first, original_task second, execution_plan third" in runtime_prompt
    assert "Use each Skill only for the role assigned" in runtime_prompt
    assert "Do not replace a usable planned Skill" in runtime_prompt
    assert "concrete execution-time blocker" in runtime_prompt
    assert "Only after observing such evidence" in runtime_prompt
    assert (
        "same task constraints, deliverables, acceptance criteria, and verification"
        in runtime_prompt
    )
    assert "reveal, copy, persist, or repurpose secrets" in runtime_prompt


def test_runtime_prompt_requires_final_verification(runtime_prompt: str) -> None:
    assert "after its final write" in runtime_prompt
    assert "open, render, execute, or recompute" in runtime_prompt
    assert "state exactly what remains unverified" in runtime_prompt


def test_runtime_prompt_has_no_benchmark_or_provider_special_cases(runtime_prompt: str) -> None:
    for marker in ("meme", "visual_creation_task", "openrouter"):
        assert marker not in runtime_prompt.lower()


def test_prepare_workspace_matches_official_input_layout(tmp_path: Path) -> None:
    data_dir = tmp_path / "task_data"
    data_dir.mkdir()
    (data_dir / "input.csv").write_text("value\n1\n", encoding="utf-8")
    task = AgentSkillOSTask(
        task_id="example",
        prompt="Analyze artifacts/input.csv",
        data_dir=data_dir,
    )

    prepare_task_workspace(task, tmp_path / "workspace")

    assert (tmp_path / "workspace" / "input.csv").is_file()
    assert not (tmp_path / "workspace" / "artifacts").exists()


def test_prepare_workspace_preserves_empty_input_directories(tmp_path: Path) -> None:
    data_dir = tmp_path / "task_data"
    (data_dir / "project" / "empty").mkdir(parents=True)
    task = AgentSkillOSTask(
        task_id="example",
        prompt="Inspect the project directory.",
        data_dir=data_dir,
    )

    prepare_task_workspace(task, tmp_path / "workspace")

    assert (tmp_path / "workspace" / "project" / "empty").is_dir()

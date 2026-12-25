from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest
from skillfabric.graph.semantic.models import EmbeddingRecord
from skillfabric.registry.scanner import scan_and_parse

from skillfabric_experiments.agentskillos.config import RunConfig
from skillfabric_experiments.agentskillos.runner import _load_terminal_result, run_experiment
from skillfabric_experiments.agentskillos.sdk import SdkExecutionResult, _result_metrics
from skillfabric_experiments.agentskillos.tasks import AgentSkillOSTask
from skillfabric_experiments.graph_build.large_scale.embedding_store import (
    write_binary_embedding_store,
)


class FakeRoute:
    selected_skill_ids: ClassVar[list[str]] = ["skill:algorithmic-art"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_skills": [
                {
                    "skill_id": "skill:algorithmic-art",
                    "name": "algorithmic-art",
                    "reason": "Creates the requested artifact",
                    "evidence": [],
                }
            ]
        }


class FakeFabric:
    def __init__(self, graph_workspace: Path) -> None:
        self.graph_workspace = graph_workspace
        self.route_calls = 0
        self.plan_calls = 0
        self.planner_usage_paths: list[Path] = []

    def route(self, query: str, **options: Any) -> FakeRoute:
        self.route_calls += 1
        assert query == "Create the requested output."
        assert options["max_selected_skills"] == 8
        assert options["explorer_max_attempts"] == 2
        assert options["explorer_retry_delay_seconds"] == 1.0
        assert options["explorer_model"] == "gpt-5.4-mini"
        assert options["explorer_reasoning_effort"] == "medium"
        explorer = self.graph_workspace / "runs" / options["trace_id"] / "explorer"
        explorer.mkdir(parents=True)
        (explorer / "usage.json").write_text('{"input_tokens": 4}\n')
        (explorer / "validation.json").write_text('{"valid": true}\n')
        return FakeRoute()

    def plan(self, query: str, **options: Any) -> SimpleNamespace:
        self.plan_calls += 1
        assert query == "Create the requested output."
        assert isinstance(options["route"], FakeRoute)
        assert options["planner_max_attempts"] == 2
        assert options["planner_retry_delay_seconds"] == 1.0
        assert options["llm_timeout_seconds"] == 0.0
        assert options["llm_model"] == "openai/responses/gpt-5.4-mini"
        assert options["llm_reasoning_effort"] == "medium"
        usage_log_path = Path(options["usage_log_path"])
        self.planner_usage_paths.append(usage_log_path)
        usage_log_path.parent.mkdir(parents=True, exist_ok=True)
        usage_log_path.write_text("", encoding="utf-8")
        package_root = Path(options["package_root"])
        package_root.mkdir(parents=True)
        (package_root / "execution_prompt.md").write_text(
            "Create output.txt in the current workspace.\n",
            encoding="utf-8",
        )
        return SimpleNamespace(root=package_root, estimated_prompt_tokens=123)


def _workspace(tmp_path: Path) -> Path:
    skill_root, _ = _fixture_inputs(tmp_path)
    skills = scan_and_parse(skill_root)
    workspace = tmp_path / "graph-workspace"
    (workspace / "graph").mkdir(parents=True)
    (workspace / "wiki").mkdir()
    (workspace / "wiki" / "skills" / "cards").mkdir(parents=True)
    (workspace / "wiki" / "skills" / "sources").mkdir(parents=True)
    (workspace / "wiki" / "workflows").mkdir()
    (workspace / "runs").mkdir()
    (workspace / "reports").mkdir()
    skill_count = len(skills)
    (workspace / "status.json").write_text(
        json.dumps({"state": "ready", "stage": "complete", "build_id": "test"}),
        encoding="utf-8",
    )
    (workspace / "graph" / "graph.json").write_text(
        json.dumps(
            {
                "build_id": "test",
                "nodes": [skill.to_dict() for skill in skills],
                "edges": [],
            }
        ),
        encoding="utf-8",
    )
    (workspace / "graph" / "registry.jsonl").write_text("", encoding="utf-8")
    (workspace / "graph" / "contracts.jsonl").write_text("", encoding="utf-8")
    (workspace / "graph" / "bm25.sqlite").write_bytes(b"sqlite")
    write_binary_embedding_store(
        workspace / "graph" / "embeddings.json",
        model_id="openai/bge-m3",
        dimension=1024,
        records=[
            EmbeddingRecord(
                key=f"skill:{skill.id}",
                skill_id=skill.id,
                kind="skill",
                field_name="",
                text_hash=skill.content_hash,
                vector=(1.0, *([0.0] * 1023)),
            )
            for skill in skills
        ],
    )
    (workspace / "wiki" / "index.md").write_text("# Wiki\n", encoding="utf-8")
    (workspace / "build_request.json").write_text(
        json.dumps(
            {
                "graph": "G_SR",
                "build_id": "test",
            }
        ),
        encoding="utf-8",
    )
    (workspace / "reports" / "build_summary.json").write_text(
        json.dumps(
            {
                "build_id": "test",
                "skill_count": skill_count,
                "edge_count": 0,
                "embedding": {
                    "model_id": "openai/bge-m3",
                    "dimension": 1024,
                },
            }
        ),
        encoding="utf-8",
    )
    (workspace / "reports" / "llm_usage.jsonl").write_text("", encoding="utf-8")
    return workspace


def _fixture_inputs(tmp_path: Path) -> tuple[Path, Path]:
    skill_root = tmp_path / "skill-seeds"
    tasks_dir = tmp_path / "tasks"
    names = ["algorithmic-art", *(f"fixture-skill-{index:02d}" for index in range(52))]
    for index, name in enumerate(names):
        skill_dir = skill_root / name
        skill_dir.mkdir(parents=True, exist_ok=True)
        (skill_dir / "SKILL.md").write_text(
            "---\n"
            f"name: {name}\n"
            f"description: Fixture capability {index}.\n"
            "---\n\n"
            f"# Fixture skill {index}\n",
            encoding="utf-8",
        )
    tasks_dir.mkdir(parents=True, exist_ok=True)
    (tasks_dir / "example.json").write_text("{}\n", encoding="utf-8")
    return skill_root, tasks_dir


def _fixture_config_paths(tmp_path: Path) -> dict[str, Path]:
    skill_root, tasks_dir = _fixture_inputs(tmp_path)
    return {"skill_root_path": skill_root, "tasks_dir_path": tasks_dir}


def _env_file(tmp_path: Path) -> Path:
    path = tmp_path / "runtime.env"
    path.write_text("MODEL=gpt-5.4-mini\n", encoding="utf-8")
    return path


def test_run_writes_publishable_results_and_standard_logs(tmp_path: Path, caplog) -> None:
    env_file = _env_file(tmp_path)
    config = RunConfig(
        tier="seeds",
        graph_workspace=_workspace(tmp_path),
        env_file=env_file,
        run_id="test-run",
        runs_root=tmp_path / "runs",
        model="gpt-5.4-mini",
        **_fixture_config_paths(tmp_path),
    )
    task = AgentSkillOSTask(
        task_id="example_task",
        prompt="Create the requested output.",
        outputs=("output.txt",),
    )
    fabric = FakeFabric(config.graph_workspace)
    build_usage_before = (config.graph_workspace / "reports" / "llm_usage.jsonl").read_bytes()
    caplog.set_level(logging.INFO, logger="skillfabric_experiments.agentskillos.runner")

    def fake_executor(prompt: str, **options: Any) -> SdkExecutionResult:
        execution_root = Path(options["execution_root"])
        workspace = execution_root / "workspace"
        assert "Create output.txt" in prompt
        assert str(execution_root) in prompt
        assert str(workspace) in prompt
        assert (execution_root / ".claude" / "skills" / "algorithmic-art" / "SKILL.md").is_file()
        runtime_env_file = execution_root / ".env"
        assert runtime_env_file.read_text(encoding="utf-8") == env_file.read_text(encoding="utf-8")
        assert runtime_env_file.stat().st_mode & 0o777 == 0o600
        (workspace / "output.txt").write_text("done\n", encoding="utf-8")
        return SdkExecutionResult(
            status="completed",
            metrics={"input_tokens": 10, "output_tokens": 5, "total_cost_usd": 0.01},
        )

    results = run_experiment(
        config,
        [task],
        fabric_factory=lambda **_options: fabric,
        executor=fake_executor,
    )

    task_root = config.run_root / task.task_id
    assert results[0].status == "completed"
    assert (task_root / "workspace" / "output.txt").is_file()
    assert not (task_root / "workspace" / ".claude").exists()
    assert (task_root / "route.json").is_file()
    assert (task_root / "route_artifacts" / "usage.json").is_file()
    assert (task_root / "execution_package" / "execution_prompt.md").is_file()
    assert list((config.graph_workspace / "runs").iterdir()) == []

    manifest = json.loads((config.run_root / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["run"] == {
        "id": "test-run",
        "benchmark": "AgentSkillOS",
        "method": "skillfabric",
        "condition": "seeds",
    }
    assert manifest["config"]["execution"]["model"] == "gpt-5.4-mini"
    assert manifest["config"]["execution"]["reasoning_effort"] == "medium"
    assert manifest["graph"] == {
        "build_id": "test",
        "graph": "G_A53",
        "skill_count": 53,
        "edge_count": 0,
        "embedding": {"model": "openai/bge-m3", "dimension": 1024},
    }
    assert manifest["dataset"]["task_ids"] == ["example_task"]
    assert manifest["config"]["routing"]["explorer_max_attempts"] == 2
    assert manifest["config"]["planning"]["timeout_seconds"] == 0.0
    assert manifest["config"]["planning"]["max_attempts"] == 2
    assert len(manifest["provenance"]["git_commit"]) == 40
    assert manifest["provenance"]["model_ids"] == ["gpt-5.4-mini"]
    assert manifest["provenance"]["software_versions"] == {
        "skillnet-fabric": "0.2.0",
        "skillfabric-experiments": "0.2.0",
    }
    assert manifest["provenance"]["config_sha256"].startswith("sha256:")
    assert "source" not in manifest
    assert manifest["status"] == {
        "state": "complete",
        "expected_tasks": 1,
        "completed_tasks": 1,
    }
    assert manifest["artifacts"] == {"summary": "summary.json"}
    serialized_manifest = json.dumps(manifest)
    assert "env_file" not in serialized_manifest
    assert "runtime_env" not in serialized_manifest

    result_payload = json.loads((task_root / "result.json").read_text(encoding="utf-8"))
    assert set(result_payload) == {
        "task_id",
        "status",
        "duration_seconds",
        "selected_skills",
        "error",
        "executor_retry_count",
        "usage",
    }
    assert result_payload["usage"]["route"]["input_tokens"] == 4.0
    assert result_payload["usage"]["executor"]["input_tokens"] == 10.0

    summary = json.loads((config.run_root / "summary.json").read_text(encoding="utf-8"))
    assert summary["run_id"] == "test-run"
    assert summary["tier"] == "seeds"
    assert summary["model"] == "gpt-5.4-mini"
    assert summary["tasks"] == {
        "total": 1,
        "completed": 1,
        "failed": 0,
        "executor_retries": 0,
    }
    assert summary["usage"]["executor"]["input_tokens"] == 10.0
    assert "run_started" in caplog.text
    assert "stage_completed task=example_task stage=executor attempt=1/2" in caplog.text
    assert "run_completed" in caplog.text
    assert fabric.planner_usage_paths == [task_root / "logs" / "planner_usage.jsonl"]
    assert (
        config.graph_workspace / "reports" / "llm_usage.jsonl"
    ).read_bytes() == build_usage_before


def test_executor_failure_retries_from_clean_workspace_and_reports_successful_usage(
    tmp_path: Path,
    caplog,
) -> None:
    env_file = _env_file(tmp_path)
    config = RunConfig(
        tier="seeds",
        graph_workspace=_workspace(tmp_path),
        env_file=env_file,
        model="gpt-5.4-mini",
        run_id="retry-executor",
        runs_root=tmp_path / "runs",
        executor_retries=1,
        executor_retry_delay_seconds=0,
        **_fixture_config_paths(tmp_path),
    )
    task = AgentSkillOSTask(
        task_id="retry_task",
        prompt="Create the requested output.",
        outputs=("output.txt",),
    )
    fabric = FakeFabric(config.graph_workspace)
    executor_calls = 0
    caplog.set_level(logging.INFO, logger="skillfabric_experiments.agentskillos.runner")

    def flaky_executor(prompt: str, **options: Any) -> SdkExecutionResult:
        nonlocal executor_calls
        executor_calls += 1
        execution_root = Path(options["execution_root"])
        workspace = execution_root / "workspace"
        assert "Create output.txt" in prompt
        if executor_calls == 1:
            (workspace / "partial.txt").write_text("discard me\n", encoding="utf-8")
            return SdkExecutionResult(
                status="failed",
                error="temporary SDK failure",
                metrics={"input_tokens": 7, "output_tokens": 2, "total_cost_usd": 0.01},
            )
        assert not (workspace / "partial.txt").exists()
        (workspace / "output.txt").write_text("done\n", encoding="utf-8")
        return SdkExecutionResult(
            status="completed",
            metrics={"input_tokens": 11, "output_tokens": 3, "total_cost_usd": 0.02},
        )

    result = run_experiment(
        config,
        [task],
        fabric_factory=lambda **_options: fabric,
        executor=flaky_executor,
    )[0]

    assert result.status == "completed"
    assert result.executor_retry_count == 1
    assert result.executor_usage == {
        "input_tokens": 11.0,
        "output_tokens": 3.0,
        "total_cost_usd": 0.02,
    }
    assert fabric.route_calls == 1
    assert fabric.plan_calls == 1
    assert executor_calls == 2
    assert "stage_retry task=retry_task stage=executor attempt=1/2" in caplog.text


def test_completed_executor_with_missing_outputs_uses_official_completed_status(
    tmp_path: Path,
) -> None:
    env_file = _env_file(tmp_path)
    config = RunConfig(
        tier="seeds",
        graph_workspace=_workspace(tmp_path),
        env_file=env_file,
        model="gpt-5.4-mini",
        run_id="missing-output",
        runs_root=tmp_path / "runs",
        executor_retries=1,
        executor_retry_delay_seconds=0,
        **_fixture_config_paths(tmp_path),
    )
    task = AgentSkillOSTask(
        task_id="missing_output_task",
        prompt="Create the requested output.",
        outputs=("output.txt",),
    )
    fabric = FakeFabric(config.graph_workspace)
    executor_calls = 0

    def executor(_prompt: str, **_options: Any) -> SdkExecutionResult:
        nonlocal executor_calls
        executor_calls += 1
        return SdkExecutionResult(status="completed", metrics={"input_tokens": 5})

    result = run_experiment(
        config,
        [task],
        fabric_factory=lambda **_options: fabric,
        executor=executor,
    )[0]

    workspace = config.run_root / task.task_id / "workspace"
    assert result.status == "completed"
    assert result.error is None
    assert result.executor_retry_count == 0
    assert executor_calls == 1
    assert workspace.is_dir()
    assert not (workspace / "output.txt").exists()


def test_route_failure_is_not_retried_by_the_experiment_harness(tmp_path: Path) -> None:
    env_file = _env_file(tmp_path)
    config = RunConfig(
        tier="seeds",
        graph_workspace=_workspace(tmp_path),
        env_file=env_file,
        model="gpt-5.4-mini",
        run_id="retry-route",
        runs_root=tmp_path / "runs",
        executor_retries=1,
        executor_retry_delay_seconds=0,
        **_fixture_config_paths(tmp_path),
    )
    task = AgentSkillOSTask(
        task_id="retry_route_task",
        prompt="Create the requested output.",
        outputs=("output.txt",),
    )

    class FlakyRouteFabric(FakeFabric):
        def route(self, query: str, **options: Any) -> FakeRoute:
            if self.route_calls == 0:
                self.route_calls += 1
                trace_root = self.graph_workspace / "runs" / options["trace_id"]
                explorer_root = trace_root / "explorer"
                explorer_root.mkdir(parents=True)
                (explorer_root / "closure.json").write_text(
                    '{"status": "route_failed", "attempts": [{"status": "failed"}]}\n',
                    encoding="utf-8",
                )
                raise RuntimeError("temporary route failure")
            return super().route(query, **options)

    fabric = FlakyRouteFabric(config.graph_workspace)

    def executor(_prompt: str, **options: Any) -> SdkExecutionResult:
        (Path(options["execution_root"]) / "workspace" / "output.txt").write_text(
            "done\n",
            encoding="utf-8",
        )
        return SdkExecutionResult(status="completed", metrics={"input_tokens": 5})

    result = run_experiment(
        config,
        [task],
        fabric_factory=lambda **_options: fabric,
        executor=executor,
    )[0]

    assert result.status == "failed"
    assert result.executor_retry_count == 0
    assert fabric.route_calls == 1
    assert fabric.plan_calls == 0
    failure_evidence = config.run_root / task.task_id / "route_artifacts" / "closure.json"
    assert failure_evidence.is_file()
    assert list((config.graph_workspace / "runs").iterdir()) == []


def test_planner_failure_is_not_retried_by_the_experiment_harness(tmp_path: Path) -> None:
    env_file = _env_file(tmp_path)
    config = RunConfig(
        tier="seeds",
        graph_workspace=_workspace(tmp_path),
        env_file=env_file,
        model="gpt-5.4-mini",
        run_id="retry-planner",
        runs_root=tmp_path / "runs",
        executor_retries=1,
        executor_retry_delay_seconds=0,
        **_fixture_config_paths(tmp_path),
    )
    task = AgentSkillOSTask(
        task_id="retry_planner_task",
        prompt="Create the requested output.",
        outputs=("output.txt",),
    )

    class FlakyPlannerFabric(FakeFabric):
        def plan(self, query: str, **options: Any) -> SimpleNamespace:
            if self.plan_calls == 0:
                self.plan_calls += 1
                raise RuntimeError("temporary planner failure")
            return super().plan(query, **options)

    fabric = FlakyPlannerFabric(config.graph_workspace)

    def executor(_prompt: str, **options: Any) -> SdkExecutionResult:
        (Path(options["execution_root"]) / "workspace" / "output.txt").write_text(
            "done\n",
            encoding="utf-8",
        )
        return SdkExecutionResult(status="completed", metrics={"input_tokens": 5})

    result = run_experiment(
        config,
        [task],
        fabric_factory=lambda **_options: fabric,
        executor=executor,
    )[0]

    assert result.status == "failed"
    assert result.executor_retry_count == 0
    assert fabric.route_calls == 1
    assert fabric.plan_calls == 1


def test_exhausted_executor_retry_does_not_report_an_unaccepted_attempt(tmp_path: Path) -> None:
    env_file = _env_file(tmp_path)
    config = RunConfig(
        tier="seeds",
        graph_workspace=_workspace(tmp_path),
        env_file=env_file,
        model="gpt-5.4-mini",
        run_id="failed-executor",
        runs_root=tmp_path / "runs",
        executor_retries=1,
        executor_retry_delay_seconds=0,
        **_fixture_config_paths(tmp_path),
    )
    task = AgentSkillOSTask(
        task_id="failed_executor_task",
        prompt="Create the requested output.",
        outputs=("output.txt",),
    )
    fabric = FakeFabric(config.graph_workspace)
    calls = 0

    def failed_executor(_prompt: str, **options: Any) -> SdkExecutionResult:
        nonlocal calls
        calls += 1
        (Path(options["execution_root"]) / "workspace" / "partial.txt").write_text(
            "discard me\n",
            encoding="utf-8",
        )
        return SdkExecutionResult(
            status="failed",
            error="temporary SDK failure",
            metrics={"input_tokens": calls * 5, "output_tokens": calls},
        )

    result = run_experiment(
        config,
        [task],
        fabric_factory=lambda **_options: fabric,
        executor=failed_executor,
    )[0]

    assert result.status == "failed"
    assert result.executor_retry_count == 1
    assert result.executor_usage is None
    assert calls == 2
    task_root = config.run_root / task.task_id
    payload = json.loads((task_root / "result.json").read_text(encoding="utf-8"))
    assert payload["status"] == "failed"
    assert payload["task_id"] == task.task_id
    workspace = task_root / "workspace"
    assert workspace.is_dir()
    assert list(workspace.iterdir()) == []
    assert not (workspace / ".claude").exists()


def test_executor_setup_or_invocation_exception_is_not_retried(tmp_path: Path) -> None:
    env_file = _env_file(tmp_path)
    config = RunConfig(
        tier="seeds",
        graph_workspace=_workspace(tmp_path),
        env_file=env_file,
        model="gpt-5.4-mini",
        run_id="executor-exception",
        runs_root=tmp_path / "runs",
        executor_retries=1,
        executor_retry_delay_seconds=0,
        **_fixture_config_paths(tmp_path),
    )
    task = AgentSkillOSTask(
        task_id="executor_exception_task",
        prompt="Create the requested output.",
    )
    fabric = FakeFabric(config.graph_workspace)
    calls = 0

    def failed_executor(_prompt: str, **_options: Any) -> SdkExecutionResult:
        nonlocal calls
        calls += 1
        raise ValueError("invalid local executor configuration")

    result = run_experiment(
        config,
        [task],
        fabric_factory=lambda **_options: fabric,
        executor=failed_executor,
    )[0]

    assert result.status == "failed"
    assert result.executor_retry_count == 0
    assert calls == 1


def test_executor_failure_result_redacts_credentials(tmp_path: Path) -> None:
    env_file = _env_file(tmp_path)
    config = RunConfig(
        tier="seeds",
        graph_workspace=_workspace(tmp_path),
        env_file=env_file,
        model="gpt-5.4-mini",
        run_id="redacted-executor-error",
        runs_root=tmp_path / "runs",
        **_fixture_config_paths(tmp_path),
    )
    task = AgentSkillOSTask(
        task_id="redacted_executor_task",
        prompt="Create the requested output.",
        outputs=("output.txt",),
    )
    secret = "test-secret-leak"

    def failed_executor(_prompt: str, **_options: Any) -> SdkExecutionResult:
        raise RuntimeError(
            f"OPENROUTER_API_KEY={secret} Authorization: Bearer {secret} --api-key {secret}"
        )

    result = run_experiment(
        config,
        [task],
        fabric_factory=lambda **_options: FakeFabric(config.graph_workspace),
        executor=failed_executor,
    )[0]

    serialized = json.dumps(result.to_dict())
    assert result.status == "failed"
    assert secret not in serialized
    assert "OPENROUTER_API_KEY=[redacted]" in serialized
    assert "Authorization: Bearer [redacted]" in serialized
    assert "--api-key [redacted]" in serialized


def test_terminal_failure_is_reused_without_rerunning_the_task(tmp_path: Path) -> None:
    env_file = _env_file(tmp_path)
    config = RunConfig(
        tier="seeds",
        graph_workspace=_workspace(tmp_path),
        env_file=env_file,
        model="gpt-5.4-mini",
        run_id="immutable-failure",
        runs_root=tmp_path / "runs",
        **_fixture_config_paths(tmp_path),
    )
    task = AgentSkillOSTask(
        task_id="failed_task",
        prompt="Create the requested output.",
        outputs=("output.txt",),
    )
    calls = 0

    def failed_executor(_prompt: str, **_options: Any) -> SdkExecutionResult:
        nonlocal calls
        calls += 1
        raise RuntimeError("terminal model failure")

    first = run_experiment(
        config,
        [task],
        fabric_factory=lambda **_options: FakeFabric(config.graph_workspace),
        executor=failed_executor,
    )[0]
    result_path = config.run_root / task.task_id / "result.json"
    original = result_path.read_bytes()
    original_manifest = (config.run_root / "run_manifest.json").read_bytes()

    second = run_experiment(
        config,
        [task],
        fabric_factory=lambda **_options: FakeFabric(config.graph_workspace),
        executor=lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("terminal failure must not be rerun")
        ),
    )[0]

    assert first.status == second.status == "failed"
    assert second.error == first.error
    assert calls == 1
    assert result_path.read_bytes() == original
    assert (config.run_root / "run_manifest.json").read_bytes() == original_manifest


def test_completed_run_is_reused_without_reopening_or_rewriting_it(tmp_path: Path) -> None:
    env_file = _env_file(tmp_path)
    config = RunConfig(
        tier="seeds",
        graph_workspace=_workspace(tmp_path),
        env_file=env_file,
        model="gpt-5.4-mini",
        run_id="immutable-completion",
        runs_root=tmp_path / "runs",
        **_fixture_config_paths(tmp_path),
    )
    task = AgentSkillOSTask(
        task_id="completed_task",
        prompt="Create the requested output.",
        outputs=("output.txt",),
    )

    def successful_executor(_prompt: str, **options: Any) -> SdkExecutionResult:
        (Path(options["execution_root"]) / "workspace" / "output.txt").write_text(
            "done\n",
            encoding="utf-8",
        )
        return SdkExecutionResult(status="completed", metrics={"input_tokens": 1})

    first = run_experiment(
        config,
        [task],
        fabric_factory=lambda **_options: FakeFabric(config.graph_workspace),
        executor=successful_executor,
    )[0]
    result_path = config.run_root / task.task_id / "result.json"
    original_result = result_path.read_bytes()
    manifest_path = config.run_root / "run_manifest.json"
    original_manifest = manifest_path.read_bytes()

    second = run_experiment(
        config,
        [task],
        fabric_factory=lambda **_options: FakeFabric(config.graph_workspace),
        executor=lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("completed task must not be rerun")
        ),
    )[0]

    assert first.status == second.status == "completed"
    assert result_path.read_bytes() == original_result
    assert manifest_path.read_bytes() == original_manifest


def test_interrupted_task_without_terminal_result_is_restarted_cleanly(tmp_path: Path) -> None:
    env_file = _env_file(tmp_path)
    config = RunConfig(
        tier="seeds",
        graph_workspace=_workspace(tmp_path),
        env_file=env_file,
        model="gpt-5.4-mini",
        run_id="interrupted-task",
        runs_root=tmp_path / "runs",
        **_fixture_config_paths(tmp_path),
    )
    task = AgentSkillOSTask(
        task_id="interrupted_task",
        prompt="Create the requested output.",
        outputs=("output.txt",),
    )
    stale_file = config.run_root / task.task_id / "workspace" / "partial.txt"
    stale_file.parent.mkdir(parents=True)
    stale_file.write_text("interrupted\n", encoding="utf-8")

    def successful_executor(_prompt: str, **options: Any) -> SdkExecutionResult:
        execution_root = Path(options["execution_root"])
        assert not (execution_root / "workspace" / "partial.txt").exists()
        (execution_root / "workspace" / "output.txt").write_text("done\n", encoding="utf-8")
        return SdkExecutionResult(status="completed", metrics={"input_tokens": 1})

    result = run_experiment(
        config,
        [task],
        fabric_factory=lambda **_options: FakeFabric(config.graph_workspace),
        executor=successful_executor,
    )[0]

    assert result.status == "completed"
    assert not stale_file.exists()
    assert (config.run_root / task.task_id / "result.json").is_file()


def test_failed_task_can_only_be_run_again_under_a_new_run_id(tmp_path: Path) -> None:
    env_file = _env_file(tmp_path)
    graph_workspace = _workspace(tmp_path)
    shared = {
        "tier": "seeds",
        "graph_workspace": graph_workspace,
        "env_file": env_file,
        "model": "gpt-5.4-mini",
        "runs_root": tmp_path / "runs",
        **_fixture_config_paths(tmp_path),
    }
    task = AgentSkillOSTask(
        task_id="new_run_task",
        prompt="Create the requested output.",
        outputs=("output.txt",),
    )
    original_config = RunConfig(run_id="failed-run", **shared)

    first = run_experiment(
        original_config,
        [task],
        fabric_factory=lambda **_options: FakeFabric(graph_workspace),
        executor=lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("failed")),
    )[0]

    new_config = RunConfig(run_id="replacement-run", **shared)

    def successful_executor(_prompt: str, **options: Any) -> SdkExecutionResult:
        (Path(options["execution_root"]) / "workspace" / "output.txt").write_text(
            "done\n",
            encoding="utf-8",
        )
        return SdkExecutionResult(status="completed", metrics={"input_tokens": 1})

    second = run_experiment(
        new_config,
        [task],
        fabric_factory=lambda **_options: FakeFabric(graph_workspace),
        executor=successful_executor,
    )[0]

    assert first.status == "failed"
    assert second.status == "completed"
    assert (original_config.run_root / task.task_id / "result.json").is_file()
    assert (new_config.run_root / task.task_id / "result.json").is_file()


def test_sdk_result_uses_current_usage_fields() -> None:
    message = SimpleNamespace(
        duration_ms=100,
        total_cost_usd=0.25,
        num_turns=3,
        is_error=False,
        subtype="success",
        usage={
            "input_tokens": 1000,
            "output_tokens": 250,
            "cache_creation_input_tokens": 50,
            "cache_read_input_tokens": 400,
        },
    )

    metrics = _result_metrics(message)

    assert metrics["input_tokens"] == 1000
    assert metrics["output_tokens"] == 250
    assert metrics["cache_creation_input_tokens"] == 50
    assert metrics["cache_read_input_tokens"] == 400


def test_completed_result_must_match_task_directory(tmp_path: Path) -> None:
    path = tmp_path / "result.json"
    path.write_text(
        json.dumps(
            {
                "task_id": "another_task",
                "status": "completed",
                "duration_seconds": 1.0,
                "selected_skills": [],
                "error": None,
                "executor_retry_count": 0,
                "usage": {"route": {}, "planner": {}, "executor": {}},
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="does not match"):
        _load_terminal_result(path, expected_task_id="expected_task")

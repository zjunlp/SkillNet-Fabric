from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from skillfabric_experiments.skillrouter.capabilities import PreflightReport
from skillfabric_experiments.skillrouter.config import RunConfig
from skillfabric_experiments.skillrouter.methods.base import MethodContext
from skillfabric_experiments.skillrouter.methods.skillfabric import SkillFabricMethod
from skillfabric_experiments.skillrouter.models import (
    BenchmarkTask,
    CapabilityReport,
    RouteRequest,
)


def _config(tmp_path: Path, *, budget: int = 5) -> RunConfig:
    return RunConfig(
        budget=budget,
        repetition=4,
        graph_workspace=tmp_path / "graph",
        env_file=tmp_path / ".env",
        codex_bin=tmp_path / "codex",
        runs_root=tmp_path / "runs",
        data_root=tmp_path / "data",
        identity_root=tmp_path / "identities",
        model="current-model",
        reasoning_effort="high",
        timeout_seconds=600,
        max_attempts=3,
        retry_delay_seconds=0,
        seed_limit=20,
        expanded_limit=200,
        max_depth=3,
    )


def _request(config: RunConfig) -> RouteRequest:
    return RouteRequest(
        run_id=config.run_id,
        trace_id="trace-task-a",
        task=BenchmarkTask(task_id="task-a", instruction_text="Route this task."),
        budget=config.budget,
    )


class _Route:
    selected_skill_ids = ("skill:first", "skill:second")

    def to_dict(self) -> dict[str, Any]:
        return {"selected_skill_ids": list(self.selected_skill_ids)}


class _Fabric:
    def __init__(self, graph_workspace: Path) -> None:
        self.graph_workspace = graph_workspace
        self.calls: list[dict[str, Any]] = []

    def route(self, **kwargs: Any) -> _Route:
        self.calls.append(kwargs)
        explorer = self.graph_workspace / "runs" / kwargs["trace_id"] / "explorer"
        explorer.mkdir(parents=True)
        (explorer / "usage.json").write_text(
            json.dumps({"total_tokens": 12}),
            encoding="utf-8",
        )
        (explorer / "closure.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "status": "completed",
                    "outcome": "completed_nonempty",
                    "winning_attempt": 1,
                    "attempts": [
                        {
                            "attempt": 1,
                            "status": "completed",
                            "duration_seconds": 0.5,
                            "usage": {"total_tokens": 12},
                            "cost_usd": None,
                            "error_class": None,
                            "sanitized_error": None,
                            "artifact_paths": [],
                        }
                    ],
                    "aggregate_usage": {"total_tokens": 12},
                }
            ),
            encoding="utf-8",
        )
        return _Route()


class _RecoverableError(RuntimeError):
    __skillfabric_recoverable_route_failure__ = True


class _FailingFabric:
    def route(self, **_kwargs: Any) -> None:
        raise _RecoverableError("current route failed")


def _method(
    config: RunConfig,
    fabric: Any,
) -> tuple[SkillFabricMethod, list[dict[str, Any]]]:
    backend_calls: list[dict[str, Any]] = []

    def backend_factory(**kwargs: Any) -> object:
        backend_calls.append(kwargs)
        return object()

    return (
        SkillFabricMethod(
            config,
            fabric_factory=lambda **_kwargs: fabric,
            backend_factory=backend_factory,
            clock=iter((10.0, 10.5)).__next__,
        ),
        backend_calls,
    )


def test_metadata_and_preflight_reflect_current_configuration(tmp_path: Path) -> None:
    config = _config(tmp_path)
    method, _ = _method(config, _Fabric(config.graph_workspace))
    preflight = PreflightReport(
        data_report={"scored_tasks": 2},
        identity_report={"source_identities": 3},
        graph_report={"build_id": "current"},
        capability=CapabilityReport(capable=True),
    )

    metadata = method.metadata()
    capability = method.preflight(MethodContext(config=config, preflight_report=preflight))

    assert metadata.model == "current-model"
    assert metadata.reasoning_effort == "high"
    assert metadata.details["seed_limit"] == 20
    assert metadata.details["expanded_limit"] == 200
    assert metadata.details["max_depth"] == 3
    assert capability.capable is True


def test_route_calls_current_public_api_and_preserves_trace_artifacts(tmp_path: Path) -> None:
    config = _config(tmp_path)
    fabric = _Fabric(config.graph_workspace)
    method, backend_calls = _method(config, fabric)

    result = method.route(_request(config), tmp_path / "artifacts")

    assert result.status == "completed_nonempty"
    assert result.graph_skill_ids == ("skill:first", "skill:second")
    assert result.usage == {"total_tokens": 12}
    assert result.attempts[0].duration_seconds == 0.5
    assert "execution_contract" not in backend_calls[0]
    assert backend_calls[0]["codex_bin"] == config.codex_bin
    assert fabric.calls[0]["seed_limit"] == 20
    assert fabric.calls[0]["expanded_limit"] == 200
    assert fabric.calls[0]["max_depth"] == 3
    assert not (config.graph_workspace / "runs" / "trace-task-a").exists()
    assert (
        tmp_path
        / "artifacts"
        / "attempts"
        / "attempt-01"
        / "route_trace"
        / "explorer"
        / "closure.json"
    ).is_file()


def test_recoverable_failure_returns_a_sanitized_terminal_result(tmp_path: Path) -> None:
    config = _config(tmp_path)
    method, _ = _method(config, _FailingFabric())

    result = method.route(_request(config), tmp_path / "artifacts")

    assert result.status == "route_failed"
    assert result.error_class == "_RecoverableError"
    assert result.sanitized_error == "current route failed"
    assert result.attempts[0].status == "failed"

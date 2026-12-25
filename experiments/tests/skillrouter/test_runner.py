from __future__ import annotations

import json
from pathlib import Path

from skillfabric_experiments.skillrouter.capabilities import PreflightReport
from skillfabric_experiments.skillrouter.config import RunConfig
from skillfabric_experiments.skillrouter.data import canonical_json_sha256
from skillfabric_experiments.skillrouter.identity import IdentityMap, IdentityReport
from skillfabric_experiments.skillrouter.methods.base import MethodContext
from skillfabric_experiments.skillrouter.models import (
    AttemptRecord,
    BenchmarkTask,
    CapabilityReport,
    MethodMetadata,
    MethodRouteResult,
    RouteRequest,
)
from skillfabric_experiments.skillrouter.runner import PreparedRun, prepare_run, run_prepared

_GRAPH_ID = "skill:first-0000000000000001"
_SOURCE_ID = "pool/first"
_TASKS = (
    BenchmarkTask(task_id="task-a", instruction_text="Route A."),
    BenchmarkTask(task_id="task-b", instruction_text="Route B."),
)


def _identity_map() -> IdentityMap:
    payload = {
        "base_index_records": 1,
        "gold_index_records": 0,
        "index_records": 1,
        "unique_content_hashes": 1,
        "graph_ids": 1,
        "source_identities": 1,
        "hard_pool_ids": 1,
        "complete_hard_pool_closure": True,
        "base_index_sha256": "1" * 64,
        "gold_index_sha256": "2" * 64,
        "manifests_sha256": "3" * 64,
        "mapping_sha256": "4" * 64,
    }
    report = IdentityReport(
        **payload,
        snapshot_sha256=canonical_json_sha256(payload),
    )
    return IdentityMap(
        graph_to_source={_GRAPH_ID: _SOURCE_ID},
        source_to_graph={_SOURCE_ID: _GRAPH_ID},
        content_hash_by_graph_id={_GRAPH_ID: "a" * 64},
        report=report,
    )


def _config(tmp_path: Path, *, condition: str = "main") -> RunConfig:
    return RunConfig(
        budget=7,
        repetition=4,
        method="skillsvote",
        graph_workspace=None,
        env_file=tmp_path / ".env",
        codex_bin=tmp_path / "codex",
        runs_root=tmp_path / "runs",
        data_root=tmp_path / "data",
        identity_root=tmp_path / "identities",
        condition=condition,
        parallel=2,
    )


def _preflight(identities: IdentityMap) -> PreflightReport:
    return PreflightReport(
        data_report={"scored_tasks": len(_TASKS)},
        identity_report=identities.report.to_dict(),
        graph_report=None,
        capability=CapabilityReport(capable=True),
    )


class _Method:
    def __init__(self, *, route_enabled: bool = True) -> None:
        self.route_enabled = route_enabled
        self.calls: list[str] = []

    def metadata(self) -> MethodMetadata:
        return MethodMetadata(
            method="skillsvote",
            model="gpt-5.6-terra",
            reasoning_effort="medium",
            details={"requires_graph": False},
        )

    def preflight(self, context: MethodContext) -> CapabilityReport:
        assert context.preflight_report.ready
        return CapabilityReport(capable=True)

    def route(self, request: RouteRequest, artifact_root: Path) -> MethodRouteResult:
        del artifact_root
        if not self.route_enabled:
            raise AssertionError("completed tasks must be resumed")
        self.calls.append(request.task.task_id)
        selected = (_GRAPH_ID,) if request.task.task_id == "task-a" else ()
        return MethodRouteResult(
            method="skillsvote",
            budget=request.budget,
            status="completed_nonempty" if selected else "completed_empty",
            raw_items=selected,
            native_items=selected,
            graph_skill_ids=selected,
            invalid_items=(),
            selected_count=len(selected),
            attempts=(
                AttemptRecord(
                    attempt=1,
                    status="completed",
                    duration_seconds=0.01,
                    usage={"total_tokens": 1},
                ),
            ),
            latency=0.01,
            usage={"total_tokens": 1},
            cost=None,
        )


def _prepared(
    tmp_path: Path,
    method: _Method,
    *,
    condition: str = "main",
) -> PreparedRun:
    identities = _identity_map()
    return PreparedRun(
        config=_config(tmp_path, condition=condition),
        tasks=_TASKS,
        identity_map=identities,
        method=method,
        method_metadata=method.metadata(),
        preflight_report=_preflight(identities),
        capability=CapabilityReport(capable=True),
    )


def test_prepare_run_uses_injected_current_inputs_without_runtime_lock(tmp_path: Path) -> None:
    identities = _identity_map()
    method = _Method()

    prepared = prepare_run(
        _config(tmp_path),
        preflight_runner=lambda _config: _preflight(identities),
        method_factory=lambda _name, _config: method,
        tasks_loader=lambda: _TASKS,
        identity_loader=lambda: identities,
    )

    assert prepared.tasks == _TASKS
    assert prepared.method is method
    assert prepared.preflight_report.graph_report is None


def test_run_publishes_current_manifest_and_resumes_terminal_tasks(tmp_path: Path) -> None:
    method = _Method()
    first = run_prepared(_prepared(tmp_path, method))

    manifest = json.loads((first.run_root / "run_manifest.json").read_text(encoding="utf-8"))
    assert sorted(method.calls) == ["task-a", "task-b"]
    assert first.predictions == {"task-a": (_SOURCE_ID,), "task-b": ()}
    assert "source" not in manifest
    assert manifest["status"]["state"] == "complete"
    assert len(manifest["provenance"]["git_commit"]) == 40
    assert manifest["provenance"]["model_ids"] == ["gpt-5.6-terra"]
    assert manifest["provenance"]["config_sha256"].startswith("sha256:")

    from skillfabric_experiments.skillrouter.artifacts import load_terminal_result
    from skillfabric_experiments.skillrouter.experiment import export_task

    source = first.run_root / "tasks/task-a"
    target = tmp_path / "public/tasks/task-a"
    trace = source / "attempts/attempt-01/route_trace"
    attempt = trace / "explorer/attempts/attempt-01"
    attempt.mkdir(parents=True)
    (attempt / "prompt.json").write_text("{}")
    (trace / "route.json").write_text("{}")
    export_task(source, target)
    public = load_terminal_result(target / "result.json", expected_task_id="task-a")
    assert public.method_artifacts == ("route.json",)
    assert public.attempts[0].artifact_paths == ("explorer/attempts/attempt-01/prompt.json",)
    assert public.prediction_ids == (_SOURCE_ID,)

    resumed_method = _Method(route_enabled=False)
    resumed = run_prepared(_prepared(tmp_path, resumed_method))

    assert resumed.executed_count == 0
    assert resumed.resumed_count == 2
    assert resumed_method.calls == []


def test_manifest_records_the_configured_analysis_condition(tmp_path: Path) -> None:
    outcome = run_prepared(
        _prepared(
            tmp_path,
            _Method(),
            condition="localization-L100",
        )
    )

    manifest = json.loads((outcome.run_root / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["run"]["condition"] == "localization-L100"

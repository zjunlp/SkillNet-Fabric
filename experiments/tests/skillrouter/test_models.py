from __future__ import annotations

import importlib
from dataclasses import FrozenInstanceError

import pytest

from skillfabric_experiments.skillrouter.models import (
    ArtifactManifestEntry,
    AttemptRecord,
    BenchmarkTask,
    CapabilityBlocker,
    CapabilityReport,
    MethodMetadata,
    MethodRouteResult,
    RouteRequest,
    TerminalResult,
)


def _attempt(*, attempt: int = 1, status: str = "completed") -> AttemptRecord:
    failed = status == "failed"
    return AttemptRecord(
        attempt=attempt,
        status=status,  # type: ignore[arg-type]
        duration_seconds=1.25,
        usage={"input_tokens": 10, "nested": {"cached": False}},
        cost=0.05,
        error_class="TimeoutError" if failed else None,
        sanitized_error="route timed out" if failed else None,
        artifact_paths=(f"attempts/{attempt:02d}/usage.json",),
    )


def _route_result(
    *,
    status: str = "completed_nonempty",
    raw_items: tuple[str, ...] | None = None,
    native_items: tuple[str, ...] | None = None,
    graph_skill_ids: tuple[str, ...] | None = None,
    invalid_items: tuple[str, ...] = (),
    selected_count: int | None = None,
    attempts: tuple[AttemptRecord, ...] | None = None,
    latency: float = 1.5,
    usage: object = None,
    cost: float | None = 0.05,
) -> MethodRouteResult:
    failed = status == "route_failed"
    if native_items is None:
        native_items = () if status != "completed_nonempty" else ("native:first", "native:second")
    if raw_items is None:
        raw_items = (*native_items, *invalid_items)
    if graph_skill_ids is None:
        graph_skill_ids = tuple(f"skill:graph-{index}" for index in range(len(native_items)))
    if selected_count is None:
        selected_count = len(native_items)
    return MethodRouteResult(
        method="skillfabric",
        budget=5,
        status=status,  # type: ignore[arg-type]
        raw_items=raw_items,
        native_items=native_items,
        graph_skill_ids=graph_skill_ids,
        invalid_items=invalid_items,
        selected_count=selected_count,
        attempts=attempts
        if attempts is not None
        else (_attempt(status="failed" if failed else "completed"),),
        latency=latency,
        usage={"input_tokens": 10} if usage is None else usage,  # type: ignore[arg-type]
        cost=cost,
        error_class="RouteError" if failed else None,
        sanitized_error="routing failed" if failed else None,
        method_artifacts=("route/selection.json",),
    )


def _artifact_manifest() -> tuple[ArtifactManifestEntry, ...]:
    return (
        ArtifactManifestEntry(
            path="attempts/01/usage.json",
            kind="file",
            size_bytes=10,
            sha256="a" * 64,
        ),
        ArtifactManifestEntry(
            path="route/selection.json",
            kind="file",
            size_bytes=20,
            sha256="b" * 64,
        ),
    )


def test_benchmark_task_is_route_only_and_strict() -> None:
    task = BenchmarkTask(task_id="task-1", instruction_text="Find the right skills.")

    assert task.to_dict() == {
        "schema_version": 1,
        "task_id": "task-1",
        "instruction_text": "Find the right skills.",
    }
    assert BenchmarkTask.from_dict(task.to_dict()) == task
    with pytest.raises(ValueError, match="canonical fields"):
        BenchmarkTask.from_dict({**task.to_dict(), "gold": ["skill:secret"]})
    with pytest.raises(FrozenInstanceError):
        task.task_id = "changed"  # type: ignore[misc]


def test_route_request_round_trip_never_serializes_labels() -> None:
    request = RouteRequest(
        run_id="run-01",
        trace_id="run-01-task-1",
        task=BenchmarkTask(task_id="task-1", instruction_text="Route this."),
        budget=5,
    )

    payload = request.to_dict()

    assert RouteRequest.from_dict(payload) == request
    assert set(payload) == {"schema_version", "run_id", "trace_id", "task", "budget"}
    serialized = repr(payload)
    assert "gold" not in serialized
    assert "relevance" not in serialized
    assert "task_type" not in serialized


def test_terminal_result_accepts_configurable_run_ids() -> None:
    request = RouteRequest(
        run_id="run-42",
        trace_id="run-42-task-1",
        task=BenchmarkTask(task_id="task-1", instruction_text="Route this."),
        budget=5,
    )

    terminal = TerminalResult.from_method_result(
        request=request,
        method_metadata=MethodMetadata(
            method="skillfabric",
            model="custom-model",
            reasoning_effort="high",
        ),
        capability=CapabilityReport(capable=True),
        result=_route_result(),
        prediction_ids=("pool/first", "pool/second"),
        artifact_manifest=_artifact_manifest(),
    )

    assert TerminalResult.from_dict(terminal.to_dict()) == terminal
    assert terminal.run_id == "run-42"


@pytest.mark.parametrize("version", [0, 2, True, "1"])
def test_schema_version_is_fixed(version: object) -> None:
    payload = BenchmarkTask(task_id="task-1", instruction_text="Route this.").to_dict()
    payload["schema_version"] = version

    with pytest.raises(ValueError, match="schema_version"):
        BenchmarkTask.from_dict(payload)


def test_schema_version_rejects_float_equal_to_one() -> None:
    payload = BenchmarkTask(task_id="task-1", instruction_text="Route this.").to_dict()
    payload["schema_version"] = 1.0

    with pytest.raises(ValueError, match="schema_version"):
        BenchmarkTask.from_dict(payload)


def test_method_metadata_requires_json_safe_details() -> None:
    metadata = MethodMetadata(
        method="skillfabric",
        model="gpt-5.6-terra",
        reasoning_effort="medium",
        details={"graph": {"build_id": "build-1"}, "depth": 2},
    )

    assert MethodMetadata.from_dict(metadata.to_dict()) == metadata
    with pytest.raises(ValueError, match="JSON-safe"):
        MethodMetadata(
            method="skillfabric",
            model="gpt-5.6-terra",
            reasoning_effort="medium",
            details={"bad": float("nan")},
        )


def test_public_json_freeze_and_copy_helpers_are_strict_and_detached() -> None:
    models = importlib.import_module("skillfabric_experiments.skillrouter.models")
    source = {"nested": {"items": [1, {"cached": False}]}}

    frozen = models.freeze_json_object(source, "payload")
    copied = models.copy_json_object(frozen, "payload")
    source["nested"]["items"].append(2)
    copied["nested"]["items"].append(3)

    assert frozen["nested"]["items"] == (1, {"cached": False})
    assert copied == {"nested": {"items": [1, {"cached": False}, 3]}}
    with pytest.raises(TypeError):
        frozen["nested"]["items"][1]["cached"] = True
    with pytest.raises(ValueError, match="JSON-safe"):
        models.freeze_json_object({"bad": {1, 2}}, "payload")


def test_nested_details_and_usage_are_deeply_immutable_with_mutable_exports() -> None:
    nested = {"nested": {"items": [1, {"cached": False}]}}
    metadata = MethodMetadata(
        method="skillfabric",
        model="gpt-5.6-terra",
        reasoning_effort="medium",
        details=nested,
    )
    blocker = CapabilityBlocker(
        code="blocked",
        message="Synthetic blocker.",
        details=nested,
    )
    capability = CapabilityReport(
        capable=False,
        blockers=(blocker,),
        details=nested,
    )
    attempt = AttemptRecord(
        attempt=1,
        status="completed",
        duration_seconds=0.1,
        usage=nested,
        artifact_paths=("attempts/01/usage.json",),
    )
    route = _route_result(attempts=(attempt,), usage=nested)
    terminal = TerminalResult.from_method_result(
        request=RouteRequest(
            run_id="run-01",
            trace_id="trace-1",
            task=BenchmarkTask(task_id="task-1", instruction_text="Route this."),
            budget=5,
        ),
        method_metadata=metadata,
        capability=CapabilityReport(capable=True, details=nested),
        result=route,
        prediction_ids=("pool/first", "pool/second"),
        artifact_manifest=_artifact_manifest(),
    )

    records = (
        (metadata, "details"),
        (blocker, "details"),
        (capability, "details"),
        (attempt, "usage"),
        (route, "usage"),
        (terminal, "usage"),
    )
    for record, field_name in records:
        frozen = getattr(record, field_name)
        assert frozen["nested"]["items"] == (1, {"cached": False})
        with pytest.raises(TypeError):
            frozen["added"] = True
        with pytest.raises(TypeError):
            frozen["nested"]["changed"] = True

        exported = record.to_dict()[field_name]
        exported["nested"]["items"].append("mutable")
        assert frozen["nested"]["items"] == (1, {"cached": False})


def test_capability_report_is_consistent_with_blockers() -> None:
    blocker = CapabilityBlocker(
        code="missing-runtime",
        message="The runtime lock is missing.",
        details={"required": True},
    )
    report = CapabilityReport(capable=False, blockers=(blocker,), details={"checked": 3})

    assert CapabilityReport.from_dict(report.to_dict()) == report
    with pytest.raises(ValueError, match="capable"):
        CapabilityReport(capable=True, blockers=(blocker,))
    with pytest.raises(ValueError, match="blocker"):
        CapabilityReport(capable=False)


def test_attempt_record_enforces_error_and_artifact_contracts() -> None:
    assert AttemptRecord.from_dict(_attempt().to_dict()) == _attempt()
    with pytest.raises(ValueError, match="error_class"):
        AttemptRecord(
            attempt=1,
            status="completed",
            duration_seconds=1,
            error_class="UnexpectedError",
            sanitized_error="must not be present",
        )
    with pytest.raises(ValueError, match="sanitized_error"):
        AttemptRecord(attempt=1, status="failed", duration_seconds=1)
    with pytest.raises(ValueError, match="relative"):
        AttemptRecord(
            attempt=1,
            status="completed",
            duration_seconds=1,
            artifact_paths=("/tmp/private.json",),
        )


@pytest.mark.parametrize(
    "bad_path",
    [
        "attempts/bad\0name.json",
        "attempts/bad\nname.json",
        "attempts/bad\tname.json",
        "attempts/bad\u200bname.json",
    ],
)
def test_artifact_path_fields_reject_unicode_control_and_format_characters(
    bad_path: str,
) -> None:
    with pytest.raises(ValueError, match="relative"):
        AttemptRecord(
            attempt=1,
            status="completed",
            duration_seconds=1,
            artifact_paths=(bad_path,),
        )

    payload = _route_result().to_dict()
    payload["method_artifacts"] = [bad_path]

    with pytest.raises(ValueError, match="relative"):
        MethodRouteResult.from_dict(payload)


def test_attempt_record_rejects_collection_status_as_value_error() -> None:
    with pytest.raises(ValueError, match="status"):
        AttemptRecord(
            attempt=1,
            status=[],  # type: ignore[arg-type]
            duration_seconds=1,
        )

    payload = _attempt().to_dict()
    payload["status"] = []

    with pytest.raises(ValueError, match="status"):
        AttemptRecord.from_dict(payload)


def test_direct_integer_accounting_values_round_trip_as_canonical_floats() -> None:
    attempt = AttemptRecord(
        attempt=1,
        status="completed",
        duration_seconds=1,
        cost=2,
    )
    method_result = _route_result(
        attempts=(attempt,),
        latency=3,
        cost=4,
    )
    terminal_result = TerminalResult(
        run_id="run-01",
        trace_id="trace-1",
        task_id="task-1",
        method_metadata=MethodMetadata(
            method="skillfabric",
            model="gpt-5.6-terra",
            reasoning_effort="medium",
        ),
        capability=CapabilityReport(capable=True),
        budget=method_result.budget,
        status=method_result.status,
        raw_items=method_result.raw_items,
        native_items=method_result.native_items,
        graph_skill_ids=method_result.graph_skill_ids,
        prediction_ids=("pool/first", "pool/second"),
        invalid_items=method_result.invalid_items,
        selected_count=method_result.selected_count,
        attempts=method_result.attempts,
        latency=5,
        usage={},
        cost=6,
    )

    attempt_payload = attempt.to_dict()
    method_payload = method_result.to_dict()
    terminal_payload = terminal_result.to_dict()

    assert (attempt.duration_seconds, attempt.cost) == (1.0, 2.0)
    assert (method_result.latency, method_result.cost) == (3.0, 4.0)
    assert (terminal_result.latency, terminal_result.cost) == (5.0, 6.0)
    assert type(attempt.duration_seconds) is float
    assert type(attempt.cost) is float
    assert type(method_result.latency) is float
    assert type(method_result.cost) is float
    assert type(terminal_result.latency) is float
    assert type(terminal_result.cost) is float
    assert type(attempt_payload["duration_seconds"]) is float
    assert type(attempt_payload["cost"]) is float
    assert type(method_payload["latency"]) is float
    assert type(method_payload["cost"]) is float
    assert type(terminal_payload["latency"]) is float
    assert type(terminal_payload["cost"]) is float
    assert (attempt_payload["duration_seconds"], attempt_payload["cost"]) == (1.0, 2.0)
    assert (method_payload["latency"], method_payload["cost"]) == (3.0, 4.0)
    assert (terminal_payload["latency"], terminal_payload["cost"]) == (5.0, 6.0)
    restored_attempt = AttemptRecord.from_dict(attempt_payload)
    restored_method = MethodRouteResult.from_dict(method_payload)
    restored_terminal = TerminalResult.from_dict(terminal_payload)
    assert restored_attempt == attempt
    assert restored_method == method_result
    assert restored_terminal == terminal_result
    assert restored_attempt.to_dict() == attempt_payload
    assert restored_method.to_dict() == method_payload
    assert restored_terminal.to_dict() == terminal_payload


@pytest.mark.parametrize(
    ("status", "items", "count", "error_class", "sanitized_error", "match"),
    [
        ("completed_nonempty", (), 0, None, None, "nonempty"),
        ("completed_empty", ("skill:first",), 1, None, None, "empty"),
        ("route_failed", (), 0, None, None, "error_class"),
        ("route_failed", ("skill:first",), 1, "RouteError", "failed", "native_items"),
        ("completed_nonempty", ("skill:first",), 0, None, None, "selected_count"),
        (
            "completed_nonempty",
            tuple(f"skill:{index}" for index in range(6)),
            6,
            None,
            None,
            "budget",
        ),
    ],
)
def test_method_route_result_enforces_terminal_outcome_invariants(
    status: str,
    items: tuple[str, ...],
    count: int,
    error_class: str | None,
    sanitized_error: str | None,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        MethodRouteResult(
            method="skillfabric",
            budget=5,
            status=status,  # type: ignore[arg-type]
            raw_items=items,
            native_items=items,
            graph_skill_ids=tuple(f"skill:graph-{index}" for index in range(len(items))),
            invalid_items=(),
            selected_count=count,
            attempts=() if status == "route_failed" else (_attempt(),),
            latency=1,
            usage={},
            cost=None,
            error_class=error_class,
            sanitized_error=sanitized_error,
        )


def test_attempt_numbers_are_contiguous_and_match_terminal_status() -> None:
    second = AttemptRecord(
        attempt=2,
        status="completed",
        duration_seconds=0.5,
    )
    with pytest.raises(ValueError, match="contiguous"):
        _route_result(attempts=(second,))
    with pytest.raises(ValueError, match="last attempt"):
        _route_result(attempts=(_attempt(status="failed"),))


def test_method_route_result_round_trip_is_strict() -> None:
    result = _route_result()

    payload = result.to_dict()

    assert MethodRouteResult.from_dict(payload) == result
    with pytest.raises(ValueError, match="canonical fields"):
        MethodRouteResult.from_dict({**payload, "selected_ids": []})
    with pytest.raises(ValueError, match="relative"):
        MethodRouteResult(
            method="skillfabric",
            budget=5,
            status="completed_empty",
            raw_items=(),
            native_items=(),
            graph_skill_ids=(),
            invalid_items=(),
            selected_count=0,
            attempts=(_attempt(),),
            latency=0,
            usage={},
            cost=None,
            method_artifacts=("../outside.json",),
        )


def test_malformed_terminal_status_fails_with_validation_error() -> None:
    payload = _route_result().to_dict()
    payload["status"] = []

    with pytest.raises(ValueError, match="status"):
        MethodRouteResult.from_dict(payload)


def test_malformed_budget_fails_with_validation_error() -> None:
    payload = _route_result().to_dict()
    payload["budget"] = []

    with pytest.raises(ValueError, match="budget"):
        MethodRouteResult.from_dict(payload)


def test_terminal_result_round_trip_supports_strict_resume() -> None:
    request = RouteRequest(
        run_id="run-01",
        trace_id="run-01-task-1",
        task=BenchmarkTask(task_id="task-1", instruction_text="Route this."),
        budget=5,
    )
    metadata = MethodMetadata(
        method="skillfabric",
        model="gpt-5.6-terra",
        reasoning_effort="medium",
    )
    capability = CapabilityReport(capable=True)
    result = TerminalResult.from_method_result(
        request=request,
        method_metadata=metadata,
        capability=capability,
        result=_route_result(),
        prediction_ids=("pool/first", "pool/second"),
        artifact_manifest=_artifact_manifest(),
    )

    payload = result.to_dict()

    assert TerminalResult.from_dict(payload) == result
    assert result.status == "completed_nonempty"
    assert result.selected_count == len(result.native_items) == 2
    assert result.raw_items == ("native:first", "native:second")
    assert result.graph_skill_ids == ("skill:graph-0", "skill:graph-1")
    assert result.invalid_items == ()
    assert result.prediction_ids == ("pool/first", "pool/second")
    assert result.latency == 1.5
    assert result.usage == {"input_tokens": 10}
    assert result.cost == 0.05
    assert result.method_artifacts == ("route/selection.json",)
    assert result.artifact_manifest == _artifact_manifest()
    with pytest.raises(ValueError, match="canonical fields"):
        TerminalResult.from_dict({**payload, "gold": ["skill:secret"]})


def test_terminal_result_rejects_cross_record_mismatches() -> None:
    request = RouteRequest(
        run_id="run-01",
        trace_id="trace-1",
        task=BenchmarkTask(task_id="task-1", instruction_text="Route this."),
        budget=5,
    )
    metadata = MethodMetadata(
        method="another-method",
        model="gpt-5.6-terra",
        reasoning_effort="medium",
    )

    with pytest.raises(ValueError, match="method"):
        TerminalResult.from_method_result(
            request=request,
            method_metadata=metadata,
            capability=CapabilityReport(capable=True),
            result=_route_result(),
            prediction_ids=("pool/first", "pool/second"),
        )
    with pytest.raises(ValueError, match="capability"):
        TerminalResult.from_method_result(
            request=request,
            method_metadata=MethodMetadata(
                method="skillfabric",
                model="gpt-5.6-terra",
                reasoning_effort="medium",
            ),
            capability=CapabilityReport(
                capable=False,
                blockers=(CapabilityBlocker(code="blocked", message="Cannot route."),),
            ),
            result=_route_result(),
            prediction_ids=("pool/first", "pool/second"),
        )


def test_method_route_result_round_trips_complete_accounting_fields() -> None:
    result = _route_result(
        raw_items=("native:first", "bad:item"),
        native_items=("native:first", "bad:item"),
        graph_skill_ids=("skill:graph-0",),
        invalid_items=("bad:item",),
        selected_count=2,
    )

    payload = result.to_dict()

    assert set(payload) == {
        "schema_version",
        "method",
        "budget",
        "status",
        "raw_items",
        "native_items",
        "graph_skill_ids",
        "invalid_items",
        "selected_count",
        "attempts",
        "latency",
        "usage",
        "cost",
        "error_class",
        "sanitized_error",
        "method_artifacts",
    }
    assert MethodRouteResult.from_dict(payload) == result


def test_selected_count_must_be_conserved_across_mapped_and_invalid_items() -> None:
    with pytest.raises(ValueError, match=r"graph_skill_ids.*invalid_items"):
        _route_result(
            raw_items=("provider:raw",),
            native_items=("native:first", "native:unresolved"),
            graph_skill_ids=("skill:graph-0",),
            invalid_items=(),
            selected_count=2,
        )


def test_invalid_items_must_be_subset_of_native_items() -> None:
    with pytest.raises(ValueError, match=r"invalid_items.*native_items"):
        _route_result(
            raw_items=("provider:raw",),
            native_items=("native:first", "native:second"),
            graph_skill_ids=("skill:graph-0",),
            invalid_items=("native:unrelated",),
            selected_count=2,
        )


def test_invalid_native_item_consumes_selection_budget_without_graph_mapping() -> None:
    result = _route_result(
        raw_items=("provider:raw",),
        native_items=("native:first", "native:unresolved"),
        graph_skill_ids=("skill:graph-0",),
        invalid_items=("native:unresolved",),
        selected_count=2,
    )

    assert result.raw_items == ("provider:raw",)
    assert len(result.graph_skill_ids) + len(result.invalid_items) == result.selected_count


def test_method_route_result_requires_json_object_usage() -> None:
    with pytest.raises(ValueError, match="usage"):
        _route_result(usage=[])


@pytest.mark.parametrize(("field", "value"), [("latency", -1), ("cost", -0.01)])
def test_method_route_result_rejects_negative_accounting_values(field: str, value: float) -> None:
    overrides = {field: value}
    with pytest.raises(ValueError, match=field):
        _route_result(**overrides)  # type: ignore[arg-type]


def test_terminal_prediction_ids_must_correspond_to_graph_skill_ids() -> None:
    request = RouteRequest(
        run_id="run-01",
        trace_id="trace-1",
        task=BenchmarkTask(task_id="task-1", instruction_text="Route this."),
        budget=5,
    )
    metadata = MethodMetadata(
        method="skillfabric",
        model="gpt-5.6-terra",
        reasoning_effort="medium",
    )

    with pytest.raises(ValueError, match="prediction_ids"):
        TerminalResult.from_method_result(
            request=request,
            method_metadata=metadata,
            capability=CapabilityReport(capable=True),
            result=_route_result(),
            prediction_ids=("pool/only-one",),
        )


def test_route_failed_preserves_raw_diagnostics_but_rejects_classified_items() -> None:
    failed = _route_result(
        status="route_failed",
        raw_items=("unmapped",),
    )
    assert failed.raw_items == ("unmapped",)

    with pytest.raises(ValueError, match="invalid_items"):
        _route_result(
            status="route_failed",
            raw_items=("unmapped",),
            invalid_items=("unmapped",),
        )

    request = RouteRequest(
        run_id="run-01",
        trace_id="trace-1",
        task=BenchmarkTask(task_id="task-1", instruction_text="Route this."),
        budget=5,
    )
    metadata = MethodMetadata(
        method="skillfabric",
        model="gpt-5.6-terra",
        reasoning_effort="medium",
    )

    with pytest.raises(ValueError, match="prediction_ids"):
        TerminalResult.from_method_result(
            request=request,
            method_metadata=metadata,
            capability=CapabilityReport(capable=True),
            result=failed,
            prediction_ids=("pool/not-allowed",),
        )


def test_route_failed_method_result_requires_empty_graph_skill_ids() -> None:
    with pytest.raises(ValueError, match="graph_skill_ids"):
        _route_result(
            status="route_failed",
            graph_skill_ids=("skill:unexpected",),
        )


def test_success_attempts_must_be_failures_followed_by_one_completion() -> None:
    attempts = (
        _attempt(attempt=1, status="completed"),
        _attempt(attempt=2, status="completed"),
    )

    with pytest.raises(ValueError, match="preceding attempts"):
        _route_result(attempts=attempts)


def test_success_result_requires_a_completed_attempt() -> None:
    with pytest.raises(ValueError, match="completed attempt"):
        _route_result(attempts=())


def test_route_failed_attempts_must_all_be_failed() -> None:
    attempts = (
        _attempt(attempt=1, status="completed"),
        _attempt(attempt=2, status="failed"),
    )

    with pytest.raises(ValueError, match="all attempts"):
        _route_result(status="route_failed", attempts=attempts)

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from skillfabric_experiments.skillrouter.capabilities import PreflightReport
from skillfabric_experiments.skillrouter.config import RunConfig
from skillfabric_experiments.skillrouter.methods.base import MethodContext, RouteMethod
from skillfabric_experiments.skillrouter.methods.registry import (
    create_method,
    list_methods,
    registrations,
)
from skillfabric_experiments.skillrouter.methods.skillsvote import SkillsVoteMethod
from skillfabric_experiments.skillrouter.models import CapabilityReport, MethodMetadata


def _config(tmp_path: Path, **overrides: object) -> RunConfig:
    values: dict[str, object] = {
        "budget": 5,
        "repetition": 1,
        "graph_workspace": tmp_path / "graph",
        "env_file": tmp_path / "runtime.env",
        "runs_root": tmp_path / "runs",
        "codex_bin": tmp_path / "codex",
        "data_root": tmp_path / "data",
        "identity_root": tmp_path / "identities",
    }
    values.update(overrides)
    return RunConfig(**values)  # type: ignore[arg-type]


def _preflight() -> PreflightReport:
    return PreflightReport(
        data_report=None,
        identity_report=None,
        graph_report=None,
        capability=CapabilityReport(capable=True),
    )


class _ProtocolMethod:
    def metadata(self) -> MethodMetadata:
        return MethodMetadata(
            method="skillfabric",
            model="gpt-5.6-terra",
            reasoning_effort="medium",
        )

    def preflight(self, context: MethodContext) -> CapabilityReport:
        return context.preflight_report.capability

    def route(self, request: object, artifact_root: Path) -> object:
        del request, artifact_root
        raise NotImplementedError


def test_method_context_is_minimal_frozen_and_protocol_is_runtime_checkable(
    tmp_path: Path,
) -> None:
    context = MethodContext(config=_config(tmp_path), preflight_report=_preflight())

    assert set(MethodContext.__dataclass_fields__) == {"config", "preflight_report"}
    assert isinstance(_ProtocolMethod(), RouteMethod)
    with pytest.raises(FrozenInstanceError):
        context.config = _config(tmp_path)  # type: ignore[misc]


def test_registry_listing_is_stable_json_safe_and_marks_both_methods_available() -> None:
    first = list_methods()
    second = list_methods()

    assert first == second
    assert [row["method"] for row in first] == ["skillfabric", "skillsvote"]
    assert first[0]["available"] is True
    assert first[1]["available"] is True
    assert first[1]["status"] == "available"
    assert first[0]["details"]["requires_graph"] is True
    assert first[1]["details"]["requires_graph"] is False
    assert json.loads(json.dumps(first, allow_nan=False)) == first
    first[0]["details"]["adapter"] = "mutated"
    assert list_methods()[0]["details"] == {
        "adapter": "SkillFabricMethod",
        "requires_graph": True,
    }
    assert tuple(item.method for item in registrations()) == (
        "skillfabric",
        "skillsvote",
    )


def test_registry_creates_only_the_real_skillfabric_adapter(tmp_path: Path) -> None:
    config = _config(tmp_path)

    def fabric_factory(**_kwargs: object) -> object:
        return object()

    def backend_factory(**_kwargs: object) -> object:
        return object()

    method = create_method(
        "skillfabric",
        config,
        fabric_factory=fabric_factory,
        backend_factory=backend_factory,
        clock=lambda: 0.0,
    )

    assert isinstance(method, RouteMethod)
    assert method.metadata().method == "skillfabric"
    assert method.fabric_factory is fabric_factory
    assert method.backend_factory is backend_factory


def test_registry_creates_skillsvote_with_explicit_dependencies(tmp_path: Path) -> None:
    config = _config(tmp_path, method="skillsvote", graph_workspace=None)
    corpus = object()
    factory = object()

    method = create_method(
        "skillsvote",
        config,
        skillsvote_corpus=corpus,
        codex_factory=factory,
        codex_bin=tmp_path / "codex",
    )

    assert isinstance(method, SkillsVoteMethod)
    assert method.corpus is corpus
    assert method.codex_factory is factory


def test_registry_fails_closed_for_unknown_methods(tmp_path: Path) -> None:
    config = _config(tmp_path)

    with pytest.raises(ValueError, match=r"unknown routing method.*gold"):
        create_method("gold", config)

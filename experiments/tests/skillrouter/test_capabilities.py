from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from skillfabric_experiments.skillrouter.capabilities import (
    CapabilityState,
    DefaultCapabilityProbe,
    PreflightReport,
    preflight,
)
from skillfabric_experiments.skillrouter.config import RunConfig


class _Report:
    def __init__(self, kind: str) -> None:
        self.kind = kind

    def to_dict(self) -> dict[str, object]:
        return {"kind": self.kind, "valid": True}


class _Identity:
    report = _Report("identity")


class _Probe:
    def __init__(self, state: CapabilityState) -> None:
        self.state = state

    def probe(self) -> CapabilityState:
        return self.state


def _ready_state() -> CapabilityState:
    return CapabilityState(
        backend_available=True,
        route_api_available=True,
        embedding_runtime_available=True,
    )


def _config(tmp_path: Path, *, method: str = "skillfabric") -> RunConfig:
    env_file = tmp_path / ".env"
    env_file.write_text("OPENAI_API_KEY=test\n", encoding="utf-8")
    codex_bin = tmp_path / "codex"
    codex_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    codex_bin.chmod(0o700)
    return RunConfig(
        budget=5,
        repetition=1,
        method=method,  # type: ignore[arg-type]
        graph_workspace=tmp_path / "graph" if method == "skillfabric" else None,
        env_file=env_file,
        codex_bin=codex_bin,
        runs_root=tmp_path / "runs",
        data_root=tmp_path / "data",
        identity_root=tmp_path / "identities",
    )


def test_capability_state_is_frozen_and_reports_readiness() -> None:
    state = _ready_state()

    assert state.ready is True
    assert state.to_dict()["embedding_runtime_available"] is True
    with pytest.raises(FrozenInstanceError):
        state.backend_available = False  # type: ignore[misc]


def test_default_probe_checks_the_skillrouter_route_adapter() -> None:
    state = DefaultCapabilityProbe().probe()

    assert state.route_api_available is True
    assert state.route_error == ""


def test_skillfabric_preflight_checks_current_inputs_and_public_runtime(tmp_path: Path) -> None:
    report = preflight(
        _config(tmp_path),
        data_validator=lambda: _Report("data"),
        identity_loader=_Identity,
        graph_validator=lambda _workspace, _identity: _Report("graph"),
        probe=_Probe(_ready_state()),
    )

    assert isinstance(report, PreflightReport)
    assert report.ready is True
    assert report.graph_report == {"kind": "graph", "valid": True}
    assert report.capability.details["checks"]["runtime"] is True


def test_skillsvote_preflight_does_not_require_a_graph_or_runtime_probe(tmp_path: Path) -> None:
    report = preflight(
        _config(tmp_path, method="skillsvote"),
        data_validator=lambda: _Report("data"),
        identity_loader=_Identity,
    )

    assert report.ready is True
    assert report.graph_report is None
    assert report.capability.details["requires_graph"] is False


def test_preflight_collects_missing_local_files_and_runtime_errors(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.env_file.unlink()
    config.codex_bin.unlink()
    report = preflight(
        config,
        data_validator=lambda: _Report("data"),
        identity_loader=_Identity,
        graph_validator=lambda _workspace, _identity: _Report("graph"),
        probe=_Probe(
            CapabilityState(
                backend_available=False,
                route_api_available=True,
                embedding_runtime_available=False,
                backend_error="backend missing",
                embedding_error="litellm missing",
            )
        ),
    )

    assert report.ready is False
    assert {item.code for item in report.capability.blockers} == {
        "environment-file-missing",
        "codex-binary-missing",
        "skillfabric-runtime-unavailable",
    }

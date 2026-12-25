"""Local readiness checks for SkillRouter experiments."""

from __future__ import annotations

import importlib
import inspect
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from skillfabric_experiments.skillrouter.artifacts import sanitize_json, sanitize_text
from skillfabric_experiments.skillrouter.config import RunConfig
from skillfabric_experiments.skillrouter.data import validate_route_data
from skillfabric_experiments.skillrouter.graph import validate_graph_workspace
from skillfabric_experiments.skillrouter.identity import load_identity_map
from skillfabric_experiments.skillrouter.models import (
    CapabilityBlocker,
    CapabilityReport,
    copy_json_object,
    freeze_json_object,
)


@dataclass(frozen=True, slots=True)
class CapabilityState:
    backend_available: bool
    route_api_available: bool
    embedding_runtime_available: bool
    backend_error: str = ""
    route_error: str = ""
    embedding_error: str = ""

    @property
    def ready(self) -> bool:
        return (
            self.backend_available and self.route_api_available and self.embedding_runtime_available
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend_available": self.backend_available,
            "route_api_available": self.route_api_available,
            "embedding_runtime_available": self.embedding_runtime_available,
            "backend_error": self.backend_error,
            "route_error": self.route_error,
            "embedding_error": self.embedding_error,
        }


class CapabilityProbe(Protocol):
    def probe(self) -> CapabilityState: ...


class DefaultCapabilityProbe:
    """Check the runtime APIs used by the SkillRouter adapter."""

    def probe(self) -> CapabilityState:
        backend_available = False
        route_api_available = False
        embedding_runtime_available = False
        backend_error = ""
        route_error = ""
        embedding_error = ""
        try:
            importlib.import_module("litellm")
            embedding_runtime_available = True
        except Exception as error:  # noqa: BLE001 - reported as readiness data.
            embedding_error = _error_text(error)
        try:
            module = importlib.import_module("skillfabric.wiki.explorer.backends")
            backend = module.CodexWikiExplorerBackend
            backend_available = callable(backend)
            if not backend_available:
                backend_error = "CodexWikiExplorerBackend is not callable"
        except Exception as error:  # noqa: BLE001 - reported as readiness data.
            backend_error = _error_text(error)
        try:
            adapter = importlib.import_module("skillfabric_experiments.core.fabric")
            route = adapter.ExperimentFabric.route
            parameters = inspect.signature(route).parameters
            route_api_available = "explorer_backend" in parameters
            if not route_api_available:
                route_error = "ExperimentFabric.route lacks explorer_backend"
        except Exception as error:  # noqa: BLE001 - reported as readiness data.
            route_error = _error_text(error)
        return CapabilityState(
            backend_available=backend_available,
            route_api_available=route_api_available,
            embedding_runtime_available=embedding_runtime_available,
            backend_error=backend_error,
            route_error=route_error,
            embedding_error=embedding_error,
        )


@dataclass(frozen=True, slots=True)
class PreflightReport:
    data_report: Mapping[str, Any] | None
    identity_report: Mapping[str, Any] | None
    graph_report: Mapping[str, Any] | None
    capability: CapabilityReport

    def __post_init__(self) -> None:
        for field_name in ("data_report", "identity_report", "graph_report"):
            value = getattr(self, field_name)
            if value is not None:
                object.__setattr__(
                    self,
                    field_name,
                    freeze_json_object(
                        _json_object(value, field_name),
                        field_name,
                    ),
                )
        if not isinstance(self.capability, CapabilityReport):
            raise ValueError("capability must be a CapabilityReport")

    @property
    def ready(self) -> bool:
        return self.capability.capable

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "ready": self.ready,
            "data_report": _optional_copy(self.data_report),
            "identity_report": _optional_copy(self.identity_report),
            "graph_report": _optional_copy(self.graph_report),
            "capability": self.capability.to_dict(),
        }


def preflight(
    config: RunConfig,
    *,
    data_validator: Callable[[], Any] | None = None,
    identity_loader: Callable[[], Any] | None = None,
    graph_validator: Callable[[Path, Any], Any] | None = None,
    probe: CapabilityProbe | None = None,
) -> PreflightReport:
    """Collect local input and API blockers without mutating the workspace."""

    if not isinstance(config, RunConfig):
        raise ValueError("config must be a RunConfig")
    check_data = validate_route_data if data_validator is None else data_validator
    load_identities = load_identity_map if identity_loader is None else identity_loader
    check_graph = validate_graph_workspace if graph_validator is None else graph_validator

    blockers: list[CapabilityBlocker] = []
    data_payload = _collect_report(
        blockers,
        "data-validation-failed",
        "SkillRouter data validation failed.",
        check_data,
        "data report",
    )
    identity_map: Any = None
    identity_payload: dict[str, Any] | None = None
    try:
        identity_map = load_identities()
        identity_payload = _report_payload(identity_map.report, "identity report")
    except Exception as error:  # noqa: BLE001 - reported as readiness data.
        blockers.append(_blocker("identity-validation-failed", error))

    graph_payload: dict[str, Any] | None = None
    if config.method == "skillfabric" and identity_map is not None:
        try:
            assert config.graph_workspace is not None
            graph_payload = _report_payload(
                check_graph(config.graph_workspace, identity_map),
                "graph report",
            )
        except Exception as error:  # noqa: BLE001 - reported as readiness data.
            blockers.append(_blocker("graph-validation-failed", error))

    for code, path in (
        ("environment-file-missing", config.env_file),
        ("codex-binary-missing", config.codex_bin),
    ):
        if not path.is_file():
            blockers.append(
                CapabilityBlocker(
                    code=code,
                    message=f"Required local file is missing: {path.name}",
                )
            )
    if config.codex_bin.is_file() and not os.access(config.codex_bin, os.X_OK):
        blockers.append(
            CapabilityBlocker(
                code="codex-binary-not-executable",
                message="Configured Codex binary is not executable.",
            )
        )

    state: CapabilityState | None = None
    if config.method == "skillfabric":
        try:
            state = (DefaultCapabilityProbe() if probe is None else probe).probe()
            if not isinstance(state, CapabilityState):
                raise ValueError("capability probe returned an invalid state")
            if not state.ready:
                blockers.append(
                    CapabilityBlocker(
                        code="skillfabric-runtime-unavailable",
                        message="Current SkillFabric routing runtime is unavailable.",
                        details=state.to_dict(),
                    )
                )
        except Exception as error:  # noqa: BLE001 - reported as readiness data.
            blockers.append(_blocker("capability-probe-failed", error))

    capability = CapabilityReport(
        capable=not blockers,
        blockers=tuple(blockers),
        details={
            "checks": {
                "data": data_payload is not None,
                "identity": identity_payload is not None,
                "graph": graph_payload is not None if config.method == "skillfabric" else None,
                "env_file": config.env_file.is_file(),
                "codex_bin": config.codex_bin.is_file() and os.access(config.codex_bin, os.X_OK),
                "runtime": state.ready if state is not None else None,
            },
            "requires_graph": config.method == "skillfabric",
        },
    )
    return PreflightReport(
        data_report=data_payload,
        identity_report=identity_payload,
        graph_report=graph_payload,
        capability=capability,
    )


def _collect_report(
    blockers: list[CapabilityBlocker],
    code: str,
    message: str,
    operation: Callable[[], Any],
    label: str,
) -> dict[str, Any] | None:
    try:
        return _report_payload(operation(), label)
    except Exception as error:  # noqa: BLE001 - reported as readiness data.
        blockers.append(
            CapabilityBlocker(
                code=code,
                message=message,
                details={"error": _error_text(error)},
            )
        )
        return None


def _blocker(code: str, error: Exception) -> CapabilityBlocker:
    return CapabilityBlocker(
        code=code,
        message=code.replace("-", " "),
        details={"error": _error_text(error)},
    )


def _error_text(error: BaseException) -> str:
    return sanitize_text(f"{type(error).__name__}: {error}")


def _report_payload(value: Any, label: str) -> dict[str, Any]:
    if value is None or not callable(getattr(value, "to_dict", None)):
        raise ValueError(f"{label} must expose to_dict()")
    return _json_object(sanitize_json(value.to_dict()), label)


def _json_object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a JSON object")
    return copy_json_object(value, label)


def _optional_copy(value: Mapping[str, Any] | None) -> dict[str, Any] | None:
    return None if value is None else copy_json_object(value, "preflight report")


__all__ = [
    "CapabilityProbe",
    "CapabilityState",
    "DefaultCapabilityProbe",
    "PreflightReport",
    "preflight",
]

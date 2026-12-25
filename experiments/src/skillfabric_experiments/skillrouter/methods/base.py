"""Route-only method protocol shared by SkillRouter adapters."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

from skillfabric_experiments.skillrouter.capabilities import PreflightReport
from skillfabric_experiments.skillrouter.config import RunConfig
from skillfabric_experiments.skillrouter.models import (
    CapabilityReport,
    MethodMetadata,
    MethodRouteResult,
    RouteRequest,
)


@dataclass(frozen=True, slots=True)
class MethodContext:
    """The label-free context exposed to method preflight checks."""

    config: RunConfig
    preflight_report: PreflightReport


@runtime_checkable
class RouteMethod(Protocol):
    """Minimal public boundary implemented by every routing method."""

    def metadata(self) -> MethodMetadata: ...

    def preflight(self, context: MethodContext) -> CapabilityReport: ...

    def route(self, request: RouteRequest, artifact_root: Path) -> MethodRouteResult: ...


__all__ = ["MethodContext", "RouteMethod"]

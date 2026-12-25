"""Stable routing-method registry with fail-closed reserved entries."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from skillfabric_experiments.skillrouter.config import RunConfig
from skillfabric_experiments.skillrouter.methods.base import RouteMethod
from skillfabric_experiments.skillrouter.methods.skillfabric import SkillFabricMethod
from skillfabric_experiments.skillrouter.methods.skillsvote import SkillsVoteMethod
from skillfabric_experiments.skillrouter.models import MethodMetadata

RegistrationStatus = Literal["available", "reserved"]


@dataclass(frozen=True, slots=True)
class MethodRegistration:
    """One stable public registry entry."""

    metadata: MethodMetadata
    available: bool
    status: RegistrationStatus
    unavailable_reason: str | None = None

    @property
    def method(self) -> str:
        return self.metadata.method

    def to_dict(self) -> dict[str, Any]:
        metadata = self.metadata.to_dict()
        return {
            "method": self.method,
            "model": self.metadata.model,
            "reasoning_effort": self.metadata.reasoning_effort,
            "details": metadata["details"],
            "available": self.available,
            "status": self.status,
            "unavailable_reason": self.unavailable_reason,
        }


_REGISTRATIONS = (
    MethodRegistration(
        metadata=MethodMetadata(
            method="skillfabric",
            model="configurable",
            reasoning_effort="configurable",
            details={"adapter": "SkillFabricMethod", "requires_graph": True},
        ),
        available=True,
        status="available",
    ),
    MethodRegistration(
        metadata=MethodMetadata(
            method="skillsvote",
            model="configurable",
            reasoning_effort="configurable",
            details={
                "adapter": "SkillsVoteMethod",
                "requires_graph": False,
                "corpus_kind": "full-hard-markdown",
                "native_output_schema": "RetrievedOutput",
            },
        ),
        available=True,
        status="available",
    ),
)


def registrations() -> tuple[MethodRegistration, ...]:
    """Return immutable registrations in their canonical display order."""

    return _REGISTRATIONS


def list_methods() -> list[dict[str, Any]]:
    """Return a stable JSON-safe public method listing."""

    return [registration.to_dict() for registration in _REGISTRATIONS]


def create_method(
    method: str,
    config: RunConfig,
    *,
    fabric_factory: Callable[..., Any] | None = None,
    backend_factory: Callable[..., Any] | None = None,
    skillsvote_corpus: Any | None = None,
    codex_factory: Any | None = None,
    codex_bin: str | Path | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> RouteMethod:
    """Create only installed adapters and reject reserved or unknown names."""

    registration = next((item for item in _REGISTRATIONS if item.method == method), None)
    if registration is None:
        raise ValueError(f"unknown routing method: {method}")
    if not registration.available:
        raise ValueError(f"routing method {method!r} is reserved and unavailable")
    if method == "skillfabric":
        return SkillFabricMethod(
            config,
            fabric_factory=fabric_factory,
            backend_factory=backend_factory,
            clock=clock,
        )
    return SkillsVoteMethod(
        config,
        corpus=skillsvote_corpus,
        codex_bin=codex_bin,
        codex_factory=codex_factory,
        clock=clock,
    )


__all__ = ["MethodRegistration", "create_method", "list_methods", "registrations"]

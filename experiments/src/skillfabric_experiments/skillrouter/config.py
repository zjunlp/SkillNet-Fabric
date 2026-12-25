"""Resolved paths and runtime settings for SkillRouter experiments."""

from __future__ import annotations

import math
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from skillfabric_experiments.paths import CONFIG_ROOT, OUTPUT_ROOT
from skillfabric_experiments.paths import DATA_ROOT as ARTIFACT_DATA_ROOT

DATA_ROOT = ARTIFACT_DATA_ROOT / "skillrouter"
IDENTITY_ROOT = ARTIFACT_DATA_ROOT
DEFAULT_SCORED_TASKS = CONFIG_ROOT / "skillrouter" / "scored_tasks.txt"
SKILLROUTER_ROOT = OUTPUT_ROOT / "skillrouter"
DEFAULT_RUNS_ROOT = SKILLROUTER_ROOT
DEFAULT_SKILLSVOTE_WORKSPACE = SKILLROUTER_ROOT / "workspaces" / "skillsvote-corpus"
DEFAULT_SKILLSVOTE_MANIFEST = CONFIG_ROOT / "skillrouter" / "skillsvote-corpus.json"

Method = Literal["skillfabric", "skillsvote"]
_SAFE_COMPONENT = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?")


def _default_codex_bin() -> Path:
    if override := os.environ.get("CODEX_BIN"):
        return Path(override).expanduser().resolve()
    try:
        from codex_cli_bin import bundled_codex_path
    except ImportError:
        # Scoring and report generation can run without the bundled Codex binary.
        return Path(shutil.which("codex") or "codex").resolve()
    return bundled_codex_path()


DEFAULT_CODEX_BIN = _default_codex_bin()


@dataclass(frozen=True, slots=True)
class RunConfig:
    """Configuration for one route-only SkillRouter run."""

    budget: int
    repetition: int
    graph_workspace: Path | None
    env_file: Path
    method: Method = "skillfabric"
    runs_root: Path = DEFAULT_RUNS_ROOT
    model: str = "gpt-5.6-terra"
    reasoning_effort: str = "medium"
    parallel: int = 1
    timeout_seconds: float = 7200.0
    max_attempts: int = 2
    retry_delay_seconds: float = 5.0
    continue_on_error: bool = True
    seed_limit: int = 100
    expanded_limit: int = 1000
    max_depth: int = 2
    codex_bin: Path = DEFAULT_CODEX_BIN
    data_root: Path = DATA_ROOT
    identity_root: Path = IDENTITY_ROOT
    scored_tasks: Path = DEFAULT_SCORED_TASKS
    expected_metadata_tasks: int | None = None
    expected_scored_tasks: int | None = None
    skillsvote_workspace: Path = DEFAULT_SKILLSVOTE_WORKSPACE
    skillsvote_manifest: Path = DEFAULT_SKILLSVOTE_MANIFEST
    condition: str = "main"
    run_id: str | None = None

    def __post_init__(self) -> None:
        if self.method not in {"skillfabric", "skillsvote"}:
            raise ValueError("method must be 'skillfabric' or 'skillsvote'")
        _positive_integer("budget", self.budget)
        _positive_integer("repetition", self.repetition)
        _safe_component("method", self.method)
        _safe_component("model", self.model)
        _safe_component("condition", self.condition)
        resolved_run_id = (
            f"run-{self.repetition:02d}"
            if self.run_id is None
            else _safe_component("run_id", self.run_id)
        )
        object.__setattr__(self, "run_id", resolved_run_id)
        _text("reasoning_effort", self.reasoning_effort)
        _positive_integer("parallel", self.parallel)
        _number("timeout_seconds", self.timeout_seconds, minimum=0)
        _positive_integer("max_attempts", self.max_attempts)
        _number("retry_delay_seconds", self.retry_delay_seconds, minimum=0)
        if not isinstance(self.continue_on_error, bool):
            raise ValueError("continue_on_error must be a boolean")
        _positive_integer("seed_limit", self.seed_limit)
        _positive_integer("expanded_limit", self.expanded_limit)
        if self.expanded_limit < self.seed_limit:
            raise ValueError("expanded_limit must be at least seed_limit")
        _nonnegative_integer("max_depth", self.max_depth)
        for name in ("expected_metadata_tasks", "expected_scored_tasks"):
            value = getattr(self, name)
            if value is not None:
                _positive_integer(name, value)

        for name in (
            "env_file",
            "runs_root",
            "codex_bin",
            "data_root",
            "identity_root",
            "scored_tasks",
            "skillsvote_workspace",
            "skillsvote_manifest",
        ):
            object.__setattr__(self, name, _path(getattr(self, name)))
        if self.graph_workspace is not None:
            object.__setattr__(self, "graph_workspace", _path(self.graph_workspace))
        if self.method == "skillfabric" and self.graph_workspace is None:
            raise ValueError("skillfabric requires graph_workspace")

    @property
    def run_root(self) -> Path:
        base = self.runs_root / self.model / self.method / f"B{self.budget}"
        if self.condition == "main":
            return base / self.run_id
        return base / self.condition / self.run_id

    def to_manifest(self) -> dict[str, object]:
        return {
            "budget": self.budget,
            "repetition": self.repetition,
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "parallel": self.parallel,
            "timeout_seconds": self.timeout_seconds,
            "max_attempts": self.max_attempts,
            "retry_delay_seconds": self.retry_delay_seconds,
            "continue_on_error": self.continue_on_error,
            "routing": {
                "seed_limit": self.seed_limit,
                "expanded_limit": self.expanded_limit,
                "max_depth": self.max_depth,
            },
            "expected_metadata_tasks": self.expected_metadata_tasks,
            "expected_scored_tasks": self.expected_scored_tasks,
        }


def _path(value: str | Path) -> Path:
    try:
        return Path(value).expanduser().resolve()
    except TypeError as error:
        raise ValueError("path values must be strings or Path objects") from error


def _text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _safe_component(name: str, value: object) -> str:
    text = _text(name, value)
    if _SAFE_COMPONENT.fullmatch(text) is None:
        raise ValueError(f"{name} must be a safe path component")
    return text


def _positive_integer(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _nonnegative_integer(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _number(name: str, value: object, *, minimum: float) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < minimum
    ):
        raise ValueError(f"{name} must be finite and at least {minimum}")

"""SkillsBench adapter for the product Codex query-wiki explorer."""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from skillfabric.wiki.explorer.agent import WikiExplorerConfig, explore_task_wiki
from skillfabric.wiki.explorer.backends.codex import (
    CODEX_EXECUTION_CONTRACT,
    CodexWikiExplorerBackend,
)

from skillfabric_experiments.skillrouter.config import DEFAULT_CODEX_BIN
from skillfabric_experiments.skillsbench.models import StageUsage
from skillfabric_experiments.skillsbench.skillfabric_method import (
    ExplorerOutcome,
    TelemetryIncompleteError,
)

BackendFactory = Callable[..., Any]
ProductExplorer = Callable[..., Any]


@dataclass(frozen=True, slots=True)
class CodexExplorerConfig:
    """Configurable Codex runtime settings for SkillsBench routing."""

    model: str
    reasoning_effort: str
    codex_binary: str = str(DEFAULT_CODEX_BIN)
    max_selected_skills: int = 10
    max_attempts: int = 2
    timeout_seconds: float = 0.0
    retry_delay_seconds: float = 5.0

    def __post_init__(self) -> None:
        for name in ("model", "reasoning_effort", "codex_binary"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip() or value != value.strip():
                raise ValueError(f"{name} must be a non-empty trimmed string")
        if type(self.max_selected_skills) is not int or self.max_selected_skills < 1:
            raise ValueError("max_selected_skills must be a positive integer")
        if type(self.max_attempts) is not int or self.max_attempts < 1:
            raise ValueError("max_attempts must be a positive integer")
        for name in ("timeout_seconds", "retry_delay_seconds"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{name} must be finite and non-negative")


class CodexExplorerFailure(RuntimeError):
    """A terminal product Explorer failure with complete route telemetry."""

    def __init__(
        self,
        message: str,
        *,
        usage: StageUsage,
        artifact_paths: tuple[str, ...],
    ) -> None:
        super().__init__(message)
        self.usage = usage
        self.artifact_paths = artifact_paths


class CodexWikiExplorer:
    """Run the Codex Wiki Explorer and collect usage across attempts."""

    def __init__(
        self,
        config: CodexExplorerConfig,
        *,
        source_env: Mapping[str, str],
        backend_factory: BackendFactory = CodexWikiExplorerBackend,
        explore_task_wiki_fn: ProductExplorer = explore_task_wiki,
    ) -> None:
        if not isinstance(config, CodexExplorerConfig):
            raise TypeError("config must be a CodexExplorerConfig")
        if not callable(backend_factory) or not callable(explore_task_wiki_fn):
            raise TypeError("Codex Explorer factories must be callable")
        self.config = config
        self._source_env = _validated_source_env(source_env)
        self._backend_factory = backend_factory
        self._explore_task_wiki = explore_task_wiki_fn

    def explore(
        self,
        *,
        query: str,
        task_wiki_root: Path,
        trace_dir: Path,
    ) -> ExplorerOutcome:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("route query must be a non-empty string")
        wiki_root = Path(task_wiki_root).resolve()
        if not wiki_root.is_dir():
            raise FileNotFoundError(f"task_wiki root does not exist: {wiki_root}")
        trace_root = Path(trace_dir).resolve()
        artifact_paths = (f"{trace_root.name}/explorer",)
        try:
            with _route_env_file(self._source_env) as route_env:
                backend = self._backend_factory(
                    env_file=route_env,
                    max_selected_skills=self.config.max_selected_skills,
                    model=self.config.model,
                    reasoning_effort=self.config.reasoning_effort,
                    execution_timeout_seconds=self.config.timeout_seconds,
                    execution_contract=CODEX_EXECUTION_CONTRACT.to_dict(),
                    codex_bin=self.config.codex_binary,
                )
                run = self._explore_task_wiki(
                    WikiExplorerConfig(
                        env_file=route_env,
                        max_selected_skills=self.config.max_selected_skills,
                        model=self.config.model,
                        reasoning_effort=self.config.reasoning_effort,
                        execution_timeout_seconds=self.config.timeout_seconds,
                        max_attempts=self.config.max_attempts,
                        retry_delay_seconds=self.config.retry_delay_seconds,
                    ),
                    query=query,
                    task_wiki_root=wiki_root,
                    trace_dir=trace_root,
                    backend=backend,
                )
            usage = _load_product_usage(trace_root)
            package = getattr(run, "package", None)
            if package is None:
                raise TypeError("product Explorer did not return a SkillPackage")
            return ExplorerOutcome(
                package=package,
                usage=usage,
                artifact_paths=artifact_paths,
            )
        except TelemetryIncompleteError:
            raise
        except Exception as exc:
            closure = trace_root / "explorer" / "closure.json"
            if not closure.is_file():
                raise
            usage = _load_product_usage(trace_root)
            raise CodexExplorerFailure(
                f"Codex explorer failed: {_safe_error(exc)}",
                usage=usage,
                artifact_paths=artifact_paths,
            ) from exc


def validate_skillfabric_route_runtime(
    config: CodexExplorerConfig,
) -> dict[str, Any]:
    """Check that the configured Codex binary is executable."""

    if not isinstance(config, CodexExplorerConfig):
        raise TypeError("config must be a CodexExplorerConfig")
    binary = Path(config.codex_binary).expanduser().resolve()
    if binary.is_symlink() or not binary.is_file():
        raise FileNotFoundError(f"configured Codex binary is missing: {binary}")
    if not os.access(binary, os.X_OK):
        raise PermissionError(f"configured Codex binary is not executable: {binary}")
    return {
        "backend": "CodexWikiExplorerBackend",
        "timeout_seconds": config.timeout_seconds,
        "max_attempts": config.max_attempts,
        "retry_delay_seconds": config.retry_delay_seconds,
    }


class _RouteEnvFile:
    def __init__(self, source_env: Mapping[str, str]) -> None:
        self._source_env = source_env
        self._temporary: tempfile.TemporaryDirectory[str] | None = None

    def __enter__(self) -> Path:
        self._temporary = tempfile.TemporaryDirectory(prefix="skillsbench-route-env-")
        path = Path(self._temporary.name) / "runtime.env"
        path.write_text(
            "\n".join(
                (
                    f"OPENAI_API_KEY={self._source_env['OPENAI_API_KEY']}",
                    f"OPENAI_BASE_URL={self._source_env['OPENAI_BASE_URL']}",
                )
            )
            + "\n",
            encoding="utf-8",
        )
        path.chmod(0o600)
        return path

    def __exit__(self, *_args: Any) -> None:
        if self._temporary is not None:
            self._temporary.cleanup()


def _route_env_file(source_env: Mapping[str, str]) -> _RouteEnvFile:
    return _RouteEnvFile(source_env)


def _validated_source_env(source: Mapping[str, str]) -> dict[str, str]:
    if not isinstance(source, Mapping):
        raise TypeError("source_env must be a mapping")
    values: dict[str, str] = {}
    for key in ("OPENAI_API_KEY", "OPENAI_BASE_URL"):
        value = source.get(key)
        if (
            not isinstance(value, str)
            or not value
            or value != value.strip()
            or "\n" in value
            or "\r" in value
        ):
            raise ValueError(f"{key} must be a non-empty single-line value")
        values[key] = value
    return values


def _load_product_usage(trace_root: Path) -> StageUsage:
    closure_path = trace_root / "explorer" / "closure.json"
    try:
        closure = json.loads(closure_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise TelemetryIncompleteError("product Explorer closure is missing or invalid") from exc
    if not isinstance(closure, dict) or closure.get("schema_version") != 1:
        raise TelemetryIncompleteError("product Explorer closure schema is invalid")
    attempts = closure.get("attempts")
    if not isinstance(attempts, list) or not attempts:
        raise TelemetryIncompleteError("product Explorer closure has no attempts")
    usage_rows: list[dict[str, Any]] = []
    costs: list[float | None] = []
    for index, attempt in enumerate(attempts, start=1):
        if not isinstance(attempt, dict) or attempt.get("attempt") != index:
            raise TelemetryIncompleteError("product Explorer attempt ordering is invalid")
        if attempt.get("unmetered_attempt") is True:
            raise TelemetryIncompleteError("product Explorer contains an unmetered model attempt")
        usage = attempt.get("usage")
        if usage is None:
            continue
        if not isinstance(usage, dict):
            raise TelemetryIncompleteError("product Explorer attempt usage is invalid")
        usage_rows.append(usage)
        costs.append(_optional_cost(attempt.get("cost_usd")))
    if not usage_rows:
        raise TelemetryIncompleteError("product Explorer has no provider token telemetry")
    usage = StageUsage(
        input_tokens=sum(_usage_int(row, "input_tokens") for row in usage_rows),
        output_tokens=sum(_usage_int(row, "output_tokens") for row in usage_rows),
        cache_read_input_tokens=sum(
            _usage_int(row, "cache_read_input_tokens", default=0) for row in usage_rows
        ),
        cache_write_input_tokens=sum(
            _usage_int(row, "cache_write_input_tokens", default=0) for row in usage_rows
        ),
        attempts=len(usage_rows),
        cost_usd=(
            sum(value for value in costs if value is not None)
            if costs and all(value is not None for value in costs)
            else None
        ),
    )
    aggregate = closure.get("aggregate_usage")
    if not isinstance(aggregate, dict):
        raise TelemetryIncompleteError("product Explorer aggregate usage is invalid")
    for field in (
        "input_tokens",
        "output_tokens",
        "cache_read_input_tokens",
        "cache_write_input_tokens",
    ):
        if field in aggregate and _usage_int(aggregate, field) != getattr(usage, field):
            raise TelemetryIncompleteError(f"product Explorer aggregate {field} is inconsistent")
    return usage


def _usage_int(payload: Mapping[str, Any], field: str, *, default: int | None = None) -> int:
    value = payload.get(field, default)
    if type(value) is not int or value < 0:
        raise TelemetryIncompleteError(f"product Explorer usage {field} is invalid")
    return value


def _optional_cost(value: Any) -> float | None:
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise TelemetryIncompleteError("product Explorer attempt cost is invalid")
    return float(value)


def _safe_error(exc: BaseException) -> str:
    message = " ".join(str(exc).split())
    return f"{type(exc).__name__}: {message}" if message else type(exc).__name__


__all__ = [
    "CodexExplorerConfig",
    "CodexExplorerFailure",
    "CodexWikiExplorer",
    "validate_skillfabric_route_runtime",
]

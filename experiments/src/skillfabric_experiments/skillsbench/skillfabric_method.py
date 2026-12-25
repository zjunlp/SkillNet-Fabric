"""SkillFabric routing and planning for SkillsBench trials."""

from __future__ import annotations

import json
import math
import threading
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from skillfabric.indexing.embeddings import ApiEmbeddingProvider, truncate_embedding_text
from skillfabric.planner.package import plan_execution_package
from skillfabric.router.models import RouterBundleConfig
from skillfabric.runtime import llm as product_llm
from skillfabric.runtime.usage import load_usage_records
from skillfabric.storage import Workspace
from skillfabric.wiki.explorer.validation import (
    route_from_skill_package,
    validate_skill_package,
)
from skillfabric.wiki.task_wiki import materialize_task_wiki

from skillfabric_experiments.core.artifacts import atomic_write_json
from skillfabric_experiments.core.fabric import build_router_bundle
from skillfabric_experiments.core.redaction import safe_error as _safe_error
from skillfabric_experiments.skillsbench.models import PreparedTrial, StageUsage, TrialContext

_PRODUCT_DEFAULT_NETWORK_RETRIES = 2
_DEFAULT_BUILD_ROUTER_BUNDLE = build_router_bundle
_PLANNER_NETWORK_POLICY_LOCK = threading.RLock()
_PLANNER_NETWORK_POLICY_ACTIVE = 0
_PLANNER_NETWORK_POLICY_ORIGINAL: int | None = None


@dataclass(frozen=True, slots=True)
class ExplorerOutcome:
    """Explorer selection and usage across all routing attempts."""

    package: Any
    usage: StageUsage
    artifact_paths: tuple[str, ...] = ()


class TelemetryIncompleteError(RuntimeError, ValueError):
    """Provider usage is missing or incomplete for a model request."""


class _TrialPlannerWorkspace(Workspace):
    """Read graph artifacts in place while confining Planner writes to one trial."""

    def __init__(self, graph_root: str | Path, trial_runs_dir: str | Path) -> None:
        resolved_graph = Path(graph_root).expanduser().resolve()
        resolved_runs = Path(trial_runs_dir).expanduser().resolve()
        if _path_contains(resolved_graph, resolved_runs) or _path_contains(
            resolved_runs,
            resolved_graph,
        ):
            raise ValueError("ready graph and trial Planner output roots must be disjoint")
        super().__init__(resolved_graph)
        self._trial_runs_dir = resolved_runs

    @property
    def runs_dir(self) -> Path:
        return self._trial_runs_dir

    def ensure(self) -> None:
        if self._trial_runs_dir.is_symlink():
            raise ValueError("trial Planner output root may not be a symlink")
        self._trial_runs_dir.mkdir(parents=True, exist_ok=True)
        if not self._trial_runs_dir.is_dir():
            raise ValueError("trial Planner output root must be a directory")


def _path_contains(root: Path, candidate: Path) -> bool:
    try:
        candidate.relative_to(root)
    except ValueError:
        return False
    return True


class MeteredEmbeddingProvider:
    """Embed queries and record token usage from each response."""

    def __init__(
        self,
        *,
        model_id: str,
        dimension: int,
        api_key: str,
        api_base: str,
        timeout: float,
        max_text_chars: int,
        requester: Callable[..., Any] | None = None,
    ) -> None:
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("embedding model_id must be a non-empty string")
        if type(dimension) is not int or dimension < 1:
            raise ValueError("embedding dimension must be a positive integer")
        if not isinstance(api_key, str) or not isinstance(api_base, str):
            raise ValueError("embedding API configuration must be strings")
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("embedding timeout must be finite and positive")
        if type(max_text_chars) is not int or max_text_chars < 0:
            raise ValueError("embedding max_text_chars must be a non-negative integer")
        self.model_id = model_id
        self.dimension = dimension
        self.api_key = api_key
        self.api_base = api_base
        self.timeout = float(timeout)
        self.max_text_chars = max_text_chars
        self._requester = requester or _litellm_embedding
        self._usage = StageUsage()
        self._request_attempts = 0

    @classmethod
    def from_env(cls, env_file: str | Path) -> MeteredEmbeddingProvider:
        provider = ApiEmbeddingProvider.from_env(env_path=env_file)
        return cls(
            model_id=provider.model_id,
            dimension=provider.dimension,
            api_key=provider.api_key,
            api_base=provider.api_base,
            timeout=provider.timeout,
            max_text_chars=provider.max_text_chars,
        )

    @property
    def usage(self) -> StageUsage:
        return self._usage

    @property
    def request_attempts(self) -> int:
        return self._request_attempts

    def embed(self, text: str) -> list[float]:
        return self.embed_query(text)

    def embed_query(self, text: str) -> list[float]:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("embedding query must be a non-empty string")
        prepared = truncate_embedding_text(text, self.max_text_chars)
        kwargs: dict[str, Any] = {
            "model": self.model_id,
            "input": [prepared],
            "timeout": self.timeout,
            "request_timeout": self.timeout,
            # Client retries would bypass the request counter.
            "max_retries": 0,
        }
        if self.api_key:
            kwargs["api_key"] = self.api_key
        if self.api_base:
            kwargs["api_base"] = self.api_base
        self._request_attempts += 1
        try:
            response = self._requester(**kwargs)
        except Exception as exc:
            raise TelemetryIncompleteError(
                "query embedding request failed without provider token telemetry"
            ) from exc
        try:
            payload = _response_object(response, "embedding response")
            usage = _embedding_usage(payload)
        except Exception as exc:
            raise TelemetryIncompleteError(str(exc)) from exc
        self._usage = StageUsage.combine((self._usage, usage))
        return _embedding_vector(payload, expected_dimension=self.dimension)


class PreparationStageError(RuntimeError):
    """Routing or planning failure with the usage recorded up to that point."""

    def __init__(
        self,
        stage: str,
        message: str,
        *,
        route_usage: StageUsage | None = None,
        planner_usage: StageUsage | None = None,
        artifact_paths: tuple[str, ...] = (),
        telemetry_complete: bool = True,
    ) -> None:
        if stage not in {"route", "planning"}:
            raise ValueError(f"unsupported preparation stage: {stage}")
        if type(telemetry_complete) is not bool:
            raise ValueError("telemetry_complete must be a boolean")
        super().__init__(message)
        self.stage = stage
        self.route_usage = route_usage or StageUsage()
        self.planner_usage = planner_usage or StageUsage()
        self.artifact_paths = tuple(artifact_paths)
        self.telemetry_complete = telemetry_complete


class SkillFabricMethod:
    """Prepare one slot through bundle, Codex exploration, route conversion, and Planner."""

    method_id = "skillfabric"

    def __init__(
        self,
        *,
        graph_workspace: str | Path,
        env_file: str | Path,
        explorer: Any,
        planner_api_key: str | None = None,
        planner_api_base: str | None = None,
        fabric: Any | None = None,
        build_bundle: Callable[..., Any] = build_router_bundle,
        materialize_task_wiki: Callable[..., Any] = materialize_task_wiki,
        validate_skill_package: Callable[..., Any] = validate_skill_package,
        route_from_skill_package: Callable[..., Any] = route_from_skill_package,
        embedding_provider: Any | None = None,
        expected_embedding_model_id: str | None = None,
        expected_embedding_dimension: int | None = None,
        seed_limit: int = 100,
        expanded_limit: int = 1000,
        max_depth: int = 2,
        planner_timeout_seconds: float = 0.0,
        planner_max_attempts: int = 2,
    ) -> None:
        self.graph_workspace = Path(graph_workspace).expanduser().resolve()
        self.env_file = Path(env_file).expanduser().resolve()
        self.explorer = explorer
        self.fabric = fabric
        if (planner_api_key is None) != (planner_api_base is None):
            raise ValueError("Planner API key and base URL must be provided together")
        for name, value in (
            ("planner_api_key", planner_api_key),
            ("planner_api_base", planner_api_base),
        ):
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be a non-empty string")
        self.planner_api_key = planner_api_key
        self.planner_api_base = planner_api_base
        for name, value in (
            ("seed_limit", seed_limit),
            ("expanded_limit", expanded_limit),
            ("planner_max_attempts", planner_max_attempts),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(max_depth) is not int or max_depth < 0:
            raise ValueError("max_depth must be a non-negative integer")
        if expanded_limit < seed_limit:
            raise ValueError("expanded_limit must be at least seed_limit")
        if (
            isinstance(planner_timeout_seconds, bool)
            or not isinstance(planner_timeout_seconds, (int, float))
            or not math.isfinite(planner_timeout_seconds)
            or planner_timeout_seconds < 0
        ):
            raise ValueError("planner_timeout_seconds must be finite and non-negative")
        self.seed_limit = seed_limit
        self.expanded_limit = expanded_limit
        self.max_depth = max_depth
        self.planner_timeout_seconds = float(planner_timeout_seconds)
        self.planner_max_attempts = planner_max_attempts
        self._build_bundle = build_bundle
        self._materialize_task_wiki = materialize_task_wiki
        self._validate_skill_package = validate_skill_package
        self._route_from_skill_package = route_from_skill_package
        self._embedding_provider = embedding_provider or MeteredEmbeddingProvider.from_env(
            self.env_file
        )
        self._requires_embedding_usage = build_bundle is build_router_bundle
        if build_bundle is _DEFAULT_BUILD_ROUTER_BUNDLE and (
            expected_embedding_model_id is None or expected_embedding_dimension is None
        ):
            raise ValueError(
                "default SkillFabric routing requires validated graph embedding identity"
            )
        if (expected_embedding_model_id is None) != (expected_embedding_dimension is None):
            raise ValueError("graph embedding model_id and dimension must be provided together")
        if expected_embedding_model_id is not None:
            if (
                not isinstance(expected_embedding_model_id, str)
                or not expected_embedding_model_id.strip()
                or expected_embedding_model_id != expected_embedding_model_id.strip()
            ):
                raise ValueError("expected embedding model_id must be a non-empty trimmed string")
            if type(expected_embedding_dimension) is not int or expected_embedding_dimension < 1:
                raise ValueError("expected embedding dimension must be a positive integer")
            if getattr(self._embedding_provider, "model_id", None) != expected_embedding_model_id:
                raise ValueError("embedding model_id does not match the validated graph")
            if getattr(self._embedding_provider, "dimension", None) != expected_embedding_dimension:
                raise ValueError("embedding dimension does not match the validated graph")

    def prepare_trial(self, context: TrialContext) -> PreparedTrial:
        if context.key.method_id != self.method_id:
            raise ValueError("TrialContext method does not match SkillFabricMethod")
        _validate_runtime_identity(context, self.explorer)
        route_root = context.artifact_root / "route"
        route_usage = StageUsage()
        route_artifacts: tuple[str, ...] = ()
        outcome: ExplorerOutcome | None = None
        bundle_completed = False
        try:
            route_root.mkdir(parents=True, exist_ok=False)
            bundle = self._build_bundle(
                RouterBundleConfig(
                    workspace=self.graph_workspace,
                    query=context.task_query,
                    env_file=self.env_file,
                    seed_limit=self.seed_limit,
                    expanded_limit=self.expanded_limit,
                    max_depth=self.max_depth,
                ),
                embedding_provider=self._embedding_provider,
            )
            bundle_completed = True
            task_wiki = self._materialize_task_wiki(
                self.graph_workspace,
                bundle,
                trace_dir=route_root,
            )
            outcome = self.explorer.explore(
                query=context.task_query,
                task_wiki_root=task_wiki.root,
                trace_dir=route_root,
            )
            if not isinstance(outcome, ExplorerOutcome):
                raise TypeError("explorer must return ExplorerOutcome")
            route_artifacts = outcome.artifact_paths
            embedding_usage = getattr(self._embedding_provider, "usage", None)
            if not isinstance(embedding_usage, StageUsage):
                raise TelemetryIncompleteError(
                    "query embedding provider did not expose token telemetry"
                )
            if not isinstance(outcome.usage, StageUsage):
                raise TelemetryIncompleteError("explorer did not expose token telemetry")
            if self._requires_embedding_usage and (
                embedding_usage.attempts != 1
                or not _embedding_attempts_match(
                    self._embedding_provider,
                    embedding_usage,
                )
            ):
                raise TelemetryIncompleteError(
                    "query embedding token telemetry is missing or ambiguous"
                )
            route_usage = StageUsage.combine((embedding_usage, outcome.usage))
            validation = self._validate_skill_package(
                outcome.package,
                task_wiki.root,
                max_selected_skills=10,
            )
            if not validation.valid:
                raise ValueError("; ".join(validation.errors) or "invalid SkillPackage")
            route = self._route_from_skill_package(outcome.package, bundle)
            route_path = route_root / "route.json"
            atomic_write_json(route_path, route.to_dict())
        except Exception as exc:
            embedding_usage = getattr(self._embedding_provider, "usage", None)
            if isinstance(exc, PreparationStageError):
                raise
            telemetry_complete = not isinstance(exc, TelemetryIncompleteError)
            if not isinstance(embedding_usage, StageUsage):
                telemetry_complete = False
            elif self._requires_embedding_usage:
                if not _embedding_attempts_match(
                    self._embedding_provider,
                    embedding_usage,
                ):
                    telemetry_complete = False
                elif embedding_usage.attempts == 0:
                    zero_usage_is_pre_request = not bundle_completed
                    telemetry_complete = telemetry_complete and zero_usage_is_pre_request
                elif embedding_usage.attempts != 1:
                    telemetry_complete = False
            usage_items: list[StageUsage] = []
            if isinstance(embedding_usage, StageUsage):
                usage_items.append(embedding_usage)
            if isinstance(outcome, ExplorerOutcome) and isinstance(
                outcome.usage,
                StageUsage,
            ):
                usage_items.append(outcome.usage)
            elif not isinstance(outcome, ExplorerOutcome):
                failed_usage = getattr(exc, "usage", None)
                if isinstance(failed_usage, StageUsage):
                    usage_items.append(failed_usage)
            if usage_items:
                route_usage = StageUsage.combine(usage_items)
            failed_artifacts = getattr(exc, "artifact_paths", ())
            if isinstance(failed_artifacts, tuple):
                route_artifacts = failed_artifacts
            raise PreparationStageError(
                "route",
                _safe_error(exc),
                route_usage=route_usage,
                artifact_paths=route_artifacts,
                telemetry_complete=telemetry_complete,
            ) from exc

        planner_usage_path = context.artifact_root / "logs" / "planner_usage.jsonl"
        execution_root = context.artifact_root / "execution_package"
        planner_usage = StageUsage()
        try:
            planner_workspace = _TrialPlannerWorkspace(
                self.graph_workspace,
                context.artifact_root,
            )
            with _formal_planner_network_policy():
                if self.fabric is not None:
                    package = self.fabric.plan(
                        context.task_query,
                        route=route,
                        package_root=execution_root,
                        usage_log_path=planner_usage_path,
                        env_file=self.env_file,
                        llm_model=f"openai/responses/{context.model}",
                        llm_reasoning_effort=context.reasoning_effort,
                        llm_api_key=self.planner_api_key,
                        llm_api_base=self.planner_api_base,
                        llm_timeout_seconds=self.planner_timeout_seconds,
                        planner_max_attempts=self.planner_max_attempts,
                        planner_retry_delay_seconds=0,
                    )
                else:
                    package = plan_execution_package(
                        planner_workspace,
                        route,
                        query=context.task_query,
                        package_root=execution_root,
                        usage_log_path=planner_usage_path,
                        env_file=self.env_file,
                        llm_model=f"openai/responses/{context.model}",
                        llm_reasoning_effort=context.reasoning_effort,
                        llm_api_key=self.planner_api_key,
                        llm_api_base=self.planner_api_base,
                        llm_timeout_seconds=self.planner_timeout_seconds,
                        planner_max_attempts=self.planner_max_attempts,
                        planner_retry_delay_seconds=0,
                    )
            prompt_path = Path(package.prompt_path)
            prompt = prompt_path.read_text(encoding="utf-8")
            planner_usage = _load_usage(planner_usage_path, expected_model=context.model)
        except Exception as exc:
            if planner_usage_path.is_file():
                try:
                    planner_usage = _load_usage(
                        planner_usage_path,
                        expected_model=context.model,
                        allow_rejected_only=True,
                    )
                except ValueError:
                    planner_usage = StageUsage()
            raise PreparationStageError(
                "planning",
                _safe_error(exc),
                route_usage=route_usage,
                planner_usage=planner_usage,
                artifact_paths=route_artifacts,
                telemetry_complete=planner_usage.attempts > 0,
            ) from exc

        artifact_paths = {
            _relative_to(context.artifact_root, route_path),
            _relative_to(context.artifact_root, prompt_path),
            _relative_to(context.artifact_root, planner_usage_path),
            *outcome.artifact_paths,
        }
        for path in artifact_paths:
            _validate_relative(path)
        return PreparedTrial.create(
            key=context.key,
            task_digest=context.task_digest,
            model=context.model,
            reasoning_effort=context.reasoning_effort,
            graph_build_id=context.graph_build_id,
            selected_canonical_ids=tuple(route.selected_skill_ids),
            method_prompt=prompt,
            route_usage=route_usage,
            planner_usage=planner_usage,
            artifact_paths=tuple(sorted(artifact_paths)),
        )


def _load_usage(
    path: Path,
    *,
    expected_model: str,
    allow_rejected_only: bool = False,
) -> StageUsage:
    try:
        rows = load_usage_records(path)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError("planner token telemetry is invalid") from exc
    if not rows:
        raise ValueError("planner token telemetry must contain at least one row")
    for row in rows:
        if row.operation != "planner.execution_prompt":
            raise ValueError("planner usage operation is invalid")
        if row.model.rstrip("/").rsplit("/", 1)[-1] != expected_model:
            raise ValueError("planner usage model does not match TrialContext")
        if row.status == "completed":
            if row.error is not None:
                raise ValueError("completed planner usage must not contain an error")
        elif row.status == "rejected":
            if not isinstance(row.error, str) or not row.error:
                raise ValueError("rejected planner usage must contain an error")
        else:
            raise ValueError("planner usage status must be completed or rejected")
        if row.estimated:
            raise ValueError("planner usage requires provider token telemetry")
        if row.total_tokens != row.prompt_tokens + row.completion_tokens:
            raise ValueError("planner usage total_tokens is inconsistent")
        if row.cached_prompt_tokens + row.cache_write_prompt_tokens > row.prompt_tokens:
            raise ValueError("planner cache token telemetry exceeds prompt_tokens")
    completed_indexes = [index for index, row in enumerate(rows) if row.status == "completed"]
    if len(completed_indexes) > 1 or (completed_indexes and completed_indexes[0] != len(rows) - 1):
        raise ValueError("planner token telemetry must contain exactly one terminal completed row")
    if not completed_indexes and not allow_rejected_only:
        raise ValueError("planner token telemetry must contain exactly one terminal completed row")
    costs = [row.cost_usd for row in rows]
    cost_usd = (
        sum(float(value) for value in costs)
        if costs
        and all(
            value is not None and row.pricing_known for value, row in zip(costs, rows, strict=True)
        )
        else None
    )
    return StageUsage(
        input_tokens=sum(row.prompt_tokens for row in rows),
        output_tokens=sum(row.completion_tokens for row in rows),
        cache_read_input_tokens=sum(row.cached_prompt_tokens for row in rows),
        cache_write_input_tokens=sum(row.cache_write_prompt_tokens for row in rows),
        attempts=len(rows),
        cost_usd=cost_usd,
    )


@contextmanager
def _formal_planner_network_policy():
    """Keep network retries disabled until the last concurrent Planner call exits."""

    global _PLANNER_NETWORK_POLICY_ACTIVE, _PLANNER_NETWORK_POLICY_ORIGINAL
    with _PLANNER_NETWORK_POLICY_LOCK:
        current = getattr(product_llm, "DEFAULT_NETWORK_RETRIES", None)
        if _PLANNER_NETWORK_POLICY_ACTIVE == 0:
            if type(current) is not int or current != _PRODUCT_DEFAULT_NETWORK_RETRIES:
                raise TelemetryIncompleteError(
                    "SkillFabric network retry default differs from the validated product contract"
                )
            _PLANNER_NETWORK_POLICY_ORIGINAL = current
            product_llm.DEFAULT_NETWORK_RETRIES = 0
        elif current != 0:
            raise TelemetryIncompleteError(
                "formal Planner network retry policy changed concurrently"
            )
        _PLANNER_NETWORK_POLICY_ACTIVE += 1
    try:
        yield
    finally:
        policy_changed = False
        with _PLANNER_NETWORK_POLICY_LOCK:
            _PLANNER_NETWORK_POLICY_ACTIVE -= 1
            if _PLANNER_NETWORK_POLICY_ACTIVE == 0:
                policy_changed = product_llm.DEFAULT_NETWORK_RETRIES != 0
                original = _PLANNER_NETWORK_POLICY_ORIGINAL
                _PLANNER_NETWORK_POLICY_ORIGINAL = None
                if original is not None:
                    product_llm.DEFAULT_NETWORK_RETRIES = original
        if policy_changed:
            raise TelemetryIncompleteError(
                "formal Planner network retry policy changed during a call"
            )


def _litellm_embedding(**kwargs: Any) -> Any:
    try:
        import litellm
    except ImportError as exc:  # pragma: no cover - dependency preflight owns this path.
        raise RuntimeError("litellm is required for query embeddings") from exc
    return litellm.embedding(**kwargs)


def _response_object(response: Any, label: str) -> dict[str, Any]:
    if hasattr(response, "model_dump"):
        response = response.model_dump()
    elif hasattr(response, "dict"):
        response = response.dict()
    if not isinstance(response, dict):
        raise ValueError(f"{label} must be an object")
    return response


def _embedding_vector(payload: dict[str, Any], *, expected_dimension: int) -> list[float]:
    data = payload.get("data")
    if not isinstance(data, list) or len(data) != 1 or not isinstance(data[0], dict):
        raise ValueError("embedding response must contain exactly one vector")
    if data[0].get("index", 0) != 0:
        raise ValueError("embedding response vector index must be zero")
    raw_vector = data[0].get("embedding")
    if not isinstance(raw_vector, list) or len(raw_vector) != expected_dimension:
        raise ValueError("embedding response dimension does not match the graph store")
    if any(
        isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
        for value in raw_vector
    ):
        raise ValueError("embedding response vector contains non-finite values")
    vector = [float(value) for value in raw_vector]
    if not any(value != 0.0 for value in vector):
        raise ValueError("embedding response vector must be non-zero")
    return vector


def _embedding_usage(payload: dict[str, Any]) -> StageUsage:
    usage = payload.get("usage")
    if hasattr(usage, "model_dump"):
        usage = usage.model_dump()
    elif hasattr(usage, "dict"):
        usage = usage.dict()
    if not isinstance(usage, dict):
        raise ValueError("embedding token telemetry is missing")
    input_tokens = usage.get("input_tokens", usage.get("prompt_tokens"))
    if type(input_tokens) is not int or input_tokens < 0:
        raise ValueError("embedding token telemetry input_tokens is invalid")
    total_tokens = usage.get("total_tokens", input_tokens)
    if type(total_tokens) is not int or total_tokens != input_tokens:
        raise ValueError("embedding token telemetry total_tokens is invalid")
    return StageUsage(input_tokens=input_tokens, attempts=1)


def _embedding_attempts_match(provider: Any, usage: StageUsage) -> bool:
    request_attempts = getattr(provider, "request_attempts", None)
    return type(request_attempts) is int and request_attempts == usage.attempts


def _validate_runtime_identity(context: TrialContext, explorer: Any) -> None:
    explorer_config = getattr(explorer, "config", None)
    if explorer_config is not None and (
        getattr(explorer_config, "model", None) != context.model
        or getattr(explorer_config, "reasoning_effort", None) != context.reasoning_effort
    ):
        raise ValueError("Codex explorer model/reasoning does not match TrialContext")


def _relative_to(root: Path, path: Path) -> str:
    resolved_root = root.resolve()
    resolved_path = path.resolve()
    try:
        return resolved_path.relative_to(resolved_root).as_posix()
    except ValueError as exc:
        raise ValueError(f"artifact escapes trial root: {path}") from exc


def _validate_relative(value: str) -> None:
    path = PurePosixPath(value)
    if not value or path.is_absolute() or ".." in path.parts or value != path.as_posix():
        raise ValueError(f"invalid relative artifact path: {value}")


__all__ = [
    "ExplorerOutcome",
    "MeteredEmbeddingProvider",
    "PreparationStageError",
    "SkillFabricMethod",
    "TelemetryIncompleteError",
]

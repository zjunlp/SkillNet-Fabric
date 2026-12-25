"""Resolve dependency cycles with an LLM."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Protocol

from skillfabric.graph.semantic.models import RelationDecision
from skillfabric.graph.semantic.projection import DependencyCycleError
from skillfabric.registry.models import SkillNode
from skillfabric.runtime.json_utils import parse_json_response
from skillfabric.runtime.llm import LLMConfig, LLMRequestError, litellm_completion
from skillfabric.runtime.usage import count_message_tokens

from skillfabric_experiments.graph_build.large_scale.prompting import (
    build_large_scale_cycle_messages,
)

_ACTION_FIELDS = frozenset({"pair_index", "action", "confidence", "reason"})
_ACTIONS = frozenset({"keep", "downgrade_to_compose", "remove"})


class CycleRequestGate(Protocol):
    """Account for every provider attempt made by one cycle adjudication."""

    def before_request(self, prompt_tokens: int) -> None: ...

    def on_transport_error(self, error: Exception) -> None: ...


@dataclass(slots=True)
class LargeScaleCycleAdjudicator:
    """Require the model to remove or downgrade at least one dependency per cycle."""

    config: LLMConfig
    max_response_attempts: int = 2
    transport_max_retries: int = 8
    retry_backoff_seconds: float = 8.0

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_response_attempts, bool)
            or not isinstance(self.max_response_attempts, int)
            or self.max_response_attempts < 1
        ):
            raise ValueError("max_response_attempts must be a positive integer")
        if (
            isinstance(self.transport_max_retries, bool)
            or not isinstance(self.transport_max_retries, int)
            or self.transport_max_retries < 0
        ):
            raise ValueError("transport_max_retries must be a non-negative integer")
        if (
            isinstance(self.retry_backoff_seconds, bool)
            or not isinstance(self.retry_backoff_seconds, (int, float))
            or not math.isfinite(self.retry_backoff_seconds)
            or self.retry_backoff_seconds < 0
        ):
            raise ValueError("retry_backoff_seconds must be a non-negative finite number")
        self.retry_backoff_seconds = float(self.retry_backoff_seconds)

    @property
    def model_id(self) -> str:
        return self.config.model

    @classmethod
    def from_env(
        cls,
        *,
        env_path: str | Path | None = None,
        max_response_attempts: int = 2,
        transport_max_retries: int = 8,
        retry_backoff_seconds: float = 8.0,
    ) -> LargeScaleCycleAdjudicator:
        return cls(
            LLMConfig.from_env(env_path=env_path),
            max_response_attempts=max_response_attempts,
            transport_max_retries=transport_max_retries,
            retry_backoff_seconds=retry_backoff_seconds,
        )

    def adjudicate(
        self,
        decisions: tuple[RelationDecision, ...],
        skills: dict[str, SkillNode],
        *,
        request_gate: CycleRequestGate | None = None,
    ) -> list[RelationDecision]:
        messages = build_large_scale_cycle_messages(decisions, skills)
        prompt_tokens = count_message_tokens(messages, model=self.config.model)
        last_error: Exception | None = None
        all_keep_seen = False
        for _attempt in range(self.max_response_attempts):
            try:
                response = self._complete(
                    messages,
                    cycle_pair_count=len(decisions),
                    prompt_tokens=prompt_tokens,
                    request_gate=request_gate,
                )
            except LLMRequestError as exc:
                if request_gate is not None:
                    raise
                raise DependencyCycleError(
                    f"cycle adjudication transport failed: {type(exc).__name__}: {exc}"
                ) from exc
            try:
                payload = parse_json_response(response)
                replacements = _replacements_from_payload(decisions, payload)
            except (TypeError, ValueError) as exc:
                last_error = exc
                continue
            if any(item.relation != "depend_on" for item in replacements):
                return replacements
            all_keep_seen = True

        if all_keep_seen:
            raise DependencyCycleError(
                "cycle adjudication did not weaken any hard dependency after "
                f"{self.max_response_attempts} standard attempts"
            )
        detail = "unknown invalid response" if last_error is None else str(last_error)
        raise DependencyCycleError(
            "cycle adjudication remained invalid after "
            f"{self.max_response_attempts} standard attempts: {detail}"
        ) from last_error

    def _complete(
        self,
        messages: list[dict[str, str]],
        *,
        cycle_pair_count: int,
        prompt_tokens: int,
        request_gate: CycleRequestGate | None,
    ) -> Any:
        attempts = 0
        while True:
            attempts += 1
            try:
                if request_gate is not None:
                    request_gate.before_request(prompt_tokens)
                return litellm_completion(
                    messages=messages,
                    config=self.config,
                    response_format={"type": "json_object"},
                    usage_operation="graph.large_scale_dependency_cycle",
                    usage_metadata={"cycle_pair_count": cycle_pair_count},
                )
            except LLMRequestError as exc:
                if request_gate is not None:
                    request_gate.on_transport_error(exc)
                if not exc.retryable or attempts > self.transport_max_retries:
                    raise
                if self.retry_backoff_seconds > 0:
                    time.sleep(self.retry_backoff_seconds * attempts)


def _replacements_from_payload(
    originals: tuple[RelationDecision, ...],
    payload: dict[str, Any],
) -> list[RelationDecision]:
    if set(payload) != {"decisions"} or not isinstance(payload["decisions"], list):
        raise ValueError("cycle adjudication must return exactly one decisions list")
    replacements: dict[int, RelationDecision] = {}
    for raw in payload["decisions"]:
        if not isinstance(raw, dict) or set(raw) != _ACTION_FIELDS:
            raise ValueError("cycle decisions must use the exact action schema")
        pair_index = raw.get("pair_index")
        if (
            isinstance(pair_index, bool)
            or not isinstance(pair_index, int)
            or pair_index < 0
            or pair_index >= len(originals)
        ):
            raise ValueError("cycle adjudication returned an unknown pair_index")
        if pair_index in replacements:
            raise ValueError("cycle adjudication returned a duplicate pair_index")
        replacements[pair_index] = _replacement_from_action(
            originals[pair_index],
            raw,
            pair_index=pair_index,
        )
    if set(replacements) != set(range(len(originals))):
        raise ValueError("cycle adjudication must cover every pair_index exactly once")
    return [replacements[index] for index in range(len(originals))]


def _replacement_from_action(
    original: RelationDecision,
    payload: dict[str, Any],
    *,
    pair_index: int,
) -> RelationDecision:
    if payload["pair_index"] != pair_index:
        raise ValueError(f"cycle action must use pair_index {pair_index}")
    if original.relation != "depend_on":
        raise ValueError("cycle actions may review only depend_on decisions")
    action = payload["action"]
    if not isinstance(action, str) or action not in _ACTIONS:
        raise ValueError("cycle action must be keep, downgrade_to_compose, or remove")
    confidence = payload["confidence"]
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise ValueError("cycle confidence must be a number")
    confidence = float(confidence)
    if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        raise ValueError("cycle confidence must be between 0 and 1")
    reason = payload["reason"]
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("cycle reason must be a non-empty string")
    updates: dict[str, Any] = {"confidence": confidence, "reason": reason.strip()}
    if action == "downgrade_to_compose":
        updates["relation"] = "compose_with"
    elif action == "remove":
        updates.update(
            relation="none",
            source_skill=original.candidate.skill_a,
            target_skill=original.candidate.skill_b,
            evidence=(),
        )
    return replace(original, **updates)


__all__ = ["CycleRequestGate", "LargeScaleCycleAdjudicator"]

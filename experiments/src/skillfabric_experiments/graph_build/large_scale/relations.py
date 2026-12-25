"""Deterministic multi-pair relation validation with pair-local recovery."""

from __future__ import annotations

import hashlib
import json
import sys
import threading
import time
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Collection
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Protocol

from skillfabric.graph.contracts.models import SkillContract
from skillfabric.graph.semantic.models import CandidatePair, RelationDecision
from skillfabric.graph.semantic.validation import (
    decision_from_judge_payload,
    decision_from_payload,
)
from skillfabric.registry.models import SkillNode
from skillfabric.runtime.jobs import (
    LLMJobBatchAbortedError,
    LLMJobOptions,
    LLMJobOutcome,
    run_llm_jobs,
)
from skillfabric.runtime.json_utils import parse_json_response
from skillfabric.runtime.llm import LLMConfig, LLMRequestError, litellm_completion
from skillfabric.runtime.usage import count_message_tokens

from skillfabric_experiments.core.artifacts import atomic_write_json
from skillfabric_experiments.graph_build.large_scale.checkpoint_cache import (
    CheckpointCacheError,
    JsonObjectCheckpointCache,
)
from skillfabric_experiments.graph_build.large_scale.prompting import (
    LARGE_SCALE_RELATION_PROMPT_FINGERPRINT,
    LARGE_SCALE_RELATION_PROMPT_ID,
    build_large_scale_relation_messages,
    relation_candidate_payload,
)


class LargeScaleRelationValidationError(RuntimeError):
    """A candidate pair could not receive one validated semantic decision."""


class _RequestRateLimiter:
    """One limiter shared by initial, fallback, and transport-retry requests."""

    def __init__(self, per_minute: float) -> None:
        self._interval = 60.0 / per_minute if per_minute > 0 else 0.0
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def wait(self) -> None:
        if self._interval <= 0:
            return
        with self._lock:
            now = time.monotonic()
            delay = self._next_allowed - now
            if delay > 0:
                time.sleep(delay)
                now = time.monotonic()
            self._next_allowed = now + self._interval


class RelationJudge(Protocol):
    model_id: str

    def judge(
        self,
        pairs: tuple[CandidatePair, ...],
        skills: dict[str, SkillNode],
        contracts: dict[str, SkillContract],
    ) -> dict[str, Any]: ...


@dataclass(slots=True)
class LargeScaleRelationJudge:
    """Production multi-pair judge using the isolated large-scale prompt."""

    config: LLMConfig

    @property
    def model_id(self) -> str:
        return self.config.model

    def count_request_tokens(
        self,
        pairs: tuple[CandidatePair, ...],
        skills: dict[str, SkillNode],
        contracts: dict[str, SkillContract],
    ) -> int:
        messages = build_large_scale_relation_messages(pairs, skills, contracts)
        return count_message_tokens(messages, model=self.config.model)

    def judge(
        self,
        pairs: tuple[CandidatePair, ...],
        skills: dict[str, SkillNode],
        contracts: dict[str, SkillContract],
    ) -> dict[str, Any]:
        response = litellm_completion(
            messages=build_large_scale_relation_messages(pairs, skills, contracts),
            config=self.config,
            response_format={"type": "json_object"},
            usage_operation="graph.large_scale_semantic_relation",
            usage_metadata={"candidate_pairs": [list(pair.key) for pair in pairs]},
        )
        return parse_json_response(response)


@dataclass(frozen=True, slots=True)
class _Pending:
    index: int
    pair: CandidatePair
    cache_key: str
    response_retry_count: int = 0


@dataclass(frozen=True, slots=True)
class _BatchResult:
    accepted: tuple[tuple[_Pending, RelationDecision], ...]
    unresolved: tuple[_Pending, ...]
    malformed: bool = False
    error: BaseException | None = None


@dataclass(frozen=True, slots=True)
class _RoundStats:
    accepted_pair_count: int
    batch_count: int
    pair_attempt_count: int
    complete_batch_count: int


def group_candidate_pairs(
    pairs: list[CandidatePair] | tuple[CandidatePair, ...],
    *,
    max_pairs: int,
    max_prompt_tokens: int,
    count_tokens: Callable[[tuple[CandidatePair, ...]], int],
) -> list[tuple[CandidatePair, ...]]:
    """Group pairs deterministically while maximizing one shared endpoint."""

    if max_pairs < 1 or max_prompt_tokens < 1:
        raise ValueError("relation batch limits must be positive")
    ordered = list(pairs)
    batches: list[tuple[CandidatePair, ...]] = []
    endpoint_counts = Counter(endpoint for pair in ordered for endpoint in pair.key)
    endpoint_pairs: dict[str, deque[int]] = defaultdict(deque)
    for index, pair in enumerate(ordered):
        for endpoint in pair.key:
            endpoint_pairs[endpoint].append(index)
    active = [True] * len(ordered)
    active_count = len(ordered)
    seed_index = 0
    while active_count:
        while not active[seed_index]:
            seed_index += 1
        seed = ordered[seed_index]
        anchor = min(seed.key, key=lambda value: (-endpoint_counts[value], value))
        anchor_pairs = endpoint_pairs[anchor]
        while anchor_pairs and not active[anchor_pairs[0]]:
            anchor_pairs.popleft()
        candidate_indexes: list[int] = []
        for index in anchor_pairs:
            if active[index]:
                candidate_indexes.append(index)
                if len(candidate_indexes) == max_pairs:
                    break
        candidates = [ordered[index] for index in candidate_indexes]
        batch: tuple[CandidatePair, ...] = ()
        candidate_size = len(candidates)
        sizes = [candidate_size]
        fallback_size = 1 << (candidate_size.bit_length() - 1)
        if fallback_size == candidate_size:
            fallback_size //= 2
        while fallback_size >= 1:
            sizes.append(fallback_size)
            fallback_size //= 2
        for size in sizes:
            proposed = tuple(candidates[:size])
            token_count = count_tokens(proposed)
            if isinstance(token_count, bool) or not isinstance(token_count, int) or token_count < 1:
                raise ValueError("relation prompt token count must be a positive integer")
            if token_count <= max_prompt_tokens:
                batch = proposed
                break
            if size == 1:
                raise LargeScaleRelationValidationError(
                    f"single relation request exceeds {max_prompt_tokens} prompt tokens: "
                    f"{proposed[0].key} requires {token_count}"
                )
        for index in candidate_indexes[: len(batch)]:
            if not active[index]:
                raise LargeScaleRelationValidationError(
                    "relation grouping selected an inactive candidate"
                )
            active[index] = False
            active_count -= 1
            for endpoint in ordered[index].key:
                endpoint_counts[endpoint] -= 1
        batches.append(batch)
    return batches


def validate_candidate_pairs_batched(
    pairs: list[CandidatePair] | tuple[CandidatePair, ...],
    skills: list[SkillNode],
    contracts: dict[str, SkillContract],
    *,
    judge: RelationJudge,
    cache_path: str | Path | None = None,
    job_options: LLMJobOptions | None = None,
    max_pairs: int = 4,
    max_prompt_tokens: int = 48_000,
    count_request_tokens: Callable[[tuple[CandidatePair, ...]], int] | None = None,
    allowed_orphan_cache_keys: Collection[str] = (),
) -> list[RelationDecision]:
    """Judge every candidate once, recovering malformed batches at pair granularity."""

    skills_by_id = {skill.id: skill for skill in skills}
    if set(skills_by_id) != set(contracts):
        raise LargeScaleRelationValidationError(
            "skill and contract ids must match before relation validation"
        )
    ordered_pairs = list(pairs)
    if len({pair.key for pair in ordered_pairs}) != len(ordered_pairs):
        raise LargeScaleRelationValidationError("candidate pairs must be unique")
    options = (job_options or LLMJobOptions()).normalized()
    cache = JsonObjectCheckpointCache(cache_path, interval=options.checkpoint_interval)
    try:
        cached_payloads = cache.load()
    except CheckpointCacheError as exc:
        raise LargeScaleRelationValidationError(f"invalid relation cache: {exc}") from exc

    records: list[RelationDecision | None] = [None] * len(ordered_pairs)
    pending: list[_Pending] = []
    orphan_cache_keys = set(cached_payloads)
    for index, pair in enumerate(ordered_pairs):
        key = _cache_key(pair, skills_by_id, contracts, judge.model_id)
        orphan_cache_keys.discard(key)
        payload = cached_payloads.get(key)
        if payload is None:
            pending.append(_Pending(index=index, pair=pair, cache_key=key))
            continue
        try:
            records[index] = decision_from_payload(
                pair,
                payload,
                skills_by_id,
                cache_hit=True,
            )
        except (TypeError, ValueError) as exc:
            raise LargeScaleRelationValidationError(
                f"invalid relation cache for {pair.key}: {exc}"
            ) from exc
    allowed_orphans = set(allowed_orphan_cache_keys)
    if any(not isinstance(key, str) for key in allowed_orphans):
        raise ValueError("allowed orphan relation cache keys must be strings")
    unexpected_orphans = orphan_cache_keys - allowed_orphans
    if unexpected_orphans:
        raise LargeScaleRelationValidationError(
            f"relation cache contains {len(unexpected_orphans)} entries not represented "
            "by the current candidate set"
        )
    sys.stderr.write(
        "[relation] cache scan "
        f"hits={len(ordered_pairs) - len(pending)} pending={len(pending)} "
        f"allowed_orphans={len(orphan_cache_keys)} total={len(ordered_pairs)}\n"
    )
    sys.stderr.flush()

    token_counter = count_request_tokens
    if token_counter is None:
        judge_counter = getattr(judge, "count_request_tokens", None)
        if not callable(judge_counter):
            raise ValueError("relation judge must provide a prompt token counter")

        def token_counter(request: tuple[CandidatePair, ...]) -> int:
            return judge_counter(request, skills_by_id, contracts)

    pair_batches = group_candidate_pairs(
        [item.pair for item in pending],
        max_pairs=max_pairs,
        max_prompt_tokens=max_prompt_tokens,
        count_tokens=token_counter,
    )
    by_key = {item.pair.key: item for item in pending}
    queue = [tuple(by_key[pair.key] for pair in batch) for batch in pair_batches]
    completed = len(ordered_pairs) - len(pending)
    initial_batch_count = len(queue)
    initial_pair_count = sum(len(batch) for batch in queue)
    initial_accepted_pair_count = 0
    initial_complete_batch_count = 0
    fallback_batch_count = 0
    fallback_pair_attempt_count = 0
    total_batch_request_count = 0
    round_index = 0
    request_limiter = _RequestRateLimiter(options.rate_limit_per_minute)
    try:
        while queue:
            round_stats, queue = _run_round(
                queue,
                records=records,
                cache=cache,
                judge=judge,
                skills=skills_by_id,
                contracts=contracts,
                options=options,
                total=len(ordered_pairs),
                completed_before=completed,
                request_limiter=request_limiter,
            )
            completed += round_stats.accepted_pair_count
            total_batch_request_count += round_stats.batch_count
            if round_index == 0:
                initial_accepted_pair_count = round_stats.accepted_pair_count
                initial_complete_batch_count = round_stats.complete_batch_count
            else:
                fallback_batch_count += round_stats.batch_count
                fallback_pair_attempt_count += round_stats.pair_attempt_count
            round_index += 1
    except BaseException:
        _flush(cache)
        raise
    _flush(cache)
    if any(record is None for record in records):
        raise LargeScaleRelationValidationError("relation validation left unresolved pairs")
    try:
        cache.compact()
    except CheckpointCacheError as exc:
        raise LargeScaleRelationValidationError(f"failed to compact relation cache: {exc}") from exc
    decisions = [record for record in records if record is not None]
    if cache_path is not None:
        cache_file = Path(cache_path)
        atomic_write_json(
            cache_file.with_name(f"{cache_file.stem}.metrics.json"),
            {
                "schema_version": 1,
                "total_pair_count": len(ordered_pairs),
                "cache_hit_pair_count": len(ordered_pairs) - len(pending),
                "initial_batch_count": initial_batch_count,
                "initial_complete_batch_count": initial_complete_batch_count,
                "initial_pair_count": initial_pair_count,
                "initial_accepted_pair_count": initial_accepted_pair_count,
                "fallback_batch_count": fallback_batch_count,
                "fallback_pair_attempt_count": fallback_pair_attempt_count,
                "total_batch_request_count": total_batch_request_count,
                "closed_pair_count": len(decisions),
            },
        )
    return decisions


def _run_round(
    queue: list[tuple[_Pending, ...]],
    *,
    records: list[RelationDecision | None],
    cache: JsonObjectCheckpointCache,
    judge: RelationJudge,
    skills: dict[str, SkillNode],
    contracts: dict[str, SkillContract],
    options: LLMJobOptions,
    total: int,
    completed_before: int,
    request_limiter: _RequestRateLimiter,
) -> tuple[_RoundStats, list[tuple[_Pending, ...]]]:
    next_queue: list[tuple[_Pending, ...]] = []
    accepted_count = 0
    complete_batch_count = 0

    def worker(batch: tuple[_Pending, ...]) -> _BatchResult:
        request = tuple(item.pair for item in batch)
        try:
            request_limiter.wait()
            payload = judge.judge(request, skills, contracts)
        except LLMRequestError:
            raise
        except (TypeError, ValueError) as exc:
            return _BatchResult(accepted=(), unresolved=batch, malformed=True, error=exc)
        return _parse_batch(batch, payload, skills)

    silent_options = replace(options, progress_every=0, rate_limit_per_minute=0)

    def accept(outcome: LLMJobOutcome[_BatchResult]) -> None:
        nonlocal accepted_count, complete_batch_count
        result = outcome.value
        if not isinstance(result, _BatchResult):
            raise LargeScaleRelationValidationError("invalid internal batch result")
        for item, decision in result.accepted:
            if records[item.index] is not None:
                raise LargeScaleRelationValidationError("relation pair was accepted twice")
            records[item.index] = decision
            cache.record(item.cache_key, decision.judge_dict())
            accepted_count += 1
            _log_progress(completed_before + accepted_count, total, options.progress_every)
        if (
            not result.malformed
            and not result.unresolved
            and len(result.accepted) == len(outcome.item)
        ):
            complete_batch_count += 1
        if result.malformed:
            next_queue.extend(_split_or_fail(outcome.item, result.error))
        else:
            next_queue.extend(_retry_unresolved(result.unresolved))

    try:
        outcomes = run_llm_jobs(
            queue,
            worker,
            options=silent_options,
            label="relation",
            on_success=accept,
        )
    except LLMJobBatchAbortedError as exc:
        raise LargeScaleRelationValidationError(f"relation transport batch aborted: {exc}") from exc
    for outcome in outcomes:
        if outcome.ok:
            continue
        error = outcome.error or RuntimeError("unknown relation transport failure")
        if isinstance(error, LLMRequestError):
            raise LargeScaleRelationValidationError(
                f"relation transport failed for {[item.pair.key for item in outcome.item]}: "
                f"{type(error).__name__}: {error}"
            ) from error
        raise LargeScaleRelationValidationError(
            f"relation worker failed for {[item.pair.key for item in outcome.item]}: "
            f"{type(error).__name__}: {error}"
        ) from error
    return (
        _RoundStats(
            accepted_pair_count=accepted_count,
            batch_count=len(queue),
            pair_attempt_count=sum(len(batch) for batch in queue),
            complete_batch_count=complete_batch_count,
        ),
        next_queue,
    )


def _parse_batch(
    batch: tuple[_Pending, ...],
    payload: Any,
    skills: dict[str, SkillNode],
) -> _BatchResult:
    if not isinstance(payload, dict) or set(payload) != {"decisions"}:
        return _BatchResult(accepted=(), unresolved=batch, malformed=True)
    raw_decisions = payload.get("decisions")
    if not isinstance(raw_decisions, list):
        return _BatchResult(accepted=(), unresolved=batch, malformed=True)
    indexes = [raw.get("pair_index") for raw in raw_decisions if isinstance(raw, dict)]
    duplicates = {index for index, count in Counter(indexes).items() if count > 1}
    accepted: dict[int, RelationDecision] = {}
    for raw in raw_decisions:
        if not isinstance(raw, dict):
            continue
        index = raw.get("pair_index")
        if isinstance(index, bool) or not isinstance(index, int):
            continue
        if index < 0 or index >= len(batch) or index in duplicates:
            continue
        try:
            accepted[index] = decision_from_judge_payload(
                batch[index].pair,
                raw,
                skills,
                pair_index=index,
            )
        except (TypeError, ValueError):
            continue
    unresolved = tuple(item for index, item in enumerate(batch) if index not in accepted)
    return _BatchResult(
        accepted=tuple((batch[index], accepted[index]) for index in sorted(accepted)),
        unresolved=unresolved,
    )


def _split_or_fail(
    batch: tuple[_Pending, ...],
    error: BaseException | None,
) -> list[tuple[_Pending, ...]]:
    if len(batch) == 1:
        suffix = "" if error is None else f": {type(error).__name__}: {error}"
        raise LargeScaleRelationValidationError(
            f"single-pair relation validation failed for {batch[0].pair.key}{suffix}"
        ) from error
    midpoint = len(batch) // 2
    return [batch[:midpoint], batch[midpoint:]]


def _retry_unresolved(
    unresolved: tuple[_Pending, ...],
) -> list[tuple[_Pending, ...]]:
    retries: list[tuple[_Pending, ...]] = []
    for item in unresolved:
        if item.response_retry_count >= 1:
            raise LargeScaleRelationValidationError(
                f"single-pair relation validation failed for {item.pair.key}: "
                "response remained missing, duplicated, or invalid after a fresh retry"
            )
        retries.append((replace(item, response_retry_count=item.response_retry_count + 1),))
    return retries


def _cache_key(
    pair: CandidatePair,
    skills: dict[str, SkillNode],
    contracts: dict[str, SkillContract],
    model_id: str,
) -> str:
    payload = {
        "prompt_name": LARGE_SCALE_RELATION_PROMPT_ID,
        "prompt_fingerprint": LARGE_SCALE_RELATION_PROMPT_FINGERPRINT,
        "model_id": model_id,
        "pair": list(pair.key),
        "pair_input": relation_candidate_payload(pair, pair_index=0),
        "skills": {skill_id: skills[skill_id].content_hash for skill_id in pair.key},
        "contracts": {skill_id: contracts[skill_id].to_dict() for skill_id in pair.key},
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _flush(cache: JsonObjectCheckpointCache) -> None:
    try:
        cache.flush()
    except CheckpointCacheError as exc:
        raise LargeScaleRelationValidationError(
            f"failed to checkpoint relation cache: {exc}"
        ) from exc


def _log_progress(completed: int, total: int, every: int) -> None:
    if every <= 0 or (completed != total and completed % every != 0):
        return
    sys.stderr.write(f"[relation] completed {completed}/{total}\n")
    sys.stderr.flush()


__all__ = [
    "LargeScaleRelationJudge",
    "LargeScaleRelationValidationError",
    "group_candidate_pairs",
    "validate_candidate_pairs_batched",
]

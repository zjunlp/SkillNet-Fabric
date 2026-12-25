"""Concurrent, resumable projection of dependency cycles."""

from __future__ import annotations

import hashlib
import json
import math
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from skillfabric.graph.semantic.models import GraphProjectionResult, RelationDecision
from skillfabric.graph.semantic.projection import (
    DependencyCycleError,
    _edge_from_decision,
    _validate_cycle_replacement,
    _validate_projection_decision,
)
from skillfabric.registry.models import SkillNode
from skillfabric.runtime.jobs import (
    LLMJobBatchAbortedError,
    LLMJobOptions,
    LLMJobOutcome,
    run_llm_jobs,
)
from skillfabric.runtime.usage import count_message_tokens

from skillfabric_experiments.core.artifacts import atomic_write_json
from skillfabric_experiments.graph_build.large_scale.cycle_checkpoint import (
    CycleCheckpointIdentity,
    CycleProjectionCheckpoint,
    CycleResponseRecord,
    CycleWaveManifest,
    ReplacementRecord,
)
from skillfabric_experiments.graph_build.large_scale.cycle_graph import (
    DependencyCycle,
    DependencyGraphStats,
    analyze_dependency_graph,
    select_cycle_batch,
)
from skillfabric_experiments.graph_build.large_scale.cycles import LargeScaleCycleAdjudicator
from skillfabric_experiments.graph_build.large_scale.prompting import (
    LARGE_SCALE_CYCLE_PROMPT_FINGERPRINT,
    LARGE_SCALE_CYCLE_PROMPT_ID,
    build_large_scale_cycle_messages,
)

CYCLE_PROJECTION_STRATEGY_VERSION = "scc-edge-disjoint-v1"
_STRATEGY_VERSION = CYCLE_PROJECTION_STRATEGY_VERSION


class CycleProjectionBudgetExceeded(DependencyCycleError):
    """The resumable projection attempt reached a configured work budget."""


@dataclass(frozen=True, slots=True)
class CycleProjectionOptions:
    concurrency_tiers: tuple[int, ...] = (192, 256, 384)
    max_inflight_prompt_tokens: int = 12_000_000
    rate_limit_per_minute: float = 900.0
    max_cycle_reviews: int = 8_000
    max_provider_attempts: int = 16_000
    max_estimated_prompt_tokens: int = 1_200_000_000
    max_wall_seconds: float = 12 * 60 * 60
    circuit_breaker_threshold: int = 10
    progress_every: int = 10

    def __post_init__(self) -> None:
        if (
            not isinstance(self.concurrency_tiers, tuple)
            or not self.concurrency_tiers
            or any(
                isinstance(value, bool) or not isinstance(value, int) or value < 1
                for value in self.concurrency_tiers
            )
        ):
            raise ValueError("concurrency_tiers must contain positive integers")
        if any(
            left >= right
            for left, right in zip(
                self.concurrency_tiers,
                self.concurrency_tiers[1:],
                strict=False,
            )
        ):
            raise ValueError("concurrency_tiers must be strictly increasing")
        for name in (
            "max_inflight_prompt_tokens",
            "max_cycle_reviews",
            "max_provider_attempts",
            "max_estimated_prompt_tokens",
            "circuit_breaker_threshold",
            "progress_every",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        value = self.rate_limit_per_minute
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or float(value) < 0
        ):
            raise ValueError("rate_limit_per_minute must be non-negative and finite")
        value = self.max_wall_seconds
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or float(value) <= 0
        ):
            raise ValueError("max_wall_seconds must be positive and finite")

    def concurrency_for_wave(self, wave_index: int) -> int:
        if isinstance(wave_index, bool) or not isinstance(wave_index, int) or wave_index < 1:
            raise ValueError("wave_index must be a positive integer")
        return self.concurrency_tiers[min(wave_index - 1, len(self.concurrency_tiers) - 1)]

    def concurrency_for_tier(self, tier_index: int) -> int:
        if (
            isinstance(tier_index, bool)
            or not isinstance(tier_index, int)
            or not 0 <= tier_index < len(self.concurrency_tiers)
        ):
            raise ValueError("tier_index is outside configured concurrency tiers")
        return self.concurrency_tiers[tier_index]

    def next_tier_index(
        self,
        tier_index: int,
        *,
        had_transport_errors: bool,
    ) -> int:
        self.concurrency_for_tier(tier_index)
        if not isinstance(had_transport_errors, bool):
            raise ValueError("had_transport_errors must be a boolean")
        if had_transport_errors:
            return max(0, tier_index - 1)
        return min(len(self.concurrency_tiers) - 1, tier_index + 1)


class CycleRequestController:
    """Thread-safe global limiter and hard budget for every provider attempt."""

    def __init__(
        self,
        options: CycleProjectionOptions,
        *,
        checkpoint: CycleProjectionCheckpoint | None = None,
        clock: Any = time.monotonic,
        sleeper: Any = time.sleep,
    ) -> None:
        self.options = options
        self._checkpoint = checkpoint
        self._clock = clock
        self._sleeper = sleeper
        self._started = float(clock())
        self._next_allowed = self._started
        self._interval = (
            0.0 if options.rate_limit_per_minute == 0 else 60.0 / options.rate_limit_per_minute
        )
        self._lock = threading.Lock()
        self._provider_attempt_count = (
            0 if checkpoint is None else checkpoint.provider_attempt_count
        )
        self._estimated_prompt_tokens = (
            0 if checkpoint is None else checkpoint.estimated_prompt_tokens
        )
        self._transport_failure_count = (
            0 if checkpoint is None else checkpoint.transport_failure_count
        )
        self._elapsed_offset = 0.0 if checkpoint is None else checkpoint.elapsed_seconds

    @property
    def provider_attempt_count(self) -> int:
        with self._lock:
            return self._provider_attempt_count

    @property
    def estimated_prompt_tokens(self) -> int:
        with self._lock:
            return self._estimated_prompt_tokens

    @property
    def transport_failure_count(self) -> int:
        with self._lock:
            return self._transport_failure_count

    @property
    def elapsed_seconds(self) -> float:
        return self._elapsed_at(float(self._clock()))

    def accounting_snapshot(self) -> tuple[int, int, int, float]:
        with self._lock:
            return (
                self._provider_attempt_count,
                self._estimated_prompt_tokens,
                self._transport_failure_count,
                self._elapsed_at(float(self._clock())),
            )

    def before_request(self, prompt_tokens: int) -> None:
        if (
            isinstance(prompt_tokens, bool)
            or not isinstance(prompt_tokens, int)
            or prompt_tokens < 1
        ):
            raise ValueError("prompt_tokens must be a positive integer")
        with self._lock:
            now = float(self._clock())
            elapsed = self._elapsed_at(now)
            if elapsed >= self.options.max_wall_seconds:
                self._persist_locked(elapsed)
                raise CycleProjectionBudgetExceeded("cycle projection wall-time budget exhausted")
            if self._provider_attempt_count + 1 > self.options.max_provider_attempts:
                self._persist_locked(elapsed)
                raise CycleProjectionBudgetExceeded(
                    "cycle projection provider attempt budget exhausted"
                )
            if (
                self._estimated_prompt_tokens + prompt_tokens
                > self.options.max_estimated_prompt_tokens
            ):
                self._persist_locked(elapsed)
                raise CycleProjectionBudgetExceeded(
                    "cycle projection estimated prompt-token budget exhausted"
                )
            scheduled = max(now, self._next_allowed)
            if self._elapsed_at(scheduled) >= self.options.max_wall_seconds:
                self._persist_locked(elapsed)
                raise CycleProjectionBudgetExceeded("cycle projection wall-time budget exhausted")
            self._next_allowed = scheduled + self._interval
            self._provider_attempt_count += 1
            self._estimated_prompt_tokens += prompt_tokens
            self._persist_locked(elapsed)
        delay = scheduled - float(self._clock())
        if delay > 0:
            self._sleeper(delay)

    def on_transport_error(self, _error: Exception) -> None:
        with self._lock:
            self._transport_failure_count += 1
            self._persist_locked(self._elapsed_at(float(self._clock())))

    def persist_elapsed(self) -> None:
        with self._lock:
            self._persist_locked(self._elapsed_at(float(self._clock())))

    def _elapsed_at(self, now: float) -> float:
        return max(0.0, self._elapsed_offset + now - self._started)

    def _persist_locked(self, elapsed_seconds: float) -> None:
        if self._checkpoint is None:
            return
        self._checkpoint.record_accounting(
            provider_attempt_count=self._provider_attempt_count,
            estimated_prompt_tokens=self._estimated_prompt_tokens,
            transport_failure_count=self._transport_failure_count,
            elapsed_seconds=elapsed_seconds,
        )


def project_relation_decisions_batched(
    decisions: Sequence[RelationDecision],
    skills: Sequence[SkillNode],
    *,
    cycle_adjudicator: LargeScaleCycleAdjudicator,
    checkpoint_root: str | Path,
    report_path: str | Path,
    base_relation_sha256: str,
    options: CycleProjectionOptions,
) -> GraphProjectionResult:
    """Project decisions through checkpointed edge-disjoint cycle waves."""

    skills_by_id = {skill.id: skill for skill in skills}
    base: dict[tuple[str, str], RelationDecision] = {}
    for decision in decisions:
        key = decision.candidate.key
        if key in base:
            raise ValueError("each unordered skill pair must have one decision")
        _validate_projection_decision(decision, skills_by_id)
        base[key] = decision
    reasoning_effort = getattr(getattr(cycle_adjudicator, "config", None), "reasoning_effort", None)
    identity = CycleCheckpointIdentity(
        strategy_version=_STRATEGY_VERSION,
        base_relation_sha256=base_relation_sha256,
        prompt_id=LARGE_SCALE_CYCLE_PROMPT_ID,
        prompt_fingerprint=LARGE_SCALE_CYCLE_PROMPT_FINGERPRINT,
        model=cycle_adjudicator.model_id,
        reasoning_effort=reasoning_effort or "medium",
    )
    checkpoint = CycleProjectionCheckpoint.open(checkpoint_root, identity)
    current = dict(base)
    _apply_overlay(current, checkpoint.overlay, skills_by_id)
    checkpoint.cap_concurrency_tier_index(len(options.concurrency_tiers) - 1)
    controller = CycleRequestController(options, checkpoint=checkpoint)

    while True:
        analysis = analyze_dependency_graph(current.values())
        if analysis.stats.cyclic_scc_count == 0:
            if checkpoint.pending_wave is not None:
                raise DependencyCycleError(
                    "cycle checkpoint has a pending wave after the graph became acyclic"
                )
            if not checkpoint.complete:
                checkpoint.mark_complete()
            controller.persist_elapsed()
            _write_report(
                report_path,
                checkpoint=checkpoint,
                controller=controller,
                stats=analysis.stats,
                state="complete",
            )
            return _projection_result(current, checkpoint.cycle_review_count)
        if checkpoint.complete:
            raise DependencyCycleError(
                "complete cycle checkpoint still produces a dependency cycle"
            )

        if checkpoint.pending_wave is None:
            manifest = _start_new_wave(
                current,
                skills_by_id,
                cycle_adjudicator,
                checkpoint,
                analysis.stats,
                options,
            )
        else:
            manifest = checkpoint.pending_wave
            if manifest.graph_digest != _dependency_graph_digest(current.values()):
                raise DependencyCycleError(
                    "pending cycle wave graph digest does not match current decisions"
                )
            if manifest.transport_failure_count_at_start > checkpoint.transport_failure_count:
                raise DependencyCycleError(
                    "pending cycle wave transport baseline exceeds persisted accounting"
                )
        missing = checkpoint.missing_slots()
        effective_concurrency = _effective_wave_concurrency(
            manifest,
            pending_count=len(missing),
            options=options,
        )
        if (
            checkpoint.cycle_review_count + len(manifest.cycle_pair_keys)
            > options.max_cycle_reviews
        ):
            controller.persist_elapsed()
            _write_report(
                report_path,
                checkpoint=checkpoint,
                controller=controller,
                stats=analysis.stats,
                state="budget_exhausted",
                active_wave=manifest,
                effective_concurrency=effective_concurrency,
            )
            raise CycleProjectionBudgetExceeded("cycle review budget exhausted")

        _write_report(
            report_path,
            checkpoint=checkpoint,
            controller=controller,
            stats=analysis.stats,
            state="running",
            active_wave=manifest,
            effective_concurrency=effective_concurrency,
        )
        if missing:
            try:
                _run_missing_slots(
                    missing,
                    manifest,
                    current,
                    skills_by_id,
                    cycle_adjudicator,
                    checkpoint,
                    controller,
                    options,
                    report_path=report_path,
                    stats=analysis.stats,
                    effective_concurrency=effective_concurrency,
                )
            except CycleProjectionBudgetExceeded:
                controller.persist_elapsed()
                _write_report(
                    report_path,
                    checkpoint=checkpoint,
                    controller=controller,
                    stats=analysis.stats,
                    state="budget_exhausted",
                    active_wave=manifest,
                    effective_concurrency=effective_concurrency,
                )
                raise
            except Exception:
                controller.persist_elapsed()
                _write_report(
                    report_path,
                    checkpoint=checkpoint,
                    controller=controller,
                    stats=analysis.stats,
                    state="interrupted",
                    active_wave=manifest,
                    effective_concurrency=effective_concurrency,
                )
                raise
        controller.persist_elapsed()
        had_transport_errors = (
            checkpoint.transport_failure_count > manifest.transport_failure_count_at_start
        )
        checkpoint.commit_wave(
            next_concurrency_tier_index=options.next_tier_index(
                checkpoint.concurrency_tier_index,
                had_transport_errors=had_transport_errors,
            )
        )
        _apply_overlay(current, checkpoint.overlay, skills_by_id)
        updated = analyze_dependency_graph(current.values())
        _write_report(
            report_path,
            checkpoint=checkpoint,
            controller=controller,
            stats=updated.stats,
            state="running",
        )
        sys.stderr.write(
            "[projection] committed "
            f"wave={manifest.wave_index} reviews={checkpoint.cycle_review_count} "
            f"cyclic_sccs={updated.stats.cyclic_scc_count} "
            f"cyclic_edges={updated.stats.cyclic_edge_count}\n"
        )
        sys.stderr.flush()


def _start_new_wave(
    current: dict[tuple[str, str], RelationDecision],
    skills: dict[str, SkillNode],
    adjudicator: LargeScaleCycleAdjudicator,
    checkpoint: CycleProjectionCheckpoint,
    stats: DependencyGraphStats,
    options: CycleProjectionOptions,
) -> CycleWaveManifest:
    concurrency = options.concurrency_for_tier(checkpoint.concurrency_tier_index)
    batch = select_cycle_batch(current.values(), max_cycles=concurrency)
    if not batch.cycles:
        raise DependencyCycleError(
            "cyclic dependency graph did not yield a concrete edge-disjoint cycle"
        )
    selected: list[DependencyCycle] = []
    prompt_total = 0
    for cycle in batch.cycles:
        cycle_decisions = _cycle_decisions(cycle.pair_keys, current)
        prompt_tokens = count_message_tokens(
            build_large_scale_cycle_messages(cycle_decisions, skills),
            model=adjudicator.model_id,
        )
        if prompt_tokens > options.max_inflight_prompt_tokens and not selected:
            raise DependencyCycleError(
                "one dependency cycle exceeds the in-flight prompt-token budget"
            )
        if prompt_total + prompt_tokens > options.max_inflight_prompt_tokens:
            continue
        selected.append(cycle)
        prompt_total += prompt_tokens
    if not selected:
        raise DependencyCycleError("cycle wave token budget selected no concrete cycles")
    manifest = CycleWaveManifest(
        wave_index=checkpoint.next_wave,
        graph_digest=_dependency_graph_digest(current.values()),
        cycle_pair_keys=tuple(cycle.pair_keys for cycle in selected),
        concurrency=min(concurrency, len(selected)),
        max_inflight_prompt_tokens=options.max_inflight_prompt_tokens,
        rate_limit_per_minute=options.rate_limit_per_minute,
        transport_failure_count_at_start=checkpoint.transport_failure_count,
    )
    checkpoint.start_wave(manifest)
    sys.stderr.write(
        "[projection] selected "
        f"wave={manifest.wave_index} cycles={len(selected)} "
        f"concurrency={manifest.concurrency} prompt_tokens={prompt_total} "
        f"cyclic_sccs={stats.cyclic_scc_count} cyclic_edges={stats.cyclic_edge_count}\n"
    )
    sys.stderr.flush()
    return manifest


def _run_missing_slots(
    missing: tuple[int, ...],
    manifest: CycleWaveManifest,
    current: dict[tuple[str, str], RelationDecision],
    skills: dict[str, SkillNode],
    adjudicator: LargeScaleCycleAdjudicator,
    checkpoint: CycleProjectionCheckpoint,
    controller: CycleRequestController,
    options: CycleProjectionOptions,
    *,
    report_path: str | Path,
    stats: DependencyGraphStats,
    effective_concurrency: int,
) -> None:
    jobs = [(slot, _cycle_decisions(manifest.cycle_pair_keys[slot], current)) for slot in missing]

    def worker(
        item: tuple[int, tuple[RelationDecision, ...]],
    ) -> CycleResponseRecord:
        _slot, cycle_decisions = item
        replacements = adjudicator.adjudicate(
            cycle_decisions,
            skills,
            request_gate=controller,
        )
        return _validated_response(cycle_decisions, replacements, skills)

    def accept(outcome: LLMJobOutcome[CycleResponseRecord]) -> None:
        slot, _cycle_decisions_value = outcome.item
        response = outcome.value
        if not isinstance(response, CycleResponseRecord):
            raise DependencyCycleError("cycle worker returned an invalid response record")
        checkpoint.record_response(slot, response)
        completed = len(checkpoint.response_slots())
        total = len(manifest.cycle_pair_keys)
        _write_report(
            report_path,
            checkpoint=checkpoint,
            controller=controller,
            stats=stats,
            state="running",
            active_wave=manifest,
            effective_concurrency=effective_concurrency,
        )
        if completed % options.progress_every == 0 or completed == total:
            sys.stderr.write(
                "[projection] checkpoint "
                f"wave={manifest.wave_index} completed={completed}/{total} "
                f"remaining={total - completed} "
                f"effective_concurrency={effective_concurrency}\n"
            )
            sys.stderr.flush()

    job_options = LLMJobOptions(
        concurrency=effective_concurrency,
        batch_size=len(jobs),
        max_retries=0,
        retry_backoff_seconds=0,
        rate_limit_per_minute=0,
        progress_every=0,
        checkpoint_interval=1,
        circuit_breaker_threshold=options.circuit_breaker_threshold,
    )
    try:
        outcomes = run_llm_jobs(
            jobs,
            worker,
            options=job_options,
            label="dependency-cycle",
            on_success=accept,
        )
    except LLMJobBatchAbortedError as exc:
        raise DependencyCycleError(str(exc)) from exc
    for outcome in outcomes:
        if outcome.ok:
            continue
        error = outcome.error or DependencyCycleError("unknown cycle worker failure")
        if isinstance(error, DependencyCycleError):
            raise error
        raise DependencyCycleError(
            f"dependency cycle worker failed: {type(error).__name__}: {error}"
        ) from error


def _effective_wave_concurrency(
    manifest: CycleWaveManifest,
    *,
    pending_count: int,
    options: CycleProjectionOptions,
) -> int:
    if isinstance(pending_count, bool) or not isinstance(pending_count, int) or pending_count < 0:
        raise ValueError("pending_count must be a non-negative integer")
    if pending_count == 0:
        return 0
    return min(
        manifest.concurrency,
        options.concurrency_tiers[-1],
        pending_count,
    )


def _validated_response(
    originals: tuple[RelationDecision, ...],
    replacements: list[RelationDecision],
    skills: dict[str, SkillNode],
) -> CycleResponseRecord:
    if len(replacements) != len(originals):
        raise DependencyCycleError("cycle adjudicator must replace every cycle pair")
    by_key = {item.candidate.key: item for item in replacements}
    if set(by_key) != {item.candidate.key for item in originals}:
        raise DependencyCycleError("cycle adjudicator returned different cycle pairs")
    ordered = [by_key[item.candidate.key] for item in originals]
    for original, replacement in zip(originals, ordered, strict=True):
        _validate_cycle_replacement(original, replacement)
        _validate_projection_decision(replacement, skills)
    if all(item.relation == "depend_on" for item in ordered):
        raise DependencyCycleError("cycle adjudication did not weaken any hard dependency")
    return CycleResponseRecord(
        cycle_pair_keys=tuple(item.candidate.key for item in originals),
        replacements=tuple(
            ReplacementRecord(
                pair_key=item.candidate.key,
                relation=item.relation,
                confidence=item.confidence,
                reason=item.reason,
            )
            for item in ordered
        ),
    )


def _cycle_decisions(
    pair_keys: Sequence[tuple[str, str]],
    current: dict[tuple[str, str], RelationDecision],
) -> tuple[RelationDecision, ...]:
    decisions: list[RelationDecision] = []
    for pair_key in pair_keys:
        decision = current.get(tuple(pair_key))
        if decision is None or decision.relation != "depend_on":
            raise DependencyCycleError(
                f"cycle checkpoint references a non-dependency pair: {pair_key}"
            )
        decisions.append(decision)
    return tuple(decisions)


def _apply_overlay(
    current: dict[tuple[str, str], RelationDecision],
    overlay: dict[tuple[str, str], ReplacementRecord],
    skills: dict[str, SkillNode],
) -> None:
    for pair_key in sorted(overlay):
        original = current.get(pair_key)
        if original is None:
            raise DependencyCycleError(f"cycle overlay references unknown pair: {pair_key}")
        record = overlay[pair_key]
        updates: dict[str, Any] = {
            "relation": record.relation,
            "confidence": record.confidence,
            "reason": record.reason,
        }
        if record.relation == "none":
            updates.update(
                source_skill=original.candidate.skill_a,
                target_skill=original.candidate.skill_b,
                evidence=(),
            )
        replacement = replace(original, **updates)
        _validate_cycle_replacement(original, replacement)
        _validate_projection_decision(replacement, skills)
        current[pair_key] = replacement


def _dependency_graph_digest(decisions: Any) -> str:
    digest = hashlib.sha256()
    for decision in sorted(
        (item for item in decisions if item.relation == "depend_on"),
        key=lambda item: item.candidate.key,
    ):
        payload = {
            "pair_key": decision.candidate.key,
            "source_skill": decision.source_skill,
            "target_skill": decision.target_skill,
            "confidence": round(float(decision.confidence), 6),
            "reason": decision.reason,
        }
        digest.update(
            json.dumps(
                payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        )
        digest.update(b"\n")
    return "sha256:" + digest.hexdigest()


def _projection_result(
    current: dict[tuple[str, str], RelationDecision],
    cycle_review_count: int,
) -> GraphProjectionResult:
    analysis = analyze_dependency_graph(current.values())
    if analysis.stats.cyclic_scc_count != 0:
        raise DependencyCycleError("dependency cycles remain after batch projection")
    ordered_decisions = tuple(current[key] for key in sorted(current))
    edges = tuple(
        sorted(
            (
                _edge_from_decision(decision)
                for decision in ordered_decisions
                if decision.relation != "none"
            ),
            key=lambda edge: (edge.type, edge.source, edge.target),
        )
    )
    return GraphProjectionResult(
        edges=edges,
        decisions=ordered_decisions,
        cycle_review_count=cycle_review_count,
    )


def _write_report(
    path: str | Path,
    *,
    checkpoint: CycleProjectionCheckpoint,
    controller: CycleRequestController,
    stats: DependencyGraphStats,
    state: str,
    active_wave: CycleWaveManifest | None = None,
    effective_concurrency: int = 0,
) -> None:
    if active_wave is None:
        if effective_concurrency != 0:
            raise ValueError("inactive cycle report cannot declare effective concurrency")
        checkpointed_cycle_count = 0
        active_wave_payload = None
    else:
        if checkpoint.pending_wave != active_wave:
            raise ValueError("active cycle report wave must match the pending checkpoint")
        if (
            isinstance(effective_concurrency, bool)
            or not isinstance(effective_concurrency, int)
            or effective_concurrency < 0
        ):
            raise ValueError("effective_concurrency must be a non-negative integer")
        checkpointed_cycle_count = len(checkpoint.response_slots())
        cycle_count = len(active_wave.cycle_pair_keys)
        active_wave_payload = {
            "wave_index": active_wave.wave_index,
            "cycle_count": cycle_count,
            "checkpointed_cycle_count": checkpointed_cycle_count,
            "remaining_cycle_count": cycle_count - checkpointed_cycle_count,
            "progress_percent": round(100.0 * checkpointed_cycle_count / cycle_count, 2),
            "configured_concurrency": active_wave.concurrency,
            "effective_concurrency": effective_concurrency,
            "checkpoint_granularity": "one_response_per_cycle",
        }
    provider_attempts, prompt_tokens, transport_failures, elapsed_seconds = (
        controller.accounting_snapshot()
    )
    reserved_cycle_count = checkpoint.cycle_review_count + (
        0 if active_wave is None else len(active_wave.cycle_pair_keys)
    )
    options = controller.options
    atomic_write_json(
        path,
        {
            "schema_version": 2,
            "strategy_version": _STRATEGY_VERSION,
            "state": state,
            "next_wave": checkpoint.next_wave,
            "cycle_review_count": checkpoint.cycle_review_count,
            "durable_cycle_count": checkpoint.cycle_review_count + checkpointed_cycle_count,
            "provider_attempt_count": provider_attempts,
            "estimated_prompt_tokens": prompt_tokens,
            "transport_failure_count": transport_failures,
            "elapsed_seconds": round(elapsed_seconds, 6),
            "graph": asdict(stats),
            "active_wave": active_wave_payload,
            "budgets": {
                "cycle_reviews": {
                    "limit": options.max_cycle_reviews,
                    "reserved": reserved_cycle_count,
                    "remaining": max(0, options.max_cycle_reviews - reserved_cycle_count),
                },
                "provider_attempts": {
                    "limit": options.max_provider_attempts,
                    "used": provider_attempts,
                    "remaining": max(0, options.max_provider_attempts - provider_attempts),
                },
                "estimated_prompt_tokens": {
                    "limit": options.max_estimated_prompt_tokens,
                    "used": prompt_tokens,
                    "remaining": max(0, options.max_estimated_prompt_tokens - prompt_tokens),
                },
                "wall_seconds": {
                    "limit": float(options.max_wall_seconds),
                    "used": round(elapsed_seconds, 6),
                    "remaining": round(
                        max(0.0, float(options.max_wall_seconds) - elapsed_seconds),
                        6,
                    ),
                },
            },
        },
    )


__all__ = [
    "CYCLE_PROJECTION_STRATEGY_VERSION",
    "CycleProjectionBudgetExceeded",
    "CycleProjectionOptions",
    "CycleRequestController",
    "project_relation_decisions_batched",
]

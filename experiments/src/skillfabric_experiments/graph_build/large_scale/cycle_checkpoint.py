"""Strict atomic checkpoints for resumable dependency-cycle projection waves."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from skillfabric_experiments.core.artifacts import atomic_write_json, read_json_object

PairKey = tuple[str, str]

CYCLE_CHECKPOINT_SCHEMA_VERSION = 1
_SCHEMA_VERSION = CYCLE_CHECKPOINT_SCHEMA_VERSION
_WAVE_NAME = re.compile(r"^[0-9]{8}$")
_RESPONSE_NAME = re.compile(r"^(?P<slot>[0-9]{8})\.json$")
_SHA256 = re.compile(r"^sha256:[0-9a-f]{64}$")
_RELATIONS = frozenset({"depend_on", "compose_with", "none"})


class CycleCheckpointError(RuntimeError):
    """A cycle projection checkpoint is incomplete, corrupt, or incompatible."""


@dataclass(frozen=True, slots=True)
class CycleCheckpointIdentity:
    strategy_version: str
    base_relation_sha256: str
    prompt_id: str
    prompt_fingerprint: str
    model: str
    reasoning_effort: str

    def __post_init__(self) -> None:
        for name in (
            "strategy_version",
            "prompt_id",
            "prompt_fingerprint",
            "model",
            "reasoning_effort",
        ):
            _required_text(getattr(self, name), name)
        if _SHA256.fullmatch(self.base_relation_sha256) is None:
            raise ValueError("base_relation_sha256 must be a prefixed SHA-256 digest")
        if re.fullmatch(r"[0-9a-f]{64}", self.prompt_fingerprint) is None:
            raise ValueError("prompt_fingerprint must be a SHA-256 hex digest")

    def to_dict(self) -> dict[str, str]:
        return {
            "strategy_version": self.strategy_version,
            "base_relation_sha256": self.base_relation_sha256,
            "prompt_id": self.prompt_id,
            "prompt_fingerprint": self.prompt_fingerprint,
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CycleCheckpointIdentity:
        _require_exact_keys(
            payload,
            {
                "strategy_version",
                "base_relation_sha256",
                "prompt_id",
                "prompt_fingerprint",
                "model",
                "reasoning_effort",
            },
            label="cycle checkpoint identity",
        )
        return cls(**payload)


@dataclass(frozen=True, slots=True)
class ReplacementRecord:
    pair_key: PairKey
    relation: str
    confidence: float
    reason: str

    def __post_init__(self) -> None:
        _validate_pair_key(self.pair_key)
        if self.relation not in _RELATIONS:
            raise ValueError("replacement relation must be depend_on, compose_with, or none")
        if (
            isinstance(self.confidence, bool)
            or not isinstance(self.confidence, (int, float))
            or not math.isfinite(float(self.confidence))
            or not 0.0 <= float(self.confidence) <= 1.0
        ):
            raise ValueError("replacement confidence must be between 0 and 1")
        object.__setattr__(self, "confidence", round(float(self.confidence), 6))
        _required_text(self.reason, "replacement reason")

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair_key": list(self.pair_key),
            "relation": self.relation,
            "confidence": round(float(self.confidence), 6),
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ReplacementRecord:
        _require_exact_keys(
            payload,
            {"pair_key", "relation", "confidence", "reason"},
            label="replacement record",
        )
        return cls(
            pair_key=_pair_key_from_json(payload["pair_key"]),
            relation=payload["relation"],
            confidence=payload["confidence"],
            reason=payload["reason"],
        )


@dataclass(frozen=True, slots=True)
class CycleResponseRecord:
    cycle_pair_keys: tuple[PairKey, ...]
    replacements: tuple[ReplacementRecord, ...]

    def __post_init__(self) -> None:
        _validate_cycle_pair_keys(self.cycle_pair_keys)
        if tuple(item.pair_key for item in self.replacements) != self.cycle_pair_keys:
            raise ValueError("cycle replacements must follow complete cycle pair order")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": _SCHEMA_VERSION,
            "cycle_pair_keys": [list(pair_key) for pair_key in self.cycle_pair_keys],
            "replacements": [item.to_dict() for item in self.replacements],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CycleResponseRecord:
        _require_exact_keys(
            payload,
            {"schema_version", "cycle_pair_keys", "replacements"},
            label="cycle response slot",
        )
        if payload["schema_version"] != _SCHEMA_VERSION:
            raise ValueError("unsupported cycle response schema_version")
        cycle_pair_keys = _cycle_pair_keys_from_json(payload["cycle_pair_keys"])
        raw_replacements = payload["replacements"]
        if not isinstance(raw_replacements, list):
            raise ValueError("cycle response replacements must be a list")
        return cls(
            cycle_pair_keys=cycle_pair_keys,
            replacements=tuple(
                ReplacementRecord.from_dict(_object(item, "replacement record"))
                for item in raw_replacements
            ),
        )


@dataclass(frozen=True, slots=True)
class CycleWaveManifest:
    wave_index: int
    graph_digest: str
    cycle_pair_keys: tuple[tuple[PairKey, ...], ...]
    concurrency: int
    max_inflight_prompt_tokens: int
    rate_limit_per_minute: float
    transport_failure_count_at_start: int = 0

    def __post_init__(self) -> None:
        _positive_int(self.wave_index, "wave_index")
        if _SHA256.fullmatch(self.graph_digest) is None:
            raise ValueError("graph_digest must be a prefixed SHA-256 digest")
        if not self.cycle_pair_keys:
            raise ValueError("cycle wave must contain at least one cycle")
        used: set[PairKey] = set()
        for pair_keys in self.cycle_pair_keys:
            _validate_cycle_pair_keys(pair_keys)
            overlap = used.intersection(pair_keys)
            if overlap:
                raise ValueError(f"cycle wave pair keys must be edge-disjoint: {sorted(overlap)}")
            used.update(pair_keys)
        _positive_int(self.concurrency, "concurrency")
        _positive_int(self.max_inflight_prompt_tokens, "max_inflight_prompt_tokens")
        _nonnegative_int(
            self.transport_failure_count_at_start,
            "transport_failure_count_at_start",
        )
        _nonnegative_finite(
            self.rate_limit_per_minute,
            "rate_limit_per_minute",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": _SCHEMA_VERSION,
            "wave_index": self.wave_index,
            "graph_digest": self.graph_digest,
            "cycle_pair_keys": [
                [list(pair_key) for pair_key in cycle] for cycle in self.cycle_pair_keys
            ],
            "concurrency": self.concurrency,
            "max_inflight_prompt_tokens": self.max_inflight_prompt_tokens,
            "rate_limit_per_minute": float(self.rate_limit_per_minute),
            "transport_failure_count_at_start": self.transport_failure_count_at_start,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CycleWaveManifest:
        _require_exact_keys(
            payload,
            {
                "schema_version",
                "wave_index",
                "graph_digest",
                "cycle_pair_keys",
                "concurrency",
                "max_inflight_prompt_tokens",
                "rate_limit_per_minute",
                "transport_failure_count_at_start",
            },
            label="cycle wave manifest",
        )
        if payload["schema_version"] != _SCHEMA_VERSION:
            raise ValueError("unsupported cycle wave schema_version")
        raw_cycles = payload["cycle_pair_keys"]
        if not isinstance(raw_cycles, list):
            raise ValueError("cycle wave pair keys must be a list")
        return cls(
            wave_index=payload["wave_index"],
            graph_digest=payload["graph_digest"],
            cycle_pair_keys=tuple(_cycle_pair_keys_from_json(item) for item in raw_cycles),
            concurrency=payload["concurrency"],
            max_inflight_prompt_tokens=payload["max_inflight_prompt_tokens"],
            rate_limit_per_minute=payload["rate_limit_per_minute"],
            transport_failure_count_at_start=payload["transport_failure_count_at_start"],
        )


class CycleProjectionCheckpoint:
    """Persist validated cycle responses and commit complete waves atomically."""

    def __init__(
        self,
        root: Path,
        identity: CycleCheckpointIdentity,
        *,
        next_wave: int,
        cycle_review_count: int,
        overlay: dict[PairKey, ReplacementRecord],
        complete: bool,
        concurrency_tier_index: int,
        provider_attempt_count: int,
        estimated_prompt_tokens: int,
        transport_failure_count: int,
        elapsed_seconds: float,
    ) -> None:
        self.root = root
        self.identity = identity
        self.next_wave = next_wave
        self.cycle_review_count = cycle_review_count
        self.overlay = overlay
        self.complete = complete
        self.concurrency_tier_index = concurrency_tier_index
        self.provider_attempt_count = provider_attempt_count
        self.estimated_prompt_tokens = estimated_prompt_tokens
        self.transport_failure_count = transport_failure_count
        self.elapsed_seconds = elapsed_seconds
        self.pending_wave: CycleWaveManifest | None = None
        self._response_slots: dict[int, CycleResponseRecord] = {}

    @classmethod
    def open(
        cls,
        root: str | Path,
        identity: CycleCheckpointIdentity,
    ) -> CycleProjectionCheckpoint:
        checkpoint_root = Path(root)
        if checkpoint_root.exists() or checkpoint_root.is_symlink():
            if checkpoint_root.is_symlink() or not checkpoint_root.is_dir():
                raise CycleCheckpointError(
                    f"cycle checkpoint root must be a non-symlink directory: {checkpoint_root}"
                )
        else:
            checkpoint_root.mkdir(parents=True)
        _validate_root_entries(checkpoint_root)
        state_path = checkpoint_root / "state.json"
        if not state_path.exists():
            if any(checkpoint_root.iterdir()):
                raise CycleCheckpointError("cycle checkpoint state is missing")
            payload = _state_payload(
                identity,
                next_wave=1,
                cycle_review_count=0,
                overlay={},
                complete=False,
                concurrency_tier_index=0,
            )
            atomic_write_json(state_path, payload)
            atomic_write_json(
                checkpoint_root / "accounting.json",
                _accounting_payload(
                    provider_attempt_count=0,
                    estimated_prompt_tokens=0,
                    transport_failure_count=0,
                    elapsed_seconds=0.0,
                ),
            )
        accounting_path = checkpoint_root / "accounting.json"
        if accounting_path.is_symlink() or not accounting_path.is_file():
            raise CycleCheckpointError("cycle checkpoint accounting is missing or unsafe")
        try:
            state = read_json_object(state_path, label="cycle checkpoint state")
            parsed = _parse_state(state)
        except (OSError, ValueError) as exc:
            raise CycleCheckpointError(f"invalid cycle checkpoint state: {exc}") from exc
        try:
            accounting = _parse_accounting(
                read_json_object(
                    accounting_path,
                    label="cycle checkpoint accounting",
                )
            )
        except (OSError, ValueError) as exc:
            raise CycleCheckpointError(f"invalid cycle checkpoint accounting: {exc}") from exc
        stored_identity, next_wave, review_count, overlay, complete, tier_index = parsed
        provider_attempts, prompt_tokens, transport_failures, elapsed_seconds = accounting
        if stored_identity != identity:
            raise CycleCheckpointError("cycle checkpoint identity does not match")
        checkpoint = cls(
            checkpoint_root,
            identity,
            next_wave=next_wave,
            cycle_review_count=review_count,
            overlay=overlay,
            complete=complete,
            concurrency_tier_index=tier_index,
            provider_attempt_count=provider_attempts,
            estimated_prompt_tokens=prompt_tokens,
            transport_failure_count=transport_failures,
            elapsed_seconds=elapsed_seconds,
        )
        checkpoint._load_waves()
        return checkpoint

    def start_wave(self, manifest: CycleWaveManifest) -> None:
        if self.complete:
            raise CycleCheckpointError("cycle projection is already complete")
        if manifest.wave_index != self.next_wave:
            raise CycleCheckpointError(
                f"cycle wave index must be {self.next_wave}, got {manifest.wave_index}"
            )
        if self.pending_wave is not None:
            if self.pending_wave != manifest:
                raise CycleCheckpointError("pending cycle wave manifest conflicts")
            return
        wave_dir = self._wave_dir(self.next_wave)
        if wave_dir.exists() or wave_dir.is_symlink():
            raise CycleCheckpointError(f"unexpected existing cycle wave directory: {wave_dir}")
        responses_dir = wave_dir / "responses"
        responses_dir.mkdir(parents=True)
        atomic_write_json(wave_dir / "manifest.json", manifest.to_dict())
        self.pending_wave = manifest
        self._response_slots = {}

    def record_response(self, slot: int, response: CycleResponseRecord) -> None:
        manifest = self._require_pending_wave()
        if (
            isinstance(slot, bool)
            or not isinstance(slot, int)
            or not 0 <= slot < len(manifest.cycle_pair_keys)
        ):
            raise CycleCheckpointError(f"cycle response slot is out of range: {slot}")
        if response.cycle_pair_keys != manifest.cycle_pair_keys[slot]:
            raise CycleCheckpointError("cycle response pair keys do not match manifest slot")
        existing = self._response_slots.get(slot)
        if existing is not None:
            if existing != response:
                raise CycleCheckpointError(f"conflicting response slot {slot}")
            return
        path = self._response_path(manifest.wave_index, slot)
        if path.exists() or path.is_symlink():
            try:
                persisted = CycleResponseRecord.from_dict(
                    read_json_object(path, label=f"cycle response slot {slot}")
                )
            except (OSError, ValueError) as exc:
                raise CycleCheckpointError(f"invalid cycle response slot {slot}: {exc}") from exc
            if persisted != response:
                raise CycleCheckpointError(f"conflicting response slot {slot}")
        else:
            atomic_write_json(path, response.to_dict())
        self._response_slots[slot] = response

    def response_slots(self) -> dict[int, CycleResponseRecord]:
        return dict(self._response_slots)

    def missing_slots(self) -> tuple[int, ...]:
        manifest = self._require_pending_wave()
        return tuple(
            slot
            for slot in range(len(manifest.cycle_pair_keys))
            if slot not in self._response_slots
        )

    def commit_wave(self, *, next_concurrency_tier_index: int | None = None) -> None:
        manifest = self._require_pending_wave()
        missing = self.missing_slots()
        if missing:
            raise CycleCheckpointError(f"cycle wave has missing response slots: {missing}")
        seen: set[PairKey] = set()
        updated_overlay = dict(self.overlay)
        for slot in range(len(manifest.cycle_pair_keys)):
            response = self._response_slots[slot]
            for replacement in response.replacements:
                if replacement.pair_key in seen:
                    raise CycleCheckpointError(
                        f"cycle wave repeats replacement pair {replacement.pair_key}"
                    )
                seen.add(replacement.pair_key)
                updated_overlay[replacement.pair_key] = replacement
        next_wave = self.next_wave + 1
        cycle_review_count = self.cycle_review_count + len(manifest.cycle_pair_keys)
        tier_index = (
            self.concurrency_tier_index
            if next_concurrency_tier_index is None
            else _nonnegative_int(
                next_concurrency_tier_index,
                "next_concurrency_tier_index",
            )
        )
        self._write_state(
            next_wave=next_wave,
            cycle_review_count=cycle_review_count,
            overlay=updated_overlay,
            complete=False,
            concurrency_tier_index=tier_index,
        )
        self.next_wave = next_wave
        self.cycle_review_count = cycle_review_count
        self.overlay = updated_overlay
        self.concurrency_tier_index = tier_index
        self.pending_wave = None
        self._response_slots = {}

    def mark_complete(self) -> None:
        if self.pending_wave is not None:
            raise CycleCheckpointError("cannot complete cycle projection with a pending wave")
        self._write_state(
            next_wave=self.next_wave,
            cycle_review_count=self.cycle_review_count,
            overlay=self.overlay,
            complete=True,
            concurrency_tier_index=self.concurrency_tier_index,
        )
        self.complete = True

    def cap_concurrency_tier_index(self, maximum: int) -> None:
        maximum = _nonnegative_int(maximum, "maximum concurrency tier index")
        if self.concurrency_tier_index <= maximum:
            return
        self._write_state(
            next_wave=self.next_wave,
            cycle_review_count=self.cycle_review_count,
            overlay=self.overlay,
            complete=self.complete,
            concurrency_tier_index=maximum,
        )
        self.concurrency_tier_index = maximum

    def record_accounting(
        self,
        *,
        provider_attempt_count: int,
        estimated_prompt_tokens: int,
        transport_failure_count: int,
        elapsed_seconds: float,
    ) -> None:
        _nonnegative_int(provider_attempt_count, "provider_attempt_count")
        _nonnegative_int(estimated_prompt_tokens, "estimated_prompt_tokens")
        _nonnegative_int(transport_failure_count, "transport_failure_count")
        _nonnegative_finite(elapsed_seconds, "elapsed_seconds")
        values = (
            (provider_attempt_count, self.provider_attempt_count),
            (estimated_prompt_tokens, self.estimated_prompt_tokens),
            (transport_failure_count, self.transport_failure_count),
            (float(elapsed_seconds), self.elapsed_seconds),
        )
        if any(current < persisted for current, persisted in values):
            raise CycleCheckpointError("cycle projection accounting must be monotonic")
        atomic_write_json(
            self.root / "accounting.json",
            _accounting_payload(
                provider_attempt_count=provider_attempt_count,
                estimated_prompt_tokens=estimated_prompt_tokens,
                transport_failure_count=transport_failure_count,
                elapsed_seconds=float(elapsed_seconds),
            ),
        )
        self.provider_attempt_count = provider_attempt_count
        self.estimated_prompt_tokens = estimated_prompt_tokens
        self.transport_failure_count = transport_failure_count
        self.elapsed_seconds = float(elapsed_seconds)

    def _load_waves(self) -> None:
        waves_root = self.root / "waves"
        if not waves_root.exists():
            if self.next_wave != 1:
                raise CycleCheckpointError("committed cycle wave directory is missing")
            return
        if waves_root.is_symlink() or not waves_root.is_dir():
            raise CycleCheckpointError("cycle checkpoint waves must be a non-symlink directory")
        indexed: dict[int, Path] = {}
        for candidate in waves_root.iterdir():
            if (
                candidate.is_symlink()
                or not candidate.is_dir()
                or not _WAVE_NAME.fullmatch(candidate.name)
            ):
                raise CycleCheckpointError(f"unexpected cycle wave artifact: {candidate}")
            indexed[int(candidate.name)] = candidate
        expected_committed = set(range(1, self.next_wave))
        available = set(indexed)
        if not expected_committed.issubset(available):
            raise CycleCheckpointError("committed cycle wave directory is missing")
        if any(index > self.next_wave for index in available):
            raise CycleCheckpointError("cycle checkpoint contains a future wave")
        if self.complete and self.next_wave in available:
            raise CycleCheckpointError("complete cycle checkpoint contains a pending wave")
        replayed_overlay: dict[PairKey, ReplacementRecord] = {}
        replayed_review_count = 0
        for wave_index in sorted(indexed):
            manifest, responses = self._read_wave(indexed[wave_index], wave_index)
            if wave_index < self.next_wave and len(responses) != len(manifest.cycle_pair_keys):
                raise CycleCheckpointError(
                    f"committed cycle wave {wave_index} has missing response slots"
                )
            if wave_index < self.next_wave:
                replayed_review_count += len(manifest.cycle_pair_keys)
                for slot in range(len(manifest.cycle_pair_keys)):
                    for replacement in responses[slot].replacements:
                        replayed_overlay[replacement.pair_key] = replacement
            if wave_index == self.next_wave:
                self.pending_wave = manifest
                self._response_slots = responses
        if replayed_review_count != self.cycle_review_count or replayed_overlay != self.overlay:
            raise CycleCheckpointError(
                "cycle checkpoint state disagrees with committed cycle waves"
            )

    def _read_wave(
        self,
        wave_dir: Path,
        wave_index: int,
    ) -> tuple[CycleWaveManifest, dict[int, CycleResponseRecord]]:
        names = {item.name for item in wave_dir.iterdir()}
        if names != {"manifest.json", "responses"}:
            raise CycleCheckpointError(f"unexpected checkpoint artifact in wave {wave_index}")
        manifest_path = wave_dir / "manifest.json"
        responses_dir = wave_dir / "responses"
        if (
            manifest_path.is_symlink()
            or not manifest_path.is_file()
            or responses_dir.is_symlink()
            or not responses_dir.is_dir()
        ):
            raise CycleCheckpointError(f"invalid checkpoint paths in wave {wave_index}")
        try:
            manifest = CycleWaveManifest.from_dict(
                read_json_object(manifest_path, label=f"cycle wave {wave_index} manifest")
            )
        except (OSError, ValueError) as exc:
            raise CycleCheckpointError(f"invalid cycle wave manifest: {exc}") from exc
        if manifest.wave_index != wave_index:
            raise CycleCheckpointError("cycle wave directory and manifest indexes differ")
        responses: dict[int, CycleResponseRecord] = {}
        for path in responses_dir.iterdir():
            match = _RESPONSE_NAME.fullmatch(path.name)
            if match is None or path.is_symlink() or not path.is_file():
                raise CycleCheckpointError(f"unexpected cycle response artifact: {path}")
            slot = int(match.group("slot"))
            if slot >= len(manifest.cycle_pair_keys):
                raise CycleCheckpointError(f"cycle response slot is out of range: {slot}")
            try:
                response = CycleResponseRecord.from_dict(
                    read_json_object(path, label=f"cycle response slot {slot}")
                )
            except (OSError, ValueError) as exc:
                raise CycleCheckpointError(f"invalid cycle response slot {slot}: {exc}") from exc
            if response.cycle_pair_keys != manifest.cycle_pair_keys[slot]:
                raise CycleCheckpointError(
                    f"cycle response slot {slot} pair keys differ from manifest"
                )
            responses[slot] = response
        return manifest, responses

    def _write_state(
        self,
        *,
        next_wave: int,
        cycle_review_count: int,
        overlay: dict[PairKey, ReplacementRecord],
        complete: bool,
        concurrency_tier_index: int,
    ) -> None:
        atomic_write_json(
            self.root / "state.json",
            _state_payload(
                self.identity,
                next_wave=next_wave,
                cycle_review_count=cycle_review_count,
                overlay=overlay,
                complete=complete,
                concurrency_tier_index=concurrency_tier_index,
            ),
        )

    def _require_pending_wave(self) -> CycleWaveManifest:
        if self.pending_wave is None:
            raise CycleCheckpointError("cycle projection has no pending wave")
        return self.pending_wave

    def _wave_dir(self, wave_index: int) -> Path:
        return self.root / "waves" / f"{wave_index:08d}"

    def _response_path(self, wave_index: int, slot: int) -> Path:
        return self._wave_dir(wave_index) / "responses" / f"{slot:08d}.json"


def _state_payload(
    identity: CycleCheckpointIdentity,
    *,
    next_wave: int,
    cycle_review_count: int,
    overlay: dict[PairKey, ReplacementRecord],
    complete: bool,
    concurrency_tier_index: int,
) -> dict[str, Any]:
    return {
        "schema_version": _SCHEMA_VERSION,
        "identity": identity.to_dict(),
        "next_wave": next_wave,
        "cycle_review_count": cycle_review_count,
        "overlay": {
            _pair_token(pair_key): record.to_dict() for pair_key, record in sorted(overlay.items())
        },
        "complete": complete,
        "concurrency_tier_index": concurrency_tier_index,
    }


def _parse_state(
    payload: dict[str, Any],
) -> tuple[
    CycleCheckpointIdentity,
    int,
    int,
    dict[PairKey, ReplacementRecord],
    bool,
    int,
]:
    _require_exact_keys(
        payload,
        {
            "schema_version",
            "identity",
            "next_wave",
            "cycle_review_count",
            "overlay",
            "complete",
            "concurrency_tier_index",
        },
        label="cycle checkpoint state",
    )
    if payload["schema_version"] != _SCHEMA_VERSION:
        raise ValueError("unsupported cycle checkpoint schema_version")
    identity = CycleCheckpointIdentity.from_dict(
        _object(payload["identity"], "cycle checkpoint identity")
    )
    next_wave = _positive_int(payload["next_wave"], "next_wave")
    review_count = payload["cycle_review_count"]
    if isinstance(review_count, bool) or not isinstance(review_count, int) or review_count < 0:
        raise ValueError("cycle_review_count must be a non-negative integer")
    raw_overlay = payload["overlay"]
    if not isinstance(raw_overlay, dict):
        raise ValueError("cycle checkpoint overlay must be an object")
    overlay: dict[PairKey, ReplacementRecord] = {}
    for token, raw_record in raw_overlay.items():
        pair_key = _pair_from_token(token)
        record = ReplacementRecord.from_dict(_object(raw_record, "overlay replacement"))
        if record.pair_key != pair_key:
            raise ValueError("overlay key and replacement pair differ")
        overlay[pair_key] = record
    complete = payload["complete"]
    if not isinstance(complete, bool):
        raise ValueError("cycle checkpoint complete must be boolean")
    tier_index = _nonnegative_int(
        payload["concurrency_tier_index"],
        "concurrency_tier_index",
    )
    return identity, next_wave, review_count, overlay, complete, tier_index


def _accounting_payload(
    *,
    provider_attempt_count: int,
    estimated_prompt_tokens: int,
    transport_failure_count: int,
    elapsed_seconds: float,
) -> dict[str, Any]:
    return {
        "schema_version": _SCHEMA_VERSION,
        "provider_attempt_count": provider_attempt_count,
        "estimated_prompt_tokens": estimated_prompt_tokens,
        "transport_failure_count": transport_failure_count,
        "elapsed_seconds": round(float(elapsed_seconds), 6),
    }


def _parse_accounting(payload: dict[str, Any]) -> tuple[int, int, int, float]:
    _require_exact_keys(
        payload,
        {
            "schema_version",
            "provider_attempt_count",
            "estimated_prompt_tokens",
            "transport_failure_count",
            "elapsed_seconds",
        },
        label="cycle checkpoint accounting",
    )
    if payload["schema_version"] != _SCHEMA_VERSION:
        raise ValueError("unsupported cycle checkpoint accounting schema_version")
    return (
        _nonnegative_int(payload["provider_attempt_count"], "provider_attempt_count"),
        _nonnegative_int(payload["estimated_prompt_tokens"], "estimated_prompt_tokens"),
        _nonnegative_int(payload["transport_failure_count"], "transport_failure_count"),
        _nonnegative_finite(payload["elapsed_seconds"], "elapsed_seconds"),
    )


def _validate_root_entries(root: Path) -> None:
    allowed = {"accounting.json", "state.json", "waves"}
    for candidate in root.iterdir():
        if candidate.name not in allowed:
            raise CycleCheckpointError(f"unexpected checkpoint artifact: {candidate}")


def _pair_token(pair_key: PairKey) -> str:
    return json.dumps(pair_key, ensure_ascii=False, separators=(",", ":"))


def _pair_from_token(token: Any) -> PairKey:
    if not isinstance(token, str):
        raise ValueError("overlay pair token must be a string")
    try:
        return _pair_key_from_json(json.loads(token))
    except (json.JSONDecodeError, ValueError) as exc:
        raise ValueError("overlay pair token is invalid") from exc


def _pair_key_from_json(value: Any) -> PairKey:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError("pair key must be a two-item list")
    pair_key = (value[0], value[1])
    _validate_pair_key(pair_key)
    return pair_key


def _cycle_pair_keys_from_json(value: Any) -> tuple[PairKey, ...]:
    if not isinstance(value, list):
        raise ValueError("cycle pair keys must be a list")
    pair_keys = tuple(_pair_key_from_json(item) for item in value)
    _validate_cycle_pair_keys(pair_keys)
    return pair_keys


def _validate_cycle_pair_keys(pair_keys: tuple[PairKey, ...]) -> None:
    if not pair_keys:
        raise ValueError("cycle pair keys must be non-empty")
    for pair_key in pair_keys:
        _validate_pair_key(pair_key)
    if len(set(pair_keys)) != len(pair_keys):
        raise ValueError("cycle pair keys must be unique")


def _validate_pair_key(pair_key: tuple[Any, Any]) -> None:
    if (
        not isinstance(pair_key, tuple)
        or len(pair_key) != 2
        or any(not isinstance(item, str) or not item for item in pair_key)
        or pair_key[0] >= pair_key[1]
    ):
        raise ValueError("pair key must contain two canonical non-empty skill IDs")


def _required_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{label} must be non-empty stripped text")
    return value


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _nonnegative_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return value


def _nonnegative_finite(value: Any, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) < 0
    ):
        raise ValueError(f"{label} must be a non-negative finite number")
    return float(value)


def _object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def _require_exact_keys(payload: dict[str, Any], expected: set[str], *, label: str) -> None:
    if set(payload) != expected:
        raise ValueError(f"{label} must contain exactly {', '.join(sorted(expected))}")


__all__ = [
    "CYCLE_CHECKPOINT_SCHEMA_VERSION",
    "CycleCheckpointError",
    "CycleCheckpointIdentity",
    "CycleProjectionCheckpoint",
    "CycleResponseRecord",
    "CycleWaveManifest",
    "ReplacementRecord",
]

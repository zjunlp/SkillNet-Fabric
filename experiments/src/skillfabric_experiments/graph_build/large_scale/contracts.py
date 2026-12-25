"""Compact large-scale contract extraction with prompt-scoped checkpoints."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from skillfabric.graph.contracts.extraction import ContractExtractionRecord
from skillfabric.graph.contracts.models import ContractSchemaError, SkillContract
from skillfabric.registry.models import SkillNode
from skillfabric.runtime.jobs import LLMJobOptions, LLMJobOutcome, run_llm_jobs
from skillfabric.runtime.json_utils import parse_json_response
from skillfabric.runtime.llm import LLMConfig, litellm_completion

from skillfabric_experiments.graph_build.large_scale.checkpoint_cache import (
    CheckpointCacheError,
    JsonObjectCheckpointCache,
)
from skillfabric_experiments.graph_build.large_scale.prompting import (
    LARGE_SCALE_CONTRACT_PROMPT_FINGERPRINT,
    LARGE_SCALE_CONTRACT_PROMPT_ID,
    build_large_scale_contract_messages,
    compact_untrusted_json,
)


class LargeScaleContractExtractionError(RuntimeError):
    """At least one large-scale contract could not be validated."""


class ContractExtractor(Protocol):
    model_id: str

    def extract(
        self,
        skill: SkillNode,
        *,
        validation_feedback: str | None = None,
    ) -> dict[str, Any]: ...


@dataclass(slots=True)
class _PendingContract:
    index: int
    skill: SkillNode
    key: str
    validation_feedback: str | None = None


@dataclass(slots=True)
class LargeScaleContractExtractor:
    """Production extractor using the isolated large-scale prompt."""

    config: LLMConfig

    @property
    def model_id(self) -> str:
        return self.config.model

    def extract(
        self,
        skill: SkillNode,
        *,
        validation_feedback: str | None = None,
    ) -> dict[str, Any]:
        messages = build_large_scale_contract_messages(skill)
        if validation_feedback is not None:
            messages.append(
                {
                    "role": "user",
                    "content": "\n".join(
                        [
                            "<validation_feedback>",
                            compact_untrusted_json(
                                {
                                    "error": validation_feedback,
                                    "instruction": (
                                        "Return a corrected full object. Cite only non-empty line "
                                        "numbers from skill_source."
                                    ),
                                }
                            ),
                            "</validation_feedback>",
                        ]
                    ),
                }
            )
        response = litellm_completion(
            messages=messages,
            config=self.config,
            response_format={"type": "json_object"},
            usage_operation="graph.large_scale_contract_extraction",
            usage_metadata={"skill_id": skill.id},
        )
        return parse_json_response(response)


def extract_skill_contracts_large_scale(
    skills: list[SkillNode],
    *,
    extractor: ContractExtractor,
    cache_path: str | Path | None = None,
    job_options: LLMJobOptions | None = None,
) -> list[ContractExtractionRecord]:
    """Extract source-complete contracts with deterministic, prompt-local cache keys."""

    options = (job_options or LLMJobOptions()).normalized()
    cache = JsonObjectCheckpointCache(cache_path, interval=options.checkpoint_interval)
    try:
        cached_payloads = cache.load()
    except CheckpointCacheError as exc:
        raise LargeScaleContractExtractionError(f"invalid contract cache: {exc}") from exc

    records: list[ContractExtractionRecord | None] = [None] * len(skills)
    pending: list[_PendingContract] = []
    for index, skill in enumerate(skills):
        key = _cache_key(skill, extractor.model_id)
        payload = cached_payloads.get(key)
        if payload is None:
            if not skill.raw_text.strip():
                contract = SkillContract.from_empty_source(skill)
                records[index] = ContractExtractionRecord(contract=contract)
                cache.record(key, contract.to_dict())
            else:
                pending.append(_PendingContract(index=index, skill=skill, key=key))
            continue
        try:
            contract = SkillContract.from_dict(payload)
            _validate_identity(contract, skill)
        except (ContractSchemaError, TypeError, ValueError) as exc:
            raise LargeScaleContractExtractionError(
                f"invalid contract cache for {skill.id}: {exc}"
            ) from exc
        records[index] = ContractExtractionRecord(contract=contract, cache_hit=True)

    def extract_one(item: _PendingContract) -> SkillContract:
        if item.validation_feedback is None:
            payload = extractor.extract(item.skill)
        else:
            payload = extractor.extract(
                item.skill,
                validation_feedback=item.validation_feedback,
            )
        if not isinstance(payload, dict):
            raise ContractSchemaError("contract extractor output must be an object")
        try:
            return SkillContract.from_extraction(item.skill, payload)
        except ContractSchemaError as exc:
            item.validation_feedback = f"{exc}. Use only non-empty line numbers from skill_source."
            raise

    def accept(outcome: LLMJobOutcome[SkillContract]) -> None:
        item = outcome.item
        contract = outcome.value
        if not isinstance(contract, SkillContract):
            raise LargeScaleContractExtractionError(
                "contract extraction returned an invalid internal result"
            )
        records[item.index] = ContractExtractionRecord(contract=contract)
        cache.record(item.key, contract.to_dict())

    try:
        outcomes = run_llm_jobs(
            pending,
            extract_one,
            options=options,
            label="contract",
            on_success=accept,
        )
    except BaseException:
        _flush(cache)
        raise
    _flush(cache)
    failures = [outcome for outcome in outcomes if not outcome.ok]
    if failures:
        details: list[str] = []
        for outcome in failures[:50]:
            error = outcome.error or RuntimeError("unknown contract extraction failure")
            details.append(
                f"{outcome.item.skill.id}: {type(error).__name__}: {error} "
                f"(attempts={outcome.attempts})"
            )
        if len(failures) > len(details):
            details.append(f"... {len(failures) - len(details)} additional failures")
        first_error = failures[0].error or RuntimeError("unknown contract extraction failure")
        raise LargeScaleContractExtractionError(
            f"{len(failures)} contract extractions failed: " + " | ".join(details)
        ) from first_error
    if any(record is None for record in records):
        raise LargeScaleContractExtractionError("contract extraction left unresolved skills")
    try:
        cache.compact()
    except CheckpointCacheError as exc:
        raise LargeScaleContractExtractionError(f"failed to compact contract cache: {exc}") from exc
    return [record for record in records if record is not None]


def _cache_key(skill: SkillNode, model_id: str) -> str:
    payload = {
        "prompt_name": LARGE_SCALE_CONTRACT_PROMPT_ID,
        "prompt_fingerprint": LARGE_SCALE_CONTRACT_PROMPT_FINGERPRINT,
        "model_id": model_id,
        "skill_id": skill.id,
        "content_hash": skill.content_hash,
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def _validate_identity(contract: SkillContract, skill: SkillNode) -> None:
    if contract.skill_id != skill.id or contract.content_hash != skill.content_hash:
        raise ValueError("cached contract identity does not match the Skill source")
    source_is_empty = not skill.raw_text.strip()
    if (contract.source_status == "empty") != source_is_empty:
        raise ValueError("cached contract source status does not match the Skill source")


def _flush(cache: JsonObjectCheckpointCache) -> None:
    try:
        cache.flush()
    except CheckpointCacheError as exc:
        raise LargeScaleContractExtractionError(
            f"failed to checkpoint contract cache: {exc}"
        ) from exc


__all__ = [
    "LargeScaleContractExtractionError",
    "LargeScaleContractExtractor",
    "extract_skill_contracts_large_scale",
]

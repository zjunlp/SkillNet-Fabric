from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from skillfabric.registry.models import SkillNode
from skillfabric.runtime.jobs import LLMJobOptions
from skillfabric.runtime.llm import LLMConfig

import skillfabric_experiments.graph_build.large_scale.contracts as contracts_module
from skillfabric_experiments.graph_build.large_scale.contracts import (
    LargeScaleContractExtractionError,
    LargeScaleContractExtractor,
    extract_skill_contracts_large_scale,
)


def _skill(index: int) -> SkillNode:
    return SkillNode(
        id=f"skill:s{index}",
        type="skill",
        name=f"s{index}",
        description=f"Skill {index}.",
        raw_text=f"# s{index}\nSkill {index}.\n",
        content_hash=f"hash-{index}",
    )


def _payload() -> dict[str, Any]:
    return {
        "capability": "Process one skill.",
        "when_to_use": "Use for one skill.",
        "requires": [],
        "produces": [],
        "tools": [],
        "evidence": [{"line": 2}],
    }


def test_contract_extractor_requests_provider_json_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    def complete(**kwargs: Any) -> str:
        calls.append(kwargs)
        return json.dumps(_payload())

    monkeypatch.setattr(contracts_module, "litellm_completion", complete)
    extractor = LargeScaleContractExtractor(
        LLMConfig(api_base="https://example.invalid", api_key="test", model="test-model")
    )

    extractor.extract(_skill(0))

    assert calls[0]["response_format"] == {"type": "json_object"}


def test_contract_extractor_appends_validation_feedback_to_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    def complete(**kwargs: Any) -> str:
        calls.append(kwargs)
        return json.dumps(_payload())

    monkeypatch.setattr(contracts_module, "litellm_completion", complete)
    extractor = LargeScaleContractExtractor(
        LLMConfig(api_base="https://example.invalid", api_key="test", model="test-model")
    )

    extractor.extract(
        _skill(0),
        validation_feedback="contract evidence contains no valid source lines",
    )

    retry_message = calls[0]["messages"][-1]["content"]
    assert "validation_feedback" in retry_message
    assert "contract evidence contains no valid source lines" in retry_message
    assert "non-empty line numbers from skill_source" in retry_message


def test_contract_cache_is_content_and_prompt_scoped(tmp_path: Path) -> None:
    skills = [_skill(0), _skill(1)]
    calls: list[str] = []

    class Extractor:
        model_id = "test-model"

        def extract(self, skill: SkillNode) -> dict[str, Any]:
            calls.append(skill.id)
            return _payload()

    first = extract_skill_contracts_large_scale(
        skills,
        extractor=Extractor(),
        cache_path=tmp_path / "contracts.json",
        job_options=LLMJobOptions(concurrency=1, max_retries=0, progress_every=0),
    )
    second = extract_skill_contracts_large_scale(
        skills,
        extractor=Extractor(),
        cache_path=tmp_path / "contracts.json",
        job_options=LLMJobOptions(concurrency=1, max_retries=0, progress_every=0),
    )

    assert calls == [skill.id for skill in skills]
    assert [record.cache_hit for record in first] == [False, False]
    assert [record.cache_hit for record in second] == [True, True]
    assert [record.contract.skill_id for record in second] == [skill.id for skill in skills]


def test_contract_cache_recomputes_changed_skill_only(tmp_path: Path) -> None:
    skills = [_skill(0), _skill(1)]
    calls: list[str] = []

    class Extractor:
        model_id = "test-model"

        def extract(self, skill: SkillNode) -> dict[str, Any]:
            calls.append(skill.content_hash)
            return _payload()

    options = LLMJobOptions(concurrency=1, max_retries=0, progress_every=0)
    cache_path = tmp_path / "contracts.json"
    extract_skill_contracts_large_scale(
        skills,
        extractor=Extractor(),
        cache_path=cache_path,
        job_options=options,
    )
    changed = SkillNode(
        id=skills[1].id,
        type="skill",
        name=skills[1].name,
        description=skills[1].description,
        raw_text=skills[1].raw_text + "Changed.\n",
        content_hash="changed-hash",
    )
    records = extract_skill_contracts_large_scale(
        [skills[0], changed],
        extractor=Extractor(),
        cache_path=cache_path,
        job_options=options,
    )

    assert calls == ["hash-0", "hash-1", "changed-hash"]
    assert [record.cache_hit for record in records] == [True, False]


def test_empty_source_contract_skips_llm_and_reuses_cache(tmp_path: Path) -> None:
    empty = SkillNode(
        id="skill:empty",
        type="skill",
        name="empty",
        description="Official package with an empty source.",
        raw_text="",
        content_hash="empty-hash",
    )
    cache_path = tmp_path / "contracts.json"

    class Extractor:
        model_id = "test-model"

        def extract(self, _skill: SkillNode) -> dict[str, Any]:
            raise AssertionError("empty sources must not call the LLM")

    first = extract_skill_contracts_large_scale(
        [empty],
        extractor=Extractor(),
        cache_path=cache_path,
        job_options=LLMJobOptions(concurrency=1, max_retries=0, progress_every=0),
    )
    second = extract_skill_contracts_large_scale(
        [empty],
        extractor=Extractor(),
        cache_path=cache_path,
        job_options=LLMJobOptions(concurrency=1, max_retries=0, progress_every=0),
    )

    assert first[0].contract.source_status == "empty"
    assert first[0].cache_hit is False
    assert second[0].contract == first[0].contract
    assert second[0].cache_hit is True


def test_contract_retry_receives_validation_feedback(tmp_path: Path) -> None:
    feedback: list[str | None] = []

    class Extractor:
        model_id = "test-model"

        def extract(
            self,
            _skill: SkillNode,
            *,
            validation_feedback: str | None = None,
        ) -> dict[str, Any]:
            feedback.append(validation_feedback)
            payload = _payload()
            if validation_feedback is None:
                payload["evidence"] = [{"line": 99}]
            return payload

    records = extract_skill_contracts_large_scale(
        [_skill(0)],
        extractor=Extractor(),
        cache_path=tmp_path / "contracts.json",
        job_options=LLMJobOptions(
            concurrency=1,
            max_retries=1,
            retry_backoff_seconds=0,
            progress_every=0,
        ),
    )

    assert records[0].contract.skill_id == _skill(0).id
    assert feedback[0] is None
    assert feedback[1] is not None
    assert "no valid source lines" in feedback[1]
    assert "non-empty line numbers from skill_source" in feedback[1]


def test_large_scale_contract_accepts_repeated_normalized_tool_once(tmp_path: Path) -> None:
    calls = 0

    class Extractor:
        model_id = "test-model"

        def extract(self, _skill: SkillNode) -> dict[str, Any]:
            nonlocal calls
            calls += 1
            payload = _payload()
            payload["tools"] = [
                {
                    "name": "nix_shell",
                    "description": "Run a command in a Nix development shell.",
                    "evidence": [{"line": 2}],
                },
                {
                    "name": "NIX-SHELL",
                    "description": "Repeated spelling of the same command.",
                    "evidence": [{"line": 99}],
                },
            ]
            return payload

    records = extract_skill_contracts_large_scale(
        [_skill(0)],
        extractor=Extractor(),
        cache_path=tmp_path / "contracts.json",
        job_options=LLMJobOptions(
            concurrency=1,
            max_retries=0,
            progress_every=0,
        ),
    )

    assert calls == 1
    assert [field.name for field in records[0].contract.tools] == ["nix_shell"]


def test_contract_failure_reports_every_terminal_failure(tmp_path: Path) -> None:
    skills = [_skill(0), _skill(1)]

    class Extractor:
        model_id = "test-model"

        def extract(self, _skill: SkillNode) -> dict[str, Any]:
            payload = _payload()
            payload["evidence"] = [{"line": 99}]
            return payload

    with pytest.raises(
        LargeScaleContractExtractionError,
        match="2 contract extractions failed",
    ) as captured:
        extract_skill_contracts_large_scale(
            skills,
            extractor=Extractor(),
            cache_path=tmp_path / "contracts.json",
            job_options=LLMJobOptions(concurrency=1, max_retries=0, progress_every=0),
        )

    assert skills[0].id in str(captured.value)
    assert skills[1].id in str(captured.value)

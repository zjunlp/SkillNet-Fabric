from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from skillfabric.wiki.explorer.backends import codex as product_codex
from skillfabric.wiki.explorer.backends.codex_session import CodexStructuredOutputError
from skillfabric.wiki.explorer.skill_package import SkillPackage

from skillfabric_experiments.skillrouter.skillfabric_backend import (
    SkillRouterCodexWikiExplorerBackend,
)
from skillfabric_experiments.skillrouter.skillfabric_prompt import SKILLROUTER_PROMPT_ID


def _package() -> dict[str, object]:
    return {
        "selected_skills": [
            {
                "skill_id": "skill:citation-check",
                "role": "Verify citations.",
                "evidence": [{"path": "skills/sources/citation-check/SKILL.md"}],
            }
        ],
        "near_misses": [],
        "coverage_gaps": [],
        "wiki_pages_read": ["skills/sources/citation-check/SKILL.md"],
        "rationale": "The source directly supports citation verification.",
    }


def test_backend_uses_experiment_prompt_and_product_result_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wiki = tmp_path / "task_wiki"
    wiki.mkdir()
    trace = tmp_path / "trace"
    env_file = tmp_path / "runtime.env"
    validation_calls: list[SkillPackage] = []

    def run_explore(_self: object, **options: object) -> tuple[dict[str, object], dict[str, str]]:
        assert options["command_budget"] > 0
        return (_package(), {"server_version": "test"})

    def validate_operational_result(
        _self: object,
        package: SkillPackage,
        *,
        explorer_dir: Path,
    ) -> None:
        assert explorer_dir == trace / "explorer"
        validation_calls.append(package)

    monkeypatch.setattr(
        product_codex, "build_codex_sdk_env", lambda *_args, **_kwargs: SimpleNamespace()
    )
    monkeypatch.setattr(
        SkillRouterCodexWikiExplorerBackend,
        "_explore",
        run_explore,
    )
    monkeypatch.setattr(
        SkillRouterCodexWikiExplorerBackend,
        "validate_operational_result",
        validate_operational_result,
    )

    package = SkillRouterCodexWikiExplorerBackend(
        env_file=env_file,
        max_selected_skills=5,
        required_selected_skills=5,
        sdk_runtime=SimpleNamespace(__version__="test"),
    ).explore(
        query="Verify citations.",
        task_wiki_root=wiki,
        trace_dir=trace,
    )

    artifacts = trace / "explorer"
    prompt_spec = json.loads((artifacts / "prompt_spec.json").read_text(encoding="utf-8"))
    backend = json.loads((artifacts / "backend.json").read_text(encoding="utf-8"))
    assert package.to_dict() == _package()
    assert validation_calls == [package]
    assert prompt_spec["prompt_id"] == SKILLROUTER_PROMPT_ID
    assert "rank exactly 5 skills" in prompt_spec["system_prompt"]
    assert backend["prompt_id"] == SKILLROUTER_PROMPT_ID
    assert json.loads((artifacts / "skill_package.json").read_text()) == _package()


def test_backend_preserves_product_structured_output_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wiki = tmp_path / "task_wiki"
    wiki.mkdir()
    trace = tmp_path / "trace"

    def run_explore(_self: object, **options: object) -> tuple[dict[str, object], dict[str, str]]:
        assert options["command_budget"] > 0
        return ({"selected_skills": []}, {})

    monkeypatch.setattr(
        product_codex, "build_codex_sdk_env", lambda *_args, **_kwargs: SimpleNamespace()
    )
    monkeypatch.setattr(SkillRouterCodexWikiExplorerBackend, "_explore", run_explore)

    with pytest.raises(
        CodexStructuredOutputError,
        match="invalid structured skill package",
    ):
        SkillRouterCodexWikiExplorerBackend(
            env_file=tmp_path / "runtime.env",
            max_selected_skills=5,
            required_selected_skills=5,
            sdk_runtime=SimpleNamespace(__version__="test"),
        ).explore(
            query="Verify citations.",
            task_wiki_root=wiki,
            trace_dir=trace,
        )

    error = json.loads((trace / "explorer" / "error.json").read_text(encoding="utf-8"))
    assert error["error_type"] == "CodexStructuredOutputError"

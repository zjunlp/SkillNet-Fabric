from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from skillfabric.wiki.explorer.backends.codex import CODEX_EXECUTION_CONTRACT
from skillfabric.wiki.explorer.skill_package import SkillPackage

import skillfabric_experiments.skillsbench.codex_explorer as codex_explorer_module
from skillfabric_experiments.skillsbench.codex_explorer import (
    CodexExplorerConfig,
    CodexWikiExplorer,
)
from skillfabric_experiments.skillsbench.skillfabric_method import TelemetryIncompleteError


def _task_wiki(tmp_path: Path) -> Path:
    root = tmp_path / "private-data" / "query-wiki"
    root.mkdir(parents=True)
    (root / "index.md").write_text("# Query wiki\n", encoding="utf-8")
    return root


def _package() -> dict:
    return {
        "selected_skills": [
            {
                "skill_id": "skill:first-1111111111111111",
                "role": "Needed capability",
                "evidence": [{"path": "index.md"}],
            }
        ],
        "near_misses": [],
        "coverage_gaps": [],
        "wiki_pages_read": ["index.md"],
        "rationale": "The skill covers the requested capability.",
    }


def test_explorer_runtime_settings_are_configurable() -> None:
    config = CodexExplorerConfig(
        model="gpt-5.4-mini",
        reasoning_effort="medium",
        codex_binary="/current/codex",
        timeout_seconds=900,
        max_attempts=4,
        retry_delay_seconds=0,
    )

    assert config.timeout_seconds == 900
    assert config.max_attempts == 4
    assert config.retry_delay_seconds == 0


def test_explorer_delegates_to_the_product_codex_backend(tmp_path: Path) -> None:
    wiki = _task_wiki(tmp_path)
    trace = tmp_path / "trial-01" / "task-a" / "route"
    calls: dict[str, object] = {}
    backend = object()

    def backend_factory(**kwargs):
        calls["backend"] = kwargs
        route_env = Path(kwargs["env_file"]).read_text(encoding="utf-8")
        assert route_env == (
            "OPENAI_API_KEY=skillsbench-key\nOPENAI_BASE_URL=https://company.example/v1\n"
        )
        return backend

    def product_explorer(config, *, query, task_wiki_root, trace_dir, backend):
        calls["product"] = {
            "config": config,
            "query": query,
            "task_wiki_root": task_wiki_root,
            "trace_dir": trace_dir,
            "backend": backend,
        }
        closure_root = trace_dir / "explorer"
        closure_root.mkdir(parents=True)
        (closure_root / "closure.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "status": "completed",
                    "outcome": "completed_nonempty",
                    "winning_attempt": 1,
                    "attempts": [
                        {
                            "attempt": 1,
                            "status": "completed",
                            "usage": {
                                "input_tokens": 8,
                                "output_tokens": 2,
                                "cache_read_input_tokens": 3,
                            },
                            "unmetered_attempt": False,
                            "cost_usd": 0.125,
                        }
                    ],
                    "aggregate_usage": {
                        "input_tokens": 8,
                        "output_tokens": 2,
                        "cache_read_input_tokens": 3,
                        "total_cost_usd": 0.125,
                    },
                }
            ),
            encoding="utf-8",
        )
        return SimpleNamespace(package=SkillPackage.from_dict(_package()))

    explorer = CodexWikiExplorer(
        CodexExplorerConfig(
            model="gpt-5.4-mini",
            reasoning_effort="medium",
            codex_binary=str(tmp_path / "frozen-codex"),
        ),
        source_env={
            "OPENAI_API_KEY": "skillsbench-key",
            "OPENAI_BASE_URL": "https://company.example/v1",
        },
        backend_factory=backend_factory,
        explore_task_wiki_fn=product_explorer,
    )

    outcome = explorer.explore(
        query="Route this task.",
        task_wiki_root=wiki,
        trace_dir=trace,
    )

    backend_options = calls["backend"]
    assert isinstance(backend_options, dict)
    assert backend_options["max_selected_skills"] == 10
    assert "required_selected_skills" not in backend_options
    assert backend_options["model"] == "gpt-5.4-mini"
    assert backend_options["reasoning_effort"] == "medium"
    assert backend_options["execution_timeout_seconds"] == 0.0
    assert backend_options["execution_contract"] == CODEX_EXECUTION_CONTRACT.to_dict()
    assert backend_options["codex_bin"] == str(tmp_path / "frozen-codex")
    product_call = calls["product"]
    assert isinstance(product_call, dict)
    product_config = product_call["config"]
    assert product_config.execution_timeout_seconds == 0.0
    assert product_config.max_attempts == 2
    assert product_config.retry_delay_seconds == 5.0
    assert product_call["backend"] is backend
    assert outcome.package.selected_skills[0].skill_id == "skill:first-1111111111111111"
    assert outcome.usage.input_tokens == 8
    assert outcome.usage.output_tokens == 2
    assert outcome.usage.cache_read_input_tokens == 3
    assert outcome.usage.attempts == 1
    assert outcome.usage.cost_usd == 0.125
    assert outcome.artifact_paths == ("route/explorer",)


def test_runtime_preflight_checks_the_configured_current_binary(
    tmp_path: Path,
) -> None:
    validator = getattr(
        codex_explorer_module,
        "validate_skillfabric_route_runtime",
        None,
    )
    assert callable(validator), "SkillFabric route runtime preflight is missing"

    binary = tmp_path / "codex"
    binary.write_bytes(b"current-codex")
    binary.chmod(0o755)

    config = CodexExplorerConfig(
        model="gpt-5.4-mini",
        reasoning_effort="medium",
        codex_binary=str(binary),
        timeout_seconds=900,
        max_attempts=4,
        retry_delay_seconds=0,
    )

    report = validator(config)

    assert report == {
        "backend": "CodexWikiExplorerBackend",
        "timeout_seconds": 900,
        "max_attempts": 4,
        "retry_delay_seconds": 0,
    }


def test_explorer_fails_closed_on_an_unmetered_product_attempt(tmp_path: Path) -> None:
    wiki = _task_wiki(tmp_path)
    trace = tmp_path / "trial-01" / "task-a" / "route"

    def product_explorer(_config, *, trace_dir, **_kwargs):
        closure_root = trace_dir / "explorer"
        closure_root.mkdir(parents=True)
        (closure_root / "closure.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "status": "route_failed",
                    "outcome": "route_failed",
                    "winning_attempt": None,
                    "attempts": [
                        {
                            "attempt": 1,
                            "status": "failed",
                            "usage": None,
                            "unmetered_attempt": True,
                            "cost_usd": None,
                        }
                    ],
                    "aggregate_usage": {"attempts": []},
                }
            ),
            encoding="utf-8",
        )
        return SimpleNamespace(package=SkillPackage.from_dict(_package()))

    explorer = CodexWikiExplorer(
        CodexExplorerConfig(
            model="gpt-5.4-mini",
            reasoning_effort="medium",
            codex_binary=str(tmp_path / "frozen-codex"),
        ),
        source_env={
            "OPENAI_API_KEY": "skillsbench-key",
            "OPENAI_BASE_URL": "https://company.example/v1",
        },
        backend_factory=lambda **_kwargs: object(),
        explore_task_wiki_fn=product_explorer,
    )

    with pytest.raises(TelemetryIncompleteError, match="unmetered"):
        explorer.explore(
            query="Route this task.",
            task_wiki_root=wiki,
            trace_dir=trace,
        )

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

from skillfabric_experiments.skillrouter.capabilities import PreflightReport
from skillfabric_experiments.skillrouter.config import RunConfig
from skillfabric_experiments.skillrouter.methods.base import MethodContext
from skillfabric_experiments.skillrouter.methods.skillsvote import (
    SkillsVoteMethod,
    build_system_prompt,
    retrieved_output_schema,
)
from skillfabric_experiments.skillrouter.models import (
    BenchmarkTask,
    CapabilityReport,
    RouteRequest,
)


class _Corpus:
    def __init__(self, tmp_path: Path) -> None:
        self.workspace = tmp_path / "corpus-workspace"
        self.manifest_path = tmp_path / "corpus-manifest.json"
        self.root = self.workspace / "skills"
        self.root.mkdir(parents=True)
        self.manifest = SimpleNamespace(
            format="markdown",
            file_count=2,
            tree_sha256="1" * 64,
            prefix_map_sha256="2" * 64,
        )
        self.verify_calls = 0

    def verify(self) -> None:
        self.verify_calls += 1

    def resolve(self, paths: Any, *, budget: int) -> Any:
        values = tuple(paths)[:budget]
        return SimpleNamespace(
            native_items=values,
            canonical_ids=tuple(
                f"skill:resolved-{index:016x}" for index, _value in enumerate(values)
            ),
            invalid_items=(),
        )


def _config(tmp_path: Path, corpus: _Corpus) -> RunConfig:
    return RunConfig(
        budget=7,
        repetition=4,
        method="skillsvote",
        graph_workspace=None,
        env_file=tmp_path / ".env",
        codex_bin=tmp_path / "codex",
        runs_root=tmp_path / "runs",
        data_root=tmp_path / "data",
        identity_root=tmp_path / "identities",
        skillsvote_workspace=corpus.workspace,
        skillsvote_manifest=corpus.manifest_path,
        model="current-model",
        reasoning_effort="high",
        max_attempts=3,
        retry_delay_seconds=0,
    )


def _request(config: RunConfig) -> RouteRequest:
    return RouteRequest(
        run_id=config.run_id,
        trace_id="trace-04",
        task=BenchmarkTask(task_id="task-a", instruction_text="Find useful skills."),
        budget=config.budget,
    )


class _Method(SkillsVoteMethod):
    async def _run_attempt(
        self,
        request: RouteRequest,
    ) -> tuple[dict[str, Any], str, dict[str, int]]:
        del request
        return (
            {
                "items": [
                    {"skill_path": "1/alpha.md", "reason": "best"},
                    {"skill_path": "2/beta.md", "reason": "second"},
                ]
            },
            "session-current",
            {
                "input_tokens": 11,
                "cached_input_tokens": 0,
                "output_tokens": 3,
                "reasoning_output_tokens": 0,
                "total_tokens": 14,
            },
        )


def _method(tmp_path: Path) -> tuple[_Method, _Corpus]:
    corpus = _Corpus(tmp_path)
    config = _config(tmp_path, corpus)
    ticks = iter((10.0, 10.5))

    async def no_sleep(_seconds: float) -> None:
        return None

    return (
        _Method(
            config,
            corpus=corpus,
            codex_bin=config.codex_bin,
            codex_factory=object(),
            clock=ticks.__next__,
            sleeper=no_sleep,
        ),
        corpus,
    )


def test_metadata_and_preflight_use_current_config_without_runtime_locks(
    tmp_path: Path,
) -> None:
    method, corpus = _method(tmp_path)
    report = PreflightReport(
        data_report={"scored_tasks": 2},
        identity_report={"source_identities": 2},
        graph_report=None,
        capability=CapabilityReport(capable=True),
    )

    metadata = method.metadata()
    capability = method.preflight(MethodContext(config=method.config, preflight_report=report))

    assert metadata.method == "skillsvote"
    assert metadata.model == "current-model"
    assert metadata.details["requires_graph"] is False
    assert metadata.details["recommend_top_k"] == 7
    assert capability.capable is True
    assert capability.details["corpus_verified"] is True
    assert corpus.verify_calls == 1


def test_route_preserves_native_ranking_and_usage(tmp_path: Path) -> None:
    method, _ = _method(tmp_path)

    result = method.route(_request(method.config), tmp_path / "artifacts")

    assert result.status == "completed_nonempty"
    assert result.native_items == ("1/alpha.md", "2/beta.md")
    assert result.graph_skill_ids == (
        "skill:resolved-0000000000000000",
        "skill:resolved-0000000000000001",
    )
    assert result.selected_count == 2
    assert result.usage == {
        "input_tokens": 11,
        "cached_input_tokens": 0,
        "output_tokens": 3,
        "reasoning_output_tokens": 0,
        "total_tokens": 14,
    }
    assert result.attempts[0].status == "completed"
    assert (tmp_path / "artifacts" / "attempts" / "attempt-01" / "output.json").is_file()


def test_prompt_and_output_schema_keep_search_only_semantics() -> None:
    prompt = build_system_prompt()
    schema = retrieved_output_schema()

    assert "Do not directly complete the task" in prompt
    assert "Return only real markdown files" in prompt
    assert schema["required"] == ["items"]
    assert schema["properties"]["items"]["items"]["required"] == [
        "skill_path",
        "reason",
    ]

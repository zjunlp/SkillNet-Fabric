from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from skillfabric.router.models import RouterAlternative, RouterBundle, RouterSkillCandidate
from skillfabric.wiki.explorer.skill_package import SkillPackage

from skillfabric_experiments.agentskillos.ablation.explorer import (
    AblationClaudeExplorerBackend,
    explore_ablation_wiki,
    validate_ablation_skill_package,
)
from skillfabric_experiments.agentskillos.ablation.fabric import (
    AblationFabric,
    _explorer_tool_calls,
)
from skillfabric_experiments.agentskillos.ablation.protocol import AblationVariant
from skillfabric_experiments.agentskillos.ablation.snapshots import BundleSnapshot
from skillfabric_experiments.core.artifacts import canonical_json_sha256


def _wiki(root: Path, *, cards: bool, sources: bool, relations: bool) -> Path:
    root.mkdir(parents=True)
    card_path = "skills/cards/alpha.md" if cards else None
    source_path = "skills/sources/alpha.md" if sources else None
    if card_path:
        path = root / card_path
        path.parent.mkdir(parents=True)
        path.write_text("# Alpha profile\n", encoding="utf-8")
    if source_path:
        path = root / source_path
        path.parent.mkdir(parents=True)
        path.write_text("# Alpha full page\n", encoding="utf-8")
    relations_path = "relations/semantic_edges.jsonl" if relations else None
    alternatives_path = "relations/alternatives.json" if relations else None
    if relations_path and alternatives_path:
        path = root / relations_path
        path.parent.mkdir(parents=True)
        path.write_text("", encoding="utf-8")
        (root / alternatives_path).write_text("[]\n", encoding="utf-8")
    manifest = {
        "schema_version": 1,
        "query": "Create output.",
        "skills": [
            {
                "skill_id": "skill:alpha",
                "name": "alpha",
                "description": "Creates output",
                "selectable": True,
                "card_path": card_path,
                "source_path": source_path,
            }
        ],
        "relations_path": relations_path,
        "alternatives_path": alternatives_path,
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (root / "index.md").write_text("# Task Wiki\n", encoding="utf-8")
    return root


def _package(evidence_path: str) -> SkillPackage:
    return SkillPackage.from_dict(
        {
            "selected_skills": [
                {
                    "skill_id": "skill:alpha",
                    "role": "Create the output",
                    "evidence": [{"path": evidence_path}],
                }
            ],
            "near_misses": [],
            "coverage_gaps": [],
            "wiki_pages_read": [evidence_path],
            "rationale": "Alpha covers the task.",
        }
    )


def _alternative_wiki(root: Path) -> Path:
    root.mkdir(parents=True)
    card = root / "skills" / "cards" / "alternative.md"
    source = root / "skills" / "sources" / "alternative.md"
    edges = root / "relations" / "semantic_edges.jsonl"
    alternatives = root / "relations" / "alternatives.json"
    for path, content in (
        (card, "# Alternative profile\n"),
        (source, "# Alternative full page\n"),
        (edges, ""),
        (alternatives, "[]\n"),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    manifest = {
        "schema_version": 1,
        "query": "Create output.",
        "skills": [
            {
                "skill_id": "skill:alternative",
                "name": "alternative",
                "description": "Alternative capability",
                "selectable": True,
                "card_path": "skills/cards/alternative.md",
                "source_path": "skills/sources/alternative.md",
            }
        ],
        "relations_path": "relations/semantic_edges.jsonl",
        "alternatives_path": "relations/alternatives.json",
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (root / "index.md").write_text("# Task Wiki\n", encoding="utf-8")
    return root


def _alternative_package() -> SkillPackage:
    return SkillPackage.from_dict(
        {
            "selected_skills": [
                {
                    "skill_id": "skill:alternative",
                    "role": "Create the output",
                    "evidence": [{"path": "skills/cards/alternative.md"}],
                }
            ],
            "near_misses": [],
            "coverage_gaps": [],
            "wiki_pages_read": ["skills/cards/alternative.md"],
            "rationale": "The alternative covers the task.",
        }
    )


class StubRuntime:
    class ResultMessage:
        def __init__(self, structured_output: Any) -> None:
            self.structured_output = structured_output
            self.duration_ms = 10
            self.total_cost_usd = 0.01
            self.usage = {"input_tokens": 20, "output_tokens": 5}
            self.model_usage = {}
            self.num_turns = 1
            self.is_error = False
            self.subtype = "success"
            self.result = ""

    class ClaudeAgentOptions:
        def __init__(self, **kwargs: Any) -> None:
            self.__dict__.update(kwargs)

    class HookMatcher:
        def __init__(self, **kwargs: Any) -> None:
            self.__dict__.update(kwargs)

    def __init__(self, output: dict[str, Any]) -> None:
        self.output = output
        self.options: Any = None
        self.calls = 0

    async def query(self, *, prompt: Any, options: Any):
        self.calls += 1
        self.options = options
        async for _event in prompt:
            pass
        yield self.ResultMessage(self.output)


@pytest.mark.parametrize(
    ("variant", "cards", "sources", "evidence_path"),
    [
        (AblationVariant.FULL, True, True, "skills/cards/alpha.md"),
        (AblationVariant.NO_GRAPH_EXPANSION, True, True, "skills/cards/alpha.md"),
        (AblationVariant.NO_RELATIONS, True, True, "skills/cards/alpha.md"),
        (AblationVariant.NO_CARDS, False, True, "skills/sources/alpha.md"),
        (AblationVariant.NO_SOURCES, True, False, "skills/cards/alpha.md"),
    ],
)
def test_variant_validator_accepts_evidence_from_its_available_own_channel(
    tmp_path: Path,
    variant: AblationVariant,
    cards: bool,
    sources: bool,
    evidence_path: str,
) -> None:
    root = _wiki(
        tmp_path / variant.value,
        cards=cards,
        sources=sources,
        relations=variant is not AblationVariant.NO_RELATIONS,
    )

    result = validate_ablation_skill_package(
        _package(evidence_path),
        root,
        variant=variant,
        max_selected_skills=8,
    )

    assert result.valid is True
    assert result.errors == ()


def test_full_validator_accepts_uniform_alternative_wiki(tmp_path: Path) -> None:
    result = validate_ablation_skill_package(
        _alternative_package(),
        _alternative_wiki(tmp_path / "wiki"),
        variant=AblationVariant.FULL,
        max_selected_skills=8,
    )

    assert result.valid is True
    assert result.errors == ()


def test_validator_rejects_evidence_from_a_disabled_channel_even_if_file_is_injected(
    tmp_path: Path,
) -> None:
    root = _wiki(tmp_path / "wiki", cards=True, sources=False, relations=True)
    injected = root / "skills" / "sources" / "alpha.md"
    injected.parent.mkdir(parents=True)
    injected.write_text("hidden source", encoding="utf-8")

    result = validate_ablation_skill_package(
        _package("skills/sources/alpha.md"),
        root,
        variant=AblationVariant.NO_SOURCES,
        max_selected_skills=8,
    )

    assert result.valid is False
    assert any("disabled Wiki channel" in error for error in result.errors)


def test_validator_rejects_manifest_channel_mismatch(tmp_path: Path) -> None:
    root = _wiki(tmp_path / "wiki", cards=True, sources=True, relations=False)

    with pytest.raises(ValueError, match="channel policy"):
        validate_ablation_skill_package(
            _package("skills/cards/alpha.md"),
            root,
            variant=AblationVariant.NO_SOURCES,
            max_selected_skills=8,
        )


@pytest.mark.parametrize(
    ("variant", "sources"),
    [
        (AblationVariant.FULL, True),
        (AblationVariant.NO_GRAPH_EXPANSION, True),
        (AblationVariant.NO_SOURCES, False),
    ],
)
def test_channel_backend_uses_read_only_tools_and_writes_audit_artifacts(
    tmp_path: Path,
    variant: AblationVariant,
    sources: bool,
) -> None:
    root = _wiki(tmp_path / "wiki", cards=True, sources=sources, relations=True)
    runtime = StubRuntime(_package("skills/cards/alpha.md").to_dict())
    trace = tmp_path / "trace"
    env_file = tmp_path / "runtime.env"
    env_file.write_text("MODEL=gpt-5.4-mini\n", encoding="utf-8")

    package = AblationClaudeExplorerBackend(
        variant=variant,
        env_file=env_file,
        model="gpt-5.4-mini",
        reasoning_effort="medium",
        sdk_runtime=runtime,
        execution_timeout_seconds=0,
    ).explore(query="Create output.", task_wiki_root=root, trace_dir=trace)

    assert package.selected_skills[0].skill_id == "skill:alpha"
    assert runtime.options.allowed_tools == ["Read", "LS", "Glob", "Grep"]
    context = json.loads((trace / "explorer" / "prompt_context.json").read_text())
    usage = json.loads((trace / "explorer" / "usage.json").read_text())
    assert context["allowed_tools"] == ["Read", "LS", "Glob", "Grep"]
    assert context["tool_budget"]["total"] == 27
    assert usage["tool_calls"] == 0


def test_analysis_tool_audit_sums_all_explorer_attempts(tmp_path: Path) -> None:
    trace = tmp_path / "trace"
    cc_dir = trace / "explorer"
    cc_dir.mkdir(parents=True)
    (cc_dir / "usage.json").write_text(
        json.dumps(
            {
                "attempts": [
                    {"input_tokens": 10, "tool_calls": 0},
                    {"input_tokens": 5, "tool_calls": 1},
                ]
            }
        ),
        encoding="utf-8",
    )

    assert _explorer_tool_calls(trace) == 1


def test_analysis_tool_audit_recovers_canonical_attempt_event_counts(tmp_path: Path) -> None:
    trace = tmp_path / "trace"
    cc_dir = trace / "explorer"
    attempts_dir = cc_dir / "attempts"
    attempts_dir.mkdir(parents=True)
    (cc_dir / "usage.json").write_text(
        json.dumps(
            {
                "attempts": [
                    {"input_tokens": 10},
                    {"input_tokens": 5},
                ]
            }
        ),
        encoding="utf-8",
    )
    for attempt, events in (
        (1, [{"event": "sdk:tool_allowed"}, {"event": "backend:finish"}]),
        (2, [{"event": "sdk:tool_allowed"}, {"event": "sdk:tool_allowed"}]),
    ):
        attempt_dir = attempts_dir / f"attempt-{attempt:02d}"
        attempt_dir.mkdir()
        (attempt_dir / "agent_events.jsonl").write_text(
            "".join(json.dumps(event) + "\n" for event in events),
            encoding="utf-8",
        )

    assert _explorer_tool_calls(trace) == 3


def test_ablation_explorer_retries_invalid_package_and_publishes_winner(
    tmp_path: Path,
) -> None:
    root = _wiki(tmp_path / "wiki", cards=True, sources=False, relations=True)

    class FlakyBackend:
        def __init__(self) -> None:
            self.calls = 0

        def explore(self, *, query: str, task_wiki_root: Path, trace_dir: Path):
            del query, task_wiki_root
            self.calls += 1
            cc_dir = trace_dir / "explorer"
            cc_dir.mkdir(parents=True)
            (cc_dir / "usage.json").write_text(
                json.dumps({"input_tokens": self.calls}), encoding="utf-8"
            )
            evidence = "skills/sources/alpha.md" if self.calls == 1 else "skills/cards/alpha.md"
            return _package(evidence)

    backend = FlakyBackend()
    run = explore_ablation_wiki(
        variant=AblationVariant.NO_SOURCES,
        query="Create output.",
        task_wiki_root=root,
        trace_dir=tmp_path / "trace",
        backend=backend,
        max_selected_skills=8,
        max_attempts=2,
        retry_delay_seconds=0,
        model="gpt-5.4-mini",
    )

    assert backend.calls == 2
    assert run.validation.valid is True
    assert run.package.selected_skills[0].evidence[0].path == "skills/cards/alpha.md"
    closure = json.loads((tmp_path / "trace" / "explorer" / "attempts.json").read_text())
    assert closure["accepted_attempt"] == 2
    assert len(closure["attempts"]) == 2


def test_ablation_fabric_routes_from_bundle_snapshot_and_writes_audit(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from skillfabric_experiments.agentskillos.ablation import fabric as ablation_fabric

    bundle = RouterBundle(
        query="Create output.",
        selected_skills=(
            RouterSkillCandidate(
                skill_id="skill:alpha",
                name="alpha",
                score=1.0,
                is_seed=True,
            ),
        ),
        graph_edges=(),
        alternatives=(),
    )
    snapshot = BundleSnapshot.create(
        task_id="document_creation_task1",
        query=bundle.query,
        bundle=bundle,
        seed_limit=8,
        expanded_limit=100,
        max_depth=2,
    )
    wiki_root = _wiki(tmp_path / "projected-wiki", cards=True, sources=False, relations=True)
    monkeypatch.setattr(
        ablation_fabric,
        "materialize_ablation_wiki",
        lambda *_args, **_kwargs: SimpleNamespace(root=wiki_root),
    )
    backend = SimpleNamespace(explore=lambda **_kwargs: _package("skills/cards/alpha.md"))
    workspace = tmp_path / "graph"
    (workspace / "runs").mkdir(parents=True)
    instance = AblationFabric(
        workspace=workspace,
        bundle_snapshot=snapshot,
        variant=AblationVariant.NO_SOURCES,
    )

    route = instance.route(
        bundle.query,
        trace_id="analysis-trace",
        explorer_backend=backend,
        max_selected_skills=8,
        seed_limit=8,
        expanded_limit=100,
        max_depth=2,
        explorer_model="gpt-5.4-mini",
        explorer_reasoning_effort="medium",
        explorer_max_turns=24,
        explorer_max_attempts=2,
        explorer_retry_delay_seconds=0,
    )

    assert route.selected_skill_ids == ["skill:alpha"]
    audit = json.loads((workspace / "runs" / "analysis-trace" / "analysis.json").read_text())
    assert audit["variant"] == "no_sources"
    assert audit["bundle_sha256"] == snapshot.bundle_sha256
    assert audit["primary_count"] == 1
    assert audit["alternative_count"] == 0
    assert audit["wiki_skill_count"] == 1
    assert audit["candidate_ids_sha256"] == canonical_json_sha256(["skill:alpha"])
    assert audit["channels"]["sources"] is False


def test_ablation_fabric_routes_alternative_with_full_protocol(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from skillfabric_experiments.agentskillos.ablation import fabric as ablation_fabric

    bundle = RouterBundle(
        query="Create output.",
        selected_skills=(
            RouterSkillCandidate(
                skill_id="skill:alpha",
                name="alpha",
                score=1.0,
                is_seed=True,
            ),
        ),
        graph_edges=(),
        alternatives=(
            RouterAlternative(
                skill_id="skill:alternative",
                name="alternative",
                alternative_to="skill:alpha",
                confidence=0.9,
                reason="Comparable capability.",
            ),
        ),
    )
    snapshot = BundleSnapshot.create(
        task_id="document_creation_task1",
        query=bundle.query,
        bundle=bundle,
        seed_limit=8,
        expanded_limit=100,
        max_depth=2,
    )
    wiki_root = _alternative_wiki(tmp_path / "projected-wiki")
    monkeypatch.setattr(
        ablation_fabric,
        "materialize_ablation_wiki",
        lambda *_args, **_kwargs: SimpleNamespace(root=wiki_root),
    )
    backend = SimpleNamespace(explore=lambda **_kwargs: _alternative_package())
    workspace = tmp_path / "graph"
    (workspace / "runs").mkdir(parents=True)
    instance = AblationFabric(
        workspace=workspace,
        bundle_snapshot=snapshot,
        variant=AblationVariant.FULL,
    )

    route = instance.route(
        bundle.query,
        trace_id="analysis-trace",
        explorer_backend=backend,
        max_selected_skills=8,
        seed_limit=8,
        expanded_limit=100,
        max_depth=2,
        explorer_model="gpt-5.4-mini",
        explorer_reasoning_effort="medium",
        explorer_max_turns=24,
        explorer_max_attempts=2,
        explorer_retry_delay_seconds=0,
    )

    assert route.selected_skill_ids == ["skill:alternative"]


def test_ablation_fabric_rejects_routing_drift_before_exploration(tmp_path: Path) -> None:
    bundle = RouterBundle(
        query="Create output.",
        selected_skills=(),
        graph_edges=(),
        alternatives=(),
    )
    snapshot = BundleSnapshot.create(
        task_id="document_creation_task1",
        query=bundle.query,
        bundle=bundle,
        seed_limit=8,
        expanded_limit=100,
        max_depth=2,
    )
    instance = AblationFabric(
        workspace=tmp_path / "graph",
        bundle_snapshot=snapshot,
        variant=AblationVariant.FULL,
    )

    with pytest.raises(ValueError, match="routing configuration"):
        instance.route(bundle.query, seed_limit=7)

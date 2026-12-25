from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from skillfabric.graph.contracts.models import SkillContract
from skillfabric.graph.models import Edge, EvidenceRef, GraphDocument
from skillfabric.registry.models import SkillNode
from skillfabric.storage import Workspace
from skillfabric.wiki.loader import WikiSource, load_wiki_source
from skillfabric.wiki.materializer import materialize_full_wiki
from skillfabric.wiki.models import WikiBuildConfig

from skillfabric_experiments.graph_build.large_scale.wiki import build_wiki_large_scale


def _skill(skill_id: str, name: str) -> SkillNode:
    raw_text = f"# {name}\nUse {name} for structured work.\n"
    return SkillNode(
        id=skill_id,
        type="skill",
        name=name,
        description=f"Use {name} for structured work.",
        raw_text=raw_text,
        content_hash=hashlib.sha256(raw_text.encode("utf-8")).hexdigest(),
    )


def _workspace(root: Path, skills: list[SkillNode], edges: list[Edge]) -> Path:
    graph = GraphDocument(build_id="wiki-fixture", nodes=skills, edges=edges)
    contracts = [
        SkillContract.from_extraction(
            skill,
            {
                "capability": f"Apply {skill.name}.",
                "when_to_use": f"Use when {skill.name} is required.",
                "requires": [],
                "produces": [],
                "tools": [],
                "evidence": [{"line": 2}],
            },
        )
        for skill in skills
    ]
    (root / "graph").mkdir(parents=True)
    (root / "reports").mkdir(parents=True)
    (root / "status.json").write_text(
        json.dumps({"state": "ready", "stage": "complete", "build_id": "wiki-fixture"}),
        encoding="utf-8",
    )
    (root / "graph" / "graph.json").write_text(json.dumps(graph.to_dict()), encoding="utf-8")
    (root / "graph" / "registry.jsonl").write_text(
        "".join(json.dumps(skill.to_dict(include_raw_text=True)) + "\n" for skill in skills),
        encoding="utf-8",
    )
    (root / "graph" / "contracts.jsonl").write_text(
        "".join(json.dumps(contract.to_dict()) + "\n" for contract in contracts),
        encoding="utf-8",
    )
    return root


def _fixture(root: Path) -> Path:
    skills = [_skill(f"skill:{name}", name.title()) for name in ("alpha", "beta", "gamma")]
    evidence = [
        EvidenceRef(skill=skills[0].id, line=2, text=skills[0].raw_text.splitlines()[1]),
        EvidenceRef(skill=skills[1].id, line=2, text=skills[1].raw_text.splitlines()[1]),
    ]
    edges = [
        Edge(
            source=skills[0].id,
            target=skills[1].id,
            type="depend_on",
            confidence=0.91,
            evidence=evidence,
            reason="Alpha establishes the input consumed by Beta.",
        ),
        Edge(
            source=skills[1].id,
            target=skills[2].id,
            type="compose_with",
            confidence=0.82,
            evidence=[
                EvidenceRef(
                    skill=skills[1].id,
                    line=2,
                    text=skills[1].raw_text.splitlines()[1],
                ),
                EvidenceRef(
                    skill=skills[2].id,
                    line=2,
                    text=skills[2].raw_text.splitlines()[1],
                ),
            ],
            reason="Beta and Gamma form an ordered workflow.",
        ),
    ]
    return _workspace(root, skills, edges)


def _tree_bytes(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_large_scale_wiki_is_byte_equal_to_product_wiki(tmp_path: Path) -> None:
    expected_root = _fixture(tmp_path / "expected")
    actual_root = _fixture(tmp_path / "actual")

    expected_workspace = Workspace(expected_root)
    expected = materialize_full_wiki(
        WikiBuildConfig(workspace=expected_root),
        source=load_wiki_source(expected_workspace),
    )
    actual = build_wiki_large_scale(WikiBuildConfig(workspace=actual_root))

    assert actual.pages_written == expected.pages_written
    assert actual.health.summary == expected.health.summary
    assert _tree_bytes(actual_root / "wiki") == _tree_bytes(expected_root / "wiki")


def test_large_scale_wiki_never_calls_per_skill_full_edge_scan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _fixture(tmp_path / "workspace")

    def reject_scan(_source: WikiSource, _skill_id: str) -> list[Edge]:
        raise AssertionError("per-skill full edge scan is forbidden")

    monkeypatch.setattr(WikiSource, "skill_core_links", reject_scan)

    result = build_wiki_large_scale(WikiBuildConfig(workspace=root))

    assert result.pages_written == 7


def test_large_scale_wiki_rejects_slug_collision_before_replacing_output(
    tmp_path: Path,
) -> None:
    root = _workspace(
        tmp_path / "workspace",
        [_skill("skill:a-b", "First"), _skill("skill:a_b", "Second")],
        [],
    )
    sentinel = root / "wiki" / "keep.md"
    sentinel.parent.mkdir(parents=True)
    sentinel.write_text("keep\n", encoding="utf-8")

    with pytest.raises(ValueError, match="slug collision"):
        build_wiki_large_scale(WikiBuildConfig(workspace=root))

    assert sentinel.read_text(encoding="utf-8") == "keep\n"

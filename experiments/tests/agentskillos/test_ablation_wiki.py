from __future__ import annotations

import json
from pathlib import Path

import pytest
from skillfabric.graph.contracts.models import SkillContract
from skillfabric.graph.models import Edge, EvidenceRef
from skillfabric.registry.models import SkillNode
from skillfabric.router.models import (
    ExpansionPath,
    ExpansionStep,
    RouterAlternative,
    RouterBundle,
    RouterSkillCandidate,
)
from skillfabric.wiki.loader import WikiSource

from skillfabric_experiments.agentskillos.ablation.prompting import build_ablation_prompt
from skillfabric_experiments.agentskillos.ablation.protocol import AblationVariant, project_bundle
from skillfabric_experiments.agentskillos.ablation.wiki import materialize_ablation_wiki


def _source() -> WikiSource:
    skills: dict[str, SkillNode] = {}
    contracts: dict[str, SkillContract] = {}
    for name in ("seed-a", "expanded-b", "alternative-c"):
        skill_id = f"skill:{name}"
        raw_text = f"# {name}\nUse {name} to create a verified artifact."
        skill = SkillNode(
            id=skill_id,
            type="skill",
            name=name,
            description=f"Capability for {name}",
            content_hash=f"hash-{name}",
            raw_text=raw_text,
        )
        evidence = EvidenceRef(skill=skill_id, line=2, text=raw_text.splitlines()[1])
        skills[skill_id] = skill
        contracts[skill_id] = SkillContract(
            skill_id=skill_id,
            content_hash=skill.content_hash,
            capability=f"Create an artifact with {name}.",
            when_to_use=f"Use when {name} is relevant.",
            requires=(),
            produces=(),
            tools=(),
            evidence=(evidence,),
        )
    edges = [
        Edge(
            source="skill:seed-a",
            target="skill:expanded-b",
            type="depend_on",
            confidence=0.9,
            reason="Seed A prepares B.",
            evidence=[EvidenceRef(skill="skill:seed-a", line=2, text="prepares B")],
        ),
        Edge(
            source="skill:alternative-c",
            target="skill:expanded-b",
            type="similar_to",
            confidence=0.85,
            reason="C can replace B.",
            evidence=[EvidenceRef(skill="skill:alternative-c", line=2, text="replace B")],
        ),
    ]
    return WikiSource(
        build_id="build-1",
        skills=skills,
        contracts=contracts,
        core_edges=edges,
    )


def _bundle() -> RouterBundle:
    dependency_step = ExpansionStep(
        source="skill:seed-a",
        target="skill:expanded-b",
        edge_type="depend_on",
        semantic_source="skill:seed-a",
        semantic_target="skill:expanded-b",
        confidence=0.9,
        reason="Seed A prepares B.",
    )
    similarity_step = ExpansionStep(
        source="skill:expanded-b",
        target="skill:alternative-c",
        edge_type="similar_to",
        semantic_source="skill:alternative-c",
        semantic_target="skill:expanded-b",
        confidence=0.85,
        reason="C can replace B.",
    )
    return RouterBundle(
        query="Create an artifact.",
        selected_skills=(
            RouterSkillCandidate(
                skill_id="skill:seed-a",
                name="seed-a",
                score=1.0,
                is_seed=True,
                retrieval_ranks={"embedding": 1},
            ),
            RouterSkillCandidate(
                skill_id="skill:expanded-b",
                name="expanded-b",
                score=0.8,
                graph_depth=1,
                introduced_by=(ExpansionPath(seed_skill="skill:seed-a", steps=(dependency_step,)),),
            ),
            RouterSkillCandidate(
                skill_id="skill:alternative-c",
                name="alternative-c",
                score=0.1,
                graph_depth=2,
                introduced_by=(
                    ExpansionPath(
                        seed_skill="skill:seed-a",
                        steps=(dependency_step, similarity_step),
                    ),
                ),
            ),
        ),
        graph_edges=tuple(_source().core_edges),
        alternatives=(
            RouterAlternative(
                skill_id="skill:alternative-c",
                name="alternative-c",
                alternative_to="skill:expanded-b",
                confidence=0.85,
                reason="C can replace B.",
            ),
        ),
    )


def _frozen_v1_bundle() -> RouterBundle:
    bundle = _bundle()
    return RouterBundle(
        query=bundle.query,
        selected_skills=bundle.selected_skills[:-1],
        graph_edges=bundle.graph_edges,
        alternatives=bundle.alternatives,
    )


def _tree(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_full_materializer_uses_uniform_schema_for_frozen_bundle(tmp_path: Path) -> None:
    result = materialize_ablation_wiki(
        tmp_path,
        _frozen_v1_bundle(),
        variant=AblationVariant.FULL,
        trace_dir=tmp_path / "frozen-v1",
        wiki_source=_source(),
    )

    manifest = json.loads((result.root / "manifest.json").read_text(encoding="utf-8"))
    rows = {row["skill_id"]: row for row in manifest["skills"]}
    alternative = rows["skill:alternative-c"]

    assert list(rows) == [
        "skill:seed-a",
        "skill:expanded-b",
        "skill:alternative-c",
    ]
    assert set(alternative) == {
        "skill_id",
        "name",
        "description",
        "selectable",
        "card_path",
        "source_path",
    }
    index = (result.root / "index.md").read_text(encoding="utf-8")
    assert "`skill:alternative-c`: Capability for alternative-c" in index
    assert "similar_alternative" not in index
    assert "Similar alternative to skill:expanded-b" in (
        result.root / alternative["card_path"]
    ).read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("variant", "missing", "present"),
    [
        (AblationVariant.NO_CARDS, "skills/cards", "skills/sources"),
        (AblationVariant.NO_SOURCES, "skills/sources", "skills/cards"),
        (AblationVariant.NO_RELATIONS, "relations", "skills/cards"),
    ],
)
def test_variant_materializer_physically_removes_disabled_channels(
    tmp_path: Path,
    variant: AblationVariant,
    missing: str,
    present: str,
) -> None:
    result = materialize_ablation_wiki(
        tmp_path,
        project_bundle(_bundle(), variant),
        variant=variant,
        trace_dir=tmp_path / variant.value,
        wiki_source=_source(),
    )

    assert not (result.root / missing).exists()
    assert (result.root / present).exists()


def test_no_relations_has_no_relation_or_origin_leakage(tmp_path: Path) -> None:
    result = materialize_ablation_wiki(
        tmp_path,
        project_bundle(_bundle(), AblationVariant.NO_RELATIONS),
        variant=AblationVariant.NO_RELATIONS,
        trace_dir=tmp_path / "no-relations",
        wiki_source=_source(),
    )
    manifest = json.loads((result.root / "manifest.json").read_text(encoding="utf-8"))
    rendered = "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted(result.root.rglob("*"))
        if path.is_file()
    )

    assert [row["skill_id"] for row in manifest["skills"]] == [
        "skill:seed-a",
        "skill:expanded-b",
        "skill:alternative-c",
    ]
    assert manifest["relations_path"] is None
    assert manifest["alternatives_path"] is None
    for leaked in (
        "depend_on",
        "compose_with",
        "similar_to",
        "semantic expansion",
        "Expansion paths",
        "Similar alternative",
        "C can replace B",
    ):
        assert leaked not in rendered


def test_all_variants_use_channel_prompt_and_remove_unavailable_instructions(
    tmp_path: Path,
) -> None:
    full_root = tmp_path / "full"
    full_root.mkdir()
    full = build_ablation_prompt(
        query="Create an artifact.",
        task_wiki_root=full_root,
        variant=AblationVariant.FULL,
        max_selected_skills=8,
    )
    no_graph = build_ablation_prompt(
        query="Create an artifact.",
        task_wiki_root=full_root,
        variant=AblationVariant.NO_GRAPH_EXPANSION,
        max_selected_skills=8,
    )

    assert full.prompt_id == "core_wiki_selector_profiles_pages_links_interactive_v1"
    assert no_graph.prompt_id == full.prompt_id
    assert no_graph.system_prompt == full.system_prompt
    assert no_graph.user_prompt == full.user_prompt

    roots: dict[AblationVariant, Path] = {}
    for variant in (
        AblationVariant.NO_RELATIONS,
        AblationVariant.NO_CARDS,
        AblationVariant.NO_SOURCES,
    ):
        result = materialize_ablation_wiki(
            tmp_path,
            project_bundle(_bundle(), variant),
            variant=variant,
            trace_dir=tmp_path / f"wiki-{variant.value}",
            wiki_source=_source(),
        )
        roots[variant] = result.root

    no_relations = build_ablation_prompt(
        query=_bundle().query,
        task_wiki_root=roots[AblationVariant.NO_RELATIONS],
        variant=AblationVariant.NO_RELATIONS,
        max_selected_skills=8,
    )
    no_cards = build_ablation_prompt(
        query=_bundle().query,
        task_wiki_root=roots[AblationVariant.NO_CARDS],
        variant=AblationVariant.NO_CARDS,
        max_selected_skills=8,
    )
    no_sources = build_ablation_prompt(
        query=_bundle().query,
        task_wiki_root=roots[AblationVariant.NO_SOURCES],
        variant=AblationVariant.NO_SOURCES,
        max_selected_skills=8,
    )
    assert "semantic_edges" not in no_relations.system_prompt
    assert "relation" not in no_relations.system_prompt.lower()
    assert "card" not in no_cards.system_prompt.lower()
    assert "source" not in no_sources.system_prompt.lower()

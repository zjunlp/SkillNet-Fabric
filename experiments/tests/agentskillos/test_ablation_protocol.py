from __future__ import annotations

import json
from pathlib import Path

import pytest
from skillfabric.graph.models import Edge
from skillfabric.router.models import (
    ExpansionPath,
    ExpansionStep,
    RouterAlternative,
    RouterBundle,
    RouterSkillCandidate,
)

from skillfabric_experiments.agentskillos.ablation.protocol import (
    ABLATION_PROTOCOL_VERSION,
    AblationVariant,
    candidate_ids,
    channel_policy,
    project_bundle,
    require_analysis_run_id,
)
from skillfabric_experiments.agentskillos.ablation.snapshots import (
    BundleSnapshot,
    load_bundle_snapshot,
    write_bundle_snapshot,
)
from skillfabric_experiments.core.artifacts import canonical_json_sha256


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
        graph_edges=(
            Edge(
                source="skill:seed-a",
                target="skill:expanded-b",
                type="depend_on",
                confidence=0.9,
                reason="Seed A prepares B.",
            ),
            Edge(
                source="skill:alternative-c",
                target="skill:expanded-b",
                type="similar_to",
                confidence=0.85,
                reason="C can replace B.",
            ),
        ),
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


def _snapshot(bundle: RouterBundle | None = None) -> BundleSnapshot:
    resolved = bundle or _bundle()
    return BundleSnapshot.create(
        task_id="document_creation_task1",
        query=resolved.query,
        bundle=resolved,
        seed_limit=8,
        expanded_limit=100,
        max_depth=2,
    )


def test_protocol_declares_exact_five_variants() -> None:
    assert [variant.value for variant in AblationVariant] == [
        "full",
        "no_graph_expansion",
        "no_relations",
        "no_cards",
        "no_sources",
    ]
    assert ABLATION_PROTOCOL_VERSION == "agentskillos-core-wiki-v5"


@pytest.mark.parametrize("value", ["", "../formal", "formal/run", ".hidden"])
def test_analysis_run_id_rejects_unsafe_paths(value: str) -> None:
    with pytest.raises(ValueError, match="analysis run_id"):
        require_analysis_run_id(value)


def test_channel_policies_match_preregistered_interventions() -> None:
    assert channel_policy(AblationVariant.FULL).to_dict() == {
        "cards": True,
        "sources": True,
        "relations": True,
    }
    assert channel_policy(AblationVariant.NO_CARDS).cards is False
    assert channel_policy(AblationVariant.NO_SOURCES).sources is False
    assert channel_policy(AblationVariant.NO_RELATIONS).relations is False


@pytest.mark.parametrize(
    "variant",
    [
        AblationVariant.FULL,
        AblationVariant.NO_RELATIONS,
        AblationVariant.NO_CARDS,
        AblationVariant.NO_SOURCES,
    ],
)
def test_non_localization_variants_preserve_candidate_ids_and_order(
    variant: AblationVariant,
) -> None:
    bundle = _bundle()

    projected = project_bundle(bundle, variant)

    assert candidate_ids(projected) == candidate_ids(bundle)


def test_no_graph_expansion_keeps_only_retrieval_seeds_and_seed_induced_edges() -> None:
    bundle = _bundle()
    seed_edge = Edge(
        source="skill:seed-a",
        target="skill:seed-d",
        type="compose_with",
        confidence=0.7,
        reason="The two retrieved seeds compose.",
    )
    second_seed = RouterSkillCandidate(
        skill_id="skill:seed-d",
        name="seed-d",
        score=0.7,
        is_seed=True,
        retrieval_ranks={"embedding": 2},
    )
    bundle = RouterBundle(
        query=bundle.query,
        selected_skills=(*bundle.selected_skills, second_seed),
        graph_edges=(*bundle.graph_edges, seed_edge),
        alternatives=bundle.alternatives,
    )

    projected = project_bundle(bundle, AblationVariant.NO_GRAPH_EXPANSION)

    assert candidate_ids(projected) == ("skill:seed-a", "skill:seed-d")
    assert projected.graph_edges == (seed_edge,)
    assert projected.alternatives == ()


def test_no_relations_removes_edges_paths_alternative_annotations_and_origins() -> None:
    projected = project_bundle(_bundle(), AblationVariant.NO_RELATIONS)

    assert projected.graph_edges == ()
    assert projected.alternatives == ()
    assert [candidate.skill_id for candidate in projected.selected_skills] == [
        "skill:seed-a",
        "skill:expanded-b",
        "skill:alternative-c",
    ]
    assert all(candidate.is_seed is False for candidate in projected.selected_skills)
    assert all(candidate.graph_depth == 0 for candidate in projected.selected_skills)
    assert all(candidate.introduced_by == () for candidate in projected.selected_skills)
    assert all(candidate.retrieval_ranks == {} for candidate in projected.selected_skills)


def test_bundle_snapshot_round_trips_with_stable_digest(tmp_path: Path) -> None:
    snapshot = _snapshot()
    path = tmp_path / "bundles" / f"{snapshot.task_id}.json"

    write_bundle_snapshot(path, snapshot)
    loaded = load_bundle_snapshot(path)

    assert loaded == snapshot
    assert loaded.routing == {"seed_limit": 8, "expanded_limit": 100, "max_depth": 2}
    assert loaded.bundle_sha256 == canonical_json_sha256(snapshot.bundle.to_dict())
    serialized = path.read_text(encoding="utf-8")
    assert str(tmp_path) not in serialized


def test_bundle_snapshot_rejects_tampered_bundle_digest(tmp_path: Path) -> None:
    snapshot = _snapshot()
    path = tmp_path / "bundle.json"
    write_bundle_snapshot(path, snapshot)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["bundle"]["query"] = "tampered"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="snapshot digest"):
        load_bundle_snapshot(path)

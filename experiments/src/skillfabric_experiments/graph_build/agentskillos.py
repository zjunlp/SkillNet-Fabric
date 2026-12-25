"""Canonical AgentSkillOS inputs for the experiment graph builder."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from skillfabric.registry.models import SkillNode
from skillfabric.registry.provenance import skill_pool_provenance
from skillfabric.registry.scanner import scan_and_parse

from skillfabric_experiments.core.artifacts import canonical_json_sha256
from skillfabric_experiments.graph_build.models import GraphDefinition, GraphKind, PreparedCorpus

AGENTSKILLOS_TIER_COUNTS = {
    "seeds": 53,
    "500": 500,
    "1k": 1000,
}


@dataclass(frozen=True, slots=True)
class AgentSkillOSCorpus:
    tier: str
    skill_root: Path
    definition: GraphDefinition
    prepared: PreparedCorpus
    skills: tuple[SkillNode, ...]


def load_agentskillos_corpus(tier: str, skill_root: str | Path) -> AgentSkillOSCorpus:
    """Load one strict top-level AgentSkillOS Skill pool without a graph workspace."""

    expected_count = AGENTSKILLOS_TIER_COUNTS.get(tier)
    if expected_count is None:
        raise ValueError(f"unsupported AgentSkillOS tier: {tier}")
    root = Path(skill_root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("AgentSkillOS Skill root must be a non-symlink directory")
    root = root.resolve()
    skills = tuple(sorted(scan_and_parse(root), key=lambda skill: skill.id))
    if len(skills) != expected_count:
        raise ValueError(
            f"AgentSkillOS tier {tier} contains {len(skills)} Skills; expected {expected_count}"
        )
    identities = tuple((skill.id, skill.content_hash) for skill in skills)
    if len(identities) != len({skill_id for skill_id, _digest in identities}):
        raise ValueError(f"AgentSkillOS tier {tier} contains duplicate Skill IDs")

    corpus_id = f"agentskillos-{tier}@locked"
    definition = GraphDefinition(
        graph=GraphKind.G_SR,
        corpus_id=corpus_id,
        included_layers=(f"agentskillos-{tier}",),
        excluded_layers=("skillrouter-gold", "skillsbench-v1.1-gold"),
        skill_count=expected_count,
    )
    nodes_sha256 = canonical_json_sha256(
        [{"id": skill_id, "content_hash": digest} for skill_id, digest in identities]
    )
    pool_provenance = skill_pool_provenance(root, skills=skills)
    prepared = PreparedCorpus(
        graph=GraphKind.G_SR,
        root=root,
        definition=definition,
        nodes=identities,
        nodes_sha256=nodes_sha256,
        manifest_sha256=canonical_json_sha256(
            {
                "schema_version": 1,
                "corpus_id": corpus_id,
                "tier": tier,
                "skill_count": expected_count,
                "nodes_sha256": nodes_sha256,
                "skill_pool": pool_provenance,
            }
        ),
        build_records_sha256=canonical_json_sha256(
            [skill.to_dict(include_raw_text=True) for skill in skills]
        ),
    )
    return AgentSkillOSCorpus(
        tier=tier,
        skill_root=root,
        definition=definition,
        prepared=prepared,
        skills=skills,
    )


__all__ = ["AGENTSKILLOS_TIER_COUNTS", "AgentSkillOSCorpus", "load_agentskillos_corpus"]

"""Configured variants and bundle projections for the Core Wiki ablation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from skillfabric.router.models import RouterBundle, RouterSkillCandidate

ABLATION_PROTOCOL_VERSION = "agentskillos-core-wiki-v5"
_ANALYSIS_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


class AblationVariant(StrEnum):
    FULL = "full"
    NO_GRAPH_EXPANSION = "no_graph_expansion"
    NO_RELATIONS = "no_relations"
    NO_CARDS = "no_cards"
    NO_SOURCES = "no_sources"


@dataclass(frozen=True, slots=True)
class WikiChannelPolicy:
    cards: bool
    sources: bool
    relations: bool

    def to_dict(self) -> dict[str, bool]:
        return {
            "cards": self.cards,
            "sources": self.sources,
            "relations": self.relations,
        }


_CHANNEL_POLICIES = {
    AblationVariant.FULL: WikiChannelPolicy(True, True, True),
    AblationVariant.NO_GRAPH_EXPANSION: WikiChannelPolicy(True, True, True),
    AblationVariant.NO_RELATIONS: WikiChannelPolicy(True, True, False),
    AblationVariant.NO_CARDS: WikiChannelPolicy(False, True, True),
    AblationVariant.NO_SOURCES: WikiChannelPolicy(True, False, True),
}


def channel_policy(variant: AblationVariant | str) -> WikiChannelPolicy:
    return _CHANNEL_POLICIES[AblationVariant(variant)]


def require_analysis_run_id(value: Any) -> str:
    """Validate an analysis run identifier before using it in a path."""

    if not isinstance(value, str) or _ANALYSIS_RUN_ID.fullmatch(value) is None:
        raise ValueError(
            "analysis run_id may contain only letters, numbers, dots, underscores, and hyphens"
        )
    return value


def candidate_ids(bundle: RouterBundle) -> tuple[str, ...]:
    """Return selectable IDs in their materialization order."""

    result = [candidate.skill_id for candidate in bundle.selected_skills]
    seen = set(result)
    for alternative in bundle.alternatives:
        if alternative.skill_id not in seen:
            result.append(alternative.skill_id)
            seen.add(alternative.skill_id)
    return tuple(result)


def project_bundle(bundle: RouterBundle, variant: AblationVariant | str) -> RouterBundle:
    """Apply only the candidate-level intervention owned by a variant."""

    resolved = AblationVariant(variant)
    if resolved is AblationVariant.NO_GRAPH_EXPANSION:
        seeds = tuple(candidate for candidate in bundle.selected_skills if candidate.is_seed)
        seed_ids = {candidate.skill_id for candidate in seeds}
        return RouterBundle(
            query=bundle.query,
            selected_skills=seeds,
            graph_edges=tuple(
                edge
                for edge in bundle.graph_edges
                if edge.source in seed_ids and edge.target in seed_ids
            ),
            alternatives=(),
        )
    if resolved is AblationVariant.NO_RELATIONS:
        names = {candidate.skill_id: candidate.name for candidate in bundle.selected_skills}
        names.update(
            {alternative.skill_id: alternative.name for alternative in bundle.alternatives}
        )
        sanitized = tuple(
            RouterSkillCandidate(
                skill_id=skill_id,
                name=names[skill_id],
                score=0.0,
            )
            for skill_id in candidate_ids(bundle)
        )
        return RouterBundle(
            query=bundle.query,
            selected_skills=sanitized,
            graph_edges=(),
            alternatives=(),
        )
    return bundle


__all__ = [
    "ABLATION_PROTOCOL_VERSION",
    "AblationVariant",
    "WikiChannelPolicy",
    "candidate_ids",
    "channel_policy",
    "project_bundle",
    "require_analysis_run_id",
]

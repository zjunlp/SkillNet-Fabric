"""Build each ablation Wiki and hash its evidence files."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from skillfabric.router.models import RouterAlternative, RouterBundle, RouterSkillCandidate
from skillfabric.storage import Workspace, atomic_write_text
from skillfabric.wiki.contract_pages import render_contract_card, render_untrusted_skill_source
from skillfabric.wiki.loader import WikiSource, load_wiki_source
from skillfabric.wiki.pages import slug
from skillfabric.wiki.task_wiki import TaskWikiBuildResult

from skillfabric_experiments.agentskillos.ablation.protocol import (
    AblationVariant,
    candidate_ids,
    channel_policy,
)
from skillfabric_experiments.core.artifacts import (
    atomic_write_jsonl as _write_jsonl,
)
from skillfabric_experiments.core.artifacts import (
    canonical_json_sha256,
)


@dataclass(frozen=True, slots=True)
class EvidenceClosure:
    sha256: str
    files: tuple[str, ...]


def materialize_ablation_wiki(
    workspace: Workspace | str | Path,
    bundle: RouterBundle,
    *,
    variant: AblationVariant | str,
    trace_dir: Path,
    wiki_source: WikiSource | None = None,
) -> TaskWikiBuildResult:
    """Build a Wiki with the evidence channels enabled for this variant."""

    resolved = AblationVariant(variant)
    workspace = workspace if isinstance(workspace, Workspace) else Workspace(workspace)
    source = wiki_source if wiki_source is not None else load_wiki_source(workspace)
    if not isinstance(source, WikiSource):
        raise TypeError("wiki_source must be a WikiSource")

    policy = channel_policy(resolved)
    query_root = trace_dir / "task_wiki"
    if query_root.exists():
        raise FileExistsError(f"task_wiki already exists: {query_root}")
    query_root.mkdir(parents=True)
    cards_dir = query_root / "skills" / "cards"
    sources_dir = query_root / "skills" / "sources"
    relations_dir = query_root / "relations"
    if policy.cards:
        cards_dir.mkdir(parents=True)
    if policy.sources:
        sources_dir.mkdir(parents=True)
    if policy.relations:
        relations_dir.mkdir(parents=True)

    ids = candidate_ids(bundle)
    missing = sorted(set(ids) - set(source.skills))
    if missing:
        raise ValueError(f"router bundle references unknown skills: {', '.join(missing)}")
    candidates = {candidate.skill_id: candidate for candidate in bundle.selected_skills}
    alternatives = {alternative.skill_id: alternative for alternative in bundle.alternatives}
    skill_rows: list[dict[str, Any]] = []
    for skill_id in ids:
        skill = source.skills[skill_id]
        card_path = f"skills/cards/{slug(skill_id)}.md" if policy.cards else None
        source_path = f"skills/sources/{slug(skill_id)}.md" if policy.sources else None
        if card_path is not None:
            atomic_write_text(
                query_root / card_path,
                _render_card(
                    source,
                    skill_id,
                    candidate=candidates.get(skill_id),
                    alternative=alternatives.get(skill_id),
                    include_relations=policy.relations,
                ),
            )
        if source_path is not None:
            atomic_write_text(query_root / source_path, render_untrusted_skill_source(skill))
        skill_rows.append(
            {
                "skill_id": skill.id,
                "name": skill.name,
                "description": skill.description,
                "selectable": True,
                "card_path": card_path,
                "source_path": source_path,
            }
        )

    relations_path: str | None = None
    alternatives_path: str | None = None
    if policy.relations:
        relations_path = "relations/semantic_edges.jsonl"
        alternatives_path = "relations/alternatives.json"
        _write_jsonl(
            query_root / relations_path,
            [edge.to_dict() for edge in bundle.graph_edges],
        )
        atomic_write_text(
            query_root / alternatives_path,
            json.dumps(
                [alternative.to_dict() for alternative in bundle.alternatives],
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
        )

    manifest = {
        "schema_version": 1,
        "query": bundle.query,
        "skills": skill_rows,
        "relations_path": relations_path,
        "alternatives_path": alternatives_path,
    }
    atomic_write_text(
        query_root / "manifest.json",
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
    )
    atomic_write_text(query_root / "index.md", _render_index(manifest))
    from skillfabric_experiments.agentskillos.ablation.prompting import build_ablation_prompt

    inspection_prompt = build_ablation_prompt(
        query="",
        task_wiki_root=query_root,
        variant=resolved,
        max_selected_skills=8,
    )
    atomic_write_text(query_root / "EXPLORER.md", inspection_prompt.system_prompt)
    return TaskWikiBuildResult(root=query_root)


def evidence_closure(task_wiki_root: str | Path) -> EvidenceClosure:
    """Hash every model-visible evidence file, excluding the controlling prompt."""

    root = Path(task_wiki_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"task_wiki root does not exist: {root}")
    files = tuple(
        path.relative_to(root).as_posix()
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "EXPLORER.md"
    )
    records = [
        {
            "path": relative,
            "sha256": hashlib.sha256((root / relative).read_bytes()).hexdigest(),
        }
        for relative in files
    ]
    return EvidenceClosure(sha256=canonical_json_sha256(records), files=files)


def _render_card(
    source: WikiSource,
    skill_id: str,
    *,
    candidate: RouterSkillCandidate | None,
    alternative: RouterAlternative | None,
    include_relations: bool,
) -> str:
    context: list[str] = []
    if include_relations and candidate is not None:
        context.extend(
            [
                f"- Origin: {'seed' if candidate.is_seed else 'semantic expansion'}",
                f"- RRF score: {candidate.score:.8f}",
                f"- Graph depth: {candidate.graph_depth}",
                "- Retrieval ranks: "
                + (
                    ", ".join(
                        f"{key}={value}" for key, value in sorted(candidate.retrieval_ranks.items())
                    )
                    or "none"
                ),
            ]
        )
        if candidate.introduced_by:
            context.append("- Expansion paths:")
            context.extend(
                f"  - {_render_path(path.to_dict())}" for path in candidate.introduced_by
            )
    if include_relations and alternative is not None:
        context.append(
            f"- Similar alternative to {alternative.alternative_to} "
            f"(confidence {alternative.confidence:.3f}): {alternative.reason}"
        )
    if not include_relations:
        context.append("- Candidate for task-specific selection.")
    return render_contract_card(
        source.skills[skill_id],
        source.contracts[skill_id],
        context_lines=context,
    )


def _render_path(payload: dict[str, Any]) -> str:
    parts = [str(payload.get("seed_skill", ""))]
    parts.extend(
        f"--{step.get('edge_type', '')}--> {step.get('target', '')}"
        for step in payload.get("steps", [])
        if isinstance(step, dict)
    )
    return " ".join(parts)


def _render_index(manifest: dict[str, Any]) -> str:
    lines = [
        "# Task Wiki",
        "",
        "Inspect only the evidence needed to choose the skills for this task.",
        "",
        "## Selectable Candidates",
    ]
    for row in manifest["skills"]:
        locations = [
            f"profile=`{row['card_path']}`" if row["card_path"] else "",
            f"full_page=`{row['source_path']}`" if row["source_path"] else "",
        ]
        lines.extend(
            [
                f"- `{row['skill_id']}`: {row['description']}",
                "  " + " ".join(item for item in locations if item),
            ]
        )
    if manifest["relations_path"]:
        lines.extend(
            [
                "",
                "## Semantic Links",
                "",
                f"- links: `{manifest['relations_path']}`",
                f"- alternatives: `{manifest['alternatives_path']}`",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


__all__ = [
    "EvidenceClosure",
    "evidence_closure",
    "materialize_ablation_wiki",
]

"""Indexed, streaming Wiki materialization for large graph workspaces."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from skillfabric.graph.models import Edge
from skillfabric.storage import Workspace, atomic_write_text
from skillfabric.wiki.health import (
    INDEX_LINK_RE,
    WIKILINK_RE,
    _generated_wiki_text,
    _strip_fenced_code_blocks,
    _wikilink_skill_slug,
    _wikilink_target_path,
    write_wiki_health_report,
)
from skillfabric.wiki.indexer import render_index
from skillfabric.wiki.loader import WikiSource, load_wiki_source
from skillfabric.wiki.materializer import _reset_wiki_output
from skillfabric.wiki.models import WikiBuildConfig, WikiBuildResult, WikiHealthReport
from skillfabric.wiki.pages import slug
from skillfabric.wiki.renderers import (
    _first_paragraph,
    _skill_page,
    _skill_source_page,
)


class _IndexedWikiSource(WikiSource):
    __slots__ = ("_edge_index", "skill_id_by_slug", "slug_by_id")

    def __init__(
        self,
        source: WikiSource,
        *,
        edge_index: dict[str, list[Edge]],
        slug_by_id: dict[str, str],
        skill_id_by_slug: dict[str, str],
    ) -> None:
        super().__init__(
            build_id=source.build_id,
            skills=source.skills,
            contracts=source.contracts,
            core_edges=source.core_edges,
        )
        self._edge_index = edge_index
        self.slug_by_id = slug_by_id
        self.skill_id_by_slug = skill_id_by_slug

    def skill_core_links(self, skill_id: str) -> list[Edge]:
        return self._edge_index[skill_id]


def build_wiki_large_scale(config: WikiBuildConfig) -> WikiBuildResult:
    """Build byte-compatible Wiki pages without retaining rendered bodies."""

    workspace = Workspace(config.workspace)
    workspace.ensure()
    source = _index_source(load_wiki_source(workspace))

    _reset_wiki_output(workspace)
    page_summaries: dict[str, str] = {}
    pages_written = 0
    for _skill_id, skill in sorted(source.skills.items(), key=lambda item: item[1].name):
        card = _skill_page(source, skill, config, workspace)
        atomic_write_text(card.path, card.text)
        page_summaries[card.entity_id] = _first_paragraph(card.text)
        pages_written += 1

        source_page = _skill_source_page(skill, workspace)
        atomic_write_text(source_page.path, source_page.text)
        pages_written += 1

    index_text = render_index(source, page_summaries)
    atomic_write_text(workspace.wiki_dir / "index.md", index_text)
    pages_written += 1
    health = _analyze_wiki_health_indexed(workspace, source)
    write_wiki_health_report(workspace, health)
    if any(health.summary.values()):
        raise ValueError(f"Full Wiki health check failed: {health.summary}")
    result = WikiBuildResult(
        pages_written=pages_written,
        health=health,
        workspace=workspace.root,
    )
    append_log(workspace.reports_dir / "wiki_log.md", result=result, build_id=source.build_id)
    return result


def append_log(path: Path, *, result: WikiBuildResult, build_id: str) -> None:
    existing = path.read_text(encoding="utf-8") if path.exists() else "# Wiki Log\n\n"
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    entry = (
        f"## [{now}] wiki-build | build_id={build_id}\n\n"
        f"- pages_written: {result.pages_written}\n"
        f"- health_warnings: {sum(result.health.summary.values())}\n\n"
    )
    atomic_write_text(path, existing.rstrip() + "\n\n" + entry)


def _index_source(source: WikiSource) -> _IndexedWikiSource:
    slug_by_id: dict[str, str] = {}
    skill_id_by_slug: dict[str, str] = {}
    for skill_id in source.skills:
        value = slug(skill_id)
        prior = skill_id_by_slug.get(value)
        if prior is not None and prior != skill_id:
            raise ValueError(f"skill slug collision: {prior} and {skill_id} both map to {value}")
        slug_by_id[skill_id] = value
        skill_id_by_slug[value] = skill_id

    edge_index = {skill_id: [] for skill_id in source.skills}
    for edge in source.core_edges:
        if edge.source not in edge_index or edge.target not in edge_index:
            raise ValueError("graph edge endpoint is outside the Wiki skill closure")
        edge_index[edge.source].append(edge)
        edge_index[edge.target].append(edge)
    return _IndexedWikiSource(
        source,
        edge_index=edge_index,
        slug_by_id=slug_by_id,
        skill_id_by_slug=skill_id_by_slug,
    )


def _analyze_wiki_health_indexed(
    workspace: Workspace,
    source: _IndexedWikiSource,
) -> WikiHealthReport:
    report = WikiHealthReport()
    wiki_dir = workspace.wiki_dir
    expected_skill_pages = {
        str(workspace.wiki_skill_cards_dir / f"{source.slug_by_id[skill_id]}.md")
        for skill_id in source.skills
    }
    for path in expected_skill_pages:
        if not Path(path).exists():
            report.missing_skill_pages.append(path)

    inbound: dict[str, int] = dict.fromkeys(source.skills, 0)
    for page in wiki_dir.rglob("*.md"):
        text = page.read_text(encoding="utf-8")
        relative = page.relative_to(wiki_dir).as_posix()
        if relative.startswith(("skills/source/", "skills/sources/", "references/skill-sources/")):
            continue
        generated_text = _generated_wiki_text(text)
        if "raw_output" in generated_text:
            report.raw_llm_output_leaks.append(str(page))
        if page.parent == workspace.wiki_skill_cards_dir and "## Inputs" not in text:
            report.skills_without_contract_sections.append(page.stem)
        if page.parent == workspace.wiki_skill_cards_dir and "## Related Skills" not in text:
            report.skills_without_related_links.append(page.stem)
        link_text = _strip_fenced_code_blocks(generated_text)
        targets = WIKILINK_RE.findall(link_text)
        if page == wiki_dir / "index.md":
            targets.extend(
                target
                for target in INDEX_LINK_RE.findall(link_text)
                if target.startswith("skills/")
            )
        for target in targets:
            target_path = _wikilink_target_path(wiki_dir, target)
            if not target_path.exists():
                report.broken_links.append(f"{page}: {target}")
            skill_slug = _wikilink_skill_slug(target)
            skill_id = source.skill_id_by_slug.get(skill_slug)
            if skill_id is not None:
                inbound[skill_id] += 1
    for skill_id, count in inbound.items():
        if count == 0:
            report.orphan_skill_pages.append(skill_id)
    return report


__all__ = ["build_wiki_large_scale"]

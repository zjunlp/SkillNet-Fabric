"""Materialize the stable Full Wiki from canonical graph artifacts."""

from __future__ import annotations

import shutil
from pathlib import Path

from skillfabric.storage import Workspace, atomic_write_text
from skillfabric.wiki.health import analyze_wiki_health, write_wiki_health_report
from skillfabric.wiki.indexer import render_index
from skillfabric.wiki.loader import WikiSource
from skillfabric.wiki.models import WikiBuildConfig, WikiBuildResult, WikiPage
from skillfabric.wiki.renderers import (
    _first_paragraph,
    _skill_page,
    _skill_source_page,
)


def materialize_full_wiki(
    config: WikiBuildConfig,
    *,
    source: WikiSource,
) -> WikiBuildResult:
    """Materialize the Full Wiki from one validated graph snapshot."""

    workspace = Workspace(config.workspace)
    workspace.ensure()
    pages = _entity_pages(source, config, workspace)
    page_summaries = _directory_page_summaries(pages)
    pages.extend(_directory_pages(source, page_summaries, workspace))
    _validate_page_paths(pages)
    _reset_wiki_output(workspace)
    for page in pages:
        atomic_write_text(page.path, page.text)
    health = analyze_wiki_health(workspace, source=source)
    write_wiki_health_report(workspace, health)
    if any(health.summary.values()):
        raise ValueError(f"Full Wiki health check failed: {health.summary}")
    return WikiBuildResult(
        pages_written=len(pages),
        health=health,
        workspace=workspace.root,
    )


def _entity_pages(
    source: WikiSource,
    config: WikiBuildConfig,
    workspace: Workspace,
) -> list[WikiPage]:
    pages: list[WikiPage] = []
    for _skill_id, skill in sorted(source.skills.items(), key=lambda item: item[1].name):
        pages.append(_skill_page(source, skill, config, workspace))
        pages.append(_skill_source_page(skill, workspace))
    return pages


def _directory_page_summaries(pages: list[WikiPage]) -> dict[str, str]:
    """Return summaries from routing pages, excluding second-stage source references."""

    summaries: dict[str, str] = {}
    for page in pages:
        if _is_skill_source_page(page):
            continue
        if page.page_type == "skill":
            summaries[page.entity_id] = _first_paragraph(page.text)
    return summaries


def _is_skill_source_page(page: WikiPage) -> bool:
    return (
        page.path.parent.name in {"source", "sources"} and page.path.parent.parent.name == "skills"
    )


def _directory_pages(
    source: WikiSource,
    page_summaries: dict[str, str],
    workspace: Workspace,
) -> list[WikiPage]:
    """Render the root wiki catalog."""

    return [
        WikiPage(
            path=workspace.wiki_dir / "index.md",
            page_type="index",
            entity_id="index",
            text=render_index(source, page_summaries),
        ),
    ]


def _validate_page_paths(pages: list[WikiPage]) -> None:
    owners: dict[Path, str] = {}
    for page in pages:
        prior = owners.get(page.path)
        if prior is not None:
            raise ValueError(
                f"wiki page path collision: {prior} and {page.entity_id} both map to {page.path}"
            )
        owners[page.path] = page.entity_id


def _reset_wiki_output(workspace: Workspace) -> None:
    """Replace the generated wiki only after source loading and summaries succeed."""

    if workspace.wiki_dir.exists():
        shutil.rmtree(workspace.wiki_dir)
    workspace.wiki_dir.mkdir(parents=True)

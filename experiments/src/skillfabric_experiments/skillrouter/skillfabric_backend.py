"""Experiment-only Codex backend with the SkillRouter ranking prompt."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from skillfabric.wiki.explorer.backends import codex as product_codex
from skillfabric.wiki.explorer.backends.codex_session import CodexStructuredOutputError
from skillfabric.wiki.explorer.skill_package import SkillPackage

from skillfabric_experiments.skillrouter.skillfabric_prompt import build_skillrouter_prompt_spec


@dataclass(slots=True)
class SkillRouterCodexWikiExplorerBackend(product_codex.CodexWikiExplorerBackend):
    """Use the product Codex lifecycle with the fixed SkillRouter top-K contract."""

    required_selected_skills: int | None = None

    def __post_init__(self) -> None:
        product_codex.CodexWikiExplorerBackend.__post_init__(self)
        if self.required_selected_skills != self.max_selected_skills:
            raise ValueError(
                "SkillRouter requires required_selected_skills to equal max_selected_skills"
            )

    def build_prompt_spec(
        self,
        *,
        query: str,
        task_wiki_root: str | Path,
    ) -> dict[str, Any]:
        return build_skillrouter_prompt_spec(
            query=query,
            task_wiki_root=task_wiki_root,
            max_selected_skills=self.max_selected_skills,
            required_selected_skills=self.required_selected_skills,
            tool_budget=dict(self.tool_budget or {}),
        )

    def validate_operational_result(
        self,
        package: SkillPackage,
        *,
        explorer_dir: Path,
    ) -> None:
        product_codex.CodexWikiExplorerBackend.validate_operational_result(
            self,
            package,
            explorer_dir=explorer_dir,
        )
        selected_count = len(package.selected_skills)
        if selected_count != self.required_selected_skills:
            raise CodexStructuredOutputError(
                f"selected skill count {selected_count} does not match "
                f"required_selected_skills={self.required_selected_skills}"
            )


__all__ = ["SkillRouterCodexWikiExplorerBackend"]

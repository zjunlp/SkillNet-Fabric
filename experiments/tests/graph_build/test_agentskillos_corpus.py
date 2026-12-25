from __future__ import annotations

from pathlib import Path

import pytest

from skillfabric_experiments.graph_build.agentskillos import load_agentskillos_corpus


def _skill_pool(root: Path, count: int) -> Path:
    for index in range(count):
        package = root / f"fixture-skill-{index:04d}"
        package.mkdir(parents=True)
        (package / "SKILL.md").write_text(
            "---\n"
            f"name: fixture-skill-{index:04d}\n"
            f"description: Fixture capability {index}.\n"
            "---\n\n"
            f"# Fixture skill {index}\n",
            encoding="utf-8",
        )
    return root


@pytest.mark.parametrize(
    ("tier", "directory", "expected_count"),
    [
        ("seeds", "skill_seeds", 53),
        ("500", "skill_top500", 500),
        ("1k", "skill_top1000", 1000),
    ],
)
def test_load_agentskillos_corpus_uses_the_canonical_skill_pool(
    tier: str,
    directory: str,
    expected_count: int,
    tmp_path: Path,
) -> None:
    skill_root = _skill_pool(tmp_path / directory, expected_count)

    corpus = load_agentskillos_corpus(tier, skill_root)

    assert corpus.skill_root == skill_root.resolve()
    assert corpus.definition.corpus_id == f"agentskillos-{tier}@locked"
    assert corpus.definition.skill_count == expected_count
    assert corpus.prepared.definition == corpus.definition
    assert corpus.prepared.root == skill_root.resolve()
    assert corpus.prepared.nodes == tuple(
        sorted((skill.id, skill.content_hash) for skill in corpus.skills)
    )
    assert len(corpus.skills) == expected_count


def test_load_agentskillos_corpus_is_deterministic(tmp_path: Path) -> None:
    skill_root = _skill_pool(tmp_path / "skill_seeds", 53)

    first = load_agentskillos_corpus("seeds", skill_root)
    second = load_agentskillos_corpus("seeds", skill_root)

    assert first.definition == second.definition
    assert first.prepared == second.prepared
    assert first.skills == second.skills


def test_load_agentskillos_corpus_rejects_the_wrong_tier_size(tmp_path: Path) -> None:
    package = tmp_path / "only-skill"
    package.mkdir()
    (package / "SKILL.md").write_text(
        "---\nname: only-skill\ndescription: Use the only skill.\n---\n# Only Skill\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=r"tier seeds contains 1 Skills; expected 53"):
        load_agentskillos_corpus("seeds", tmp_path)


def test_load_agentskillos_corpus_rejects_unknown_tier() -> None:
    with pytest.raises(ValueError, match="unsupported AgentSkillOS tier"):
        load_agentskillos_corpus("unknown", "unused")

from __future__ import annotations

import json
import stat
from pathlib import Path

import pytest

from skillfabric_experiments.skillrouter.data import HardSkillRecord, canonical_json_sha256
from skillfabric_experiments.skillrouter.identity import IdentityMap, IdentityReport


def _identity_map(source_ids: tuple[str, ...]) -> IdentityMap:
    graph_to_source = {
        f"skill:{source_id.replace('/', '-')}-{index:016x}": source_id
        for index, source_id in enumerate(source_ids, start=1)
    }
    source_to_graph = {source: graph for graph, source in graph_to_source.items()}
    counts = {
        "base_index_records": len(source_ids),
        "gold_index_records": 0,
        "index_records": len(source_ids),
        "unique_content_hashes": len(source_ids),
        "graph_ids": len(source_ids),
        "source_identities": len(source_ids),
        "hard_pool_ids": len(source_ids),
        "complete_hard_pool_closure": True,
        "base_index_sha256": "1" * 64,
        "gold_index_sha256": "2" * 64,
        "manifests_sha256": "3" * 64,
        "mapping_sha256": "4" * 64,
    }
    report = IdentityReport(
        **counts,
        snapshot_sha256=canonical_json_sha256(counts),
    )
    return IdentityMap(
        graph_to_source=graph_to_source,
        source_to_graph=source_to_graph,
        content_hash_by_graph_id=dict.fromkeys(graph_to_source, "5" * 64),
        report=report,
    )


def _records() -> tuple[HardSkillRecord, ...]:
    return (
        HardSkillRecord(
            skill_id="zeta/beta",
            name="Display Beta",
            description=("first line", "second line"),
            body="# Beta\n\nUse beta.",
            source="pool",
        ),
        HardSkillRecord(
            skill_id="alpha/alpha",
            name="Display Alpha",
            description="Alpha description",
            body="# Alpha\n\nUse alpha.",
            source="gt",
        ),
        HardSkillRecord(
            skill_id="alpha/gamma",
            name="Display Gamma",
            description="",
            body="",
            source="distractor",
        ),
    )


def _materialize(tmp_path: Path):
    from skillfabric_experiments.skillrouter.skillsvote_corpus import materialize_skillsvote_corpus

    records = _records()
    identities = _identity_map(tuple(record.skill_id for record in records))
    workspace = tmp_path / "workspaces" / "skillsvote-corpus"
    manifest_path = tmp_path / "manifests" / "skillsvote-corpus.json"
    manifest = materialize_skillsvote_corpus(
        records=iter(records),
        identity_map=identities,
        data_snapshot_sha256="6" * 64,
        hard_skills_sha256="7" * 64,
        workspace=workspace,
        manifest_path=manifest_path,
    )
    return identities, workspace, manifest_path, manifest


def test_prefixes_and_markdown_follow_vendored_skillsvote_semantics(tmp_path: Path) -> None:
    from skillfabric_experiments.skillrouter.skillsvote_corpus import SkillsVoteCorpus

    identities, workspace, manifest_path, manifest = _materialize(tmp_path)
    corpus = SkillsVoteCorpus.load(
        workspace=workspace,
        manifest_path=manifest_path,
        identity_map=identities,
    )

    assert corpus.prefix_map == {"alpha": "1", "zeta": "2"}
    assert manifest.file_count == 3
    assert manifest.prefix_count == 2
    assert corpus.root == workspace / "skills"
    assert not (corpus.root / "prefix-map.json").exists()
    assert json.loads((workspace / "prefix-map.json").read_text()) == corpus.prefix_map

    alpha = (corpus.root / "1" / "alpha.md").read_text(encoding="utf-8")
    assert alpha == (
        '---\nname: "alpha"\ndescription: "Alpha description"\n---\n\n# Alpha\n\nUse alpha.\n'
    )
    beta = (corpus.root / "2" / "beta.md").read_text(encoding="utf-8")
    assert 'name: "beta"' in beta
    assert 'description: ["first line","second line"]' in beta
    assert "Display Beta" not in beta
    assert "source:" not in alpha

    visible_files = tuple(
        sorted(path.relative_to(corpus.root).as_posix() for path in corpus.root.rglob("*"))
    )
    assert visible_files == (
        "1",
        "1/alpha.md",
        "1/gamma.md",
        "2",
        "2/beta.md",
    )
    assert all(
        not (path.stat().st_mode & stat.S_IWUSR) for path in (corpus.root, *corpus.root.rglob("*"))
    )
    assert corpus.verify() == manifest


def test_materialization_is_independent_of_record_order(tmp_path: Path) -> None:
    from skillfabric_experiments.skillrouter.skillsvote_corpus import materialize_skillsvote_corpus

    records = _records()
    identities = _identity_map(tuple(record.skill_id for record in records))
    kwargs = {
        "identity_map": identities,
        "data_snapshot_sha256": "6" * 64,
        "hard_skills_sha256": "7" * 64,
    }
    first = materialize_skillsvote_corpus(
        records=iter(records),
        workspace=tmp_path / "first",
        manifest_path=tmp_path / "first.json",
        **kwargs,
    )
    second = materialize_skillsvote_corpus(
        records=iter(reversed(records)),
        workspace=tmp_path / "second",
        manifest_path=tmp_path / "second.json",
        **kwargs,
    )

    assert first.to_dict() == second.to_dict()


def test_resolver_normalizes_paths_dedupes_and_preserves_unresolved_slots(
    tmp_path: Path,
) -> None:
    from skillfabric_experiments.skillrouter.skillsvote_corpus import SkillsVoteCorpus

    identities, workspace, manifest_path, _manifest = _materialize(tmp_path)
    corpus = SkillsVoteCorpus.load(
        workspace=workspace,
        manifest_path=manifest_path,
        identity_map=identities,
    )

    resolved = corpus.resolve(
        [
            str(corpus.root / "1" / "alpha.md"),
            "./1/alpha.md",
            "999/missing.md",
            "2/beta",
        ],
        budget=3,
    )

    assert resolved.native_items == ("1/alpha.md", "999/missing.md", "2/beta.md")
    assert resolved.canonical_ids == (
        identities.resolve_graph("alpha/alpha"),
        identities.resolve_graph("zeta/beta"),
    )
    assert resolved.invalid_items == ("999/missing.md",)


def test_resolver_rejects_paths_outside_the_candidate_root(tmp_path: Path) -> None:
    from skillfabric_experiments.skillrouter.skillsvote_corpus import SkillsVoteCorpus

    identities, workspace, manifest_path, _manifest = _materialize(tmp_path)
    corpus = SkillsVoteCorpus.load(
        workspace=workspace,
        manifest_path=manifest_path,
        identity_map=identities,
    )

    resolved = corpus.resolve(["../prefix-map.json", "/tmp/not-a-skill.md"], budget=5)

    assert resolved.canonical_ids == ()
    assert resolved.invalid_items == ("../prefix-map.json", "/tmp/not-a-skill.md")


def test_verify_detects_tree_and_prefix_map_mutation(tmp_path: Path) -> None:
    from skillfabric_experiments.skillrouter.skillsvote_corpus import SkillsVoteCorpus

    identities, workspace, manifest_path, _manifest = _materialize(tmp_path)
    corpus = SkillsVoteCorpus.load(
        workspace=workspace,
        manifest_path=manifest_path,
        identity_map=identities,
    )
    alpha = corpus.root / "1" / "alpha.md"
    alpha.chmod(0o644)
    alpha.write_text("mutated\n", encoding="utf-8")

    with pytest.raises(ValueError, match="tree digest"):
        corpus.verify()

    identities, workspace, manifest_path, _manifest = _materialize(tmp_path / "other")
    corpus = SkillsVoteCorpus.load(
        workspace=workspace,
        manifest_path=manifest_path,
        identity_map=identities,
    )
    prefix_map = workspace / "prefix-map.json"
    prefix_map.chmod(0o644)
    prefix_map.write_text('{"alpha":"9","zeta":"2"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="prefix map digest"):
        corpus.verify()


def test_manifest_contains_only_relative_layout_and_public_digests(tmp_path: Path) -> None:
    _identities, _workspace, manifest_path, _manifest = _materialize(tmp_path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    serialized = json.dumps(payload, sort_keys=True)

    assert payload["corpus_subdirectory"] == "skills"
    assert payload["prefix_map_file"] == "prefix-map.json"
    assert str(tmp_path) not in serialized
    assert "gt_skill_ids" not in serialized
    assert "relevance" not in serialized
    assert '"source":' not in serialized

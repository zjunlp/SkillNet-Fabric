from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import skillfabric_experiments.graph_build.corpus as corpus_module
from skillfabric_experiments.graph_build.corpus import prepare_corpora, validate_prepared_corpus
from skillfabric_experiments.graph_build.models import GraphDefinition, GraphKind


def _definitions() -> dict[GraphKind, GraphDefinition]:
    return {
        GraphKind.G_SR: GraphDefinition(
            graph=GraphKind.G_SR,
            corpus_id="skillrouter-hard@locked",
            included_layers=("registry-base", "skillrouter-gold"),
            excluded_layers=("skillsbench-v1.1-gold",),
            skill_count=3,
        ),
        GraphKind.G_SB: GraphDefinition(
            graph=GraphKind.G_SB,
            corpus_id="skillsbench@1.1",
            included_layers=("registry-base", "skillsbench-v1.1-gold"),
            excluded_layers=("skillrouter-gold",),
            skill_count=3,
        ),
    }


def _rows(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_prepare_corpora_builds_exact_independent_dual_manifests(
    miniature_corpus: Path, tmp_path: Path
) -> None:
    output = tmp_path / "manifests"

    prepared = prepare_corpora(
        miniature_corpus,
        output,
        definitions=_definitions(),
    )

    assert set(prepared) == {GraphKind.G_SR, GraphKind.G_SB}
    gsr = json.loads((output / "G_SR" / "corpus.json").read_text(encoding="utf-8"))
    gsb = json.loads((output / "G_SB" / "corpus.json").read_text(encoding="utf-8"))
    assert gsr["skill_count"] == gsb["skill_count"] == 3
    assert gsr["included_layers"] == ["registry-base", "skillrouter-gold"]
    assert gsb["included_layers"] == ["registry-base", "skillsbench-v1.1-gold"]
    assert gsr["nodes"]["path"] == gsb["nodes"]["path"] == "nodes.jsonl"

    gsr_ids = {row["id"] for row in _rows(output / "G_SR" / "nodes.jsonl")}
    gsb_ids = {row["id"] for row in _rows(output / "G_SB" / "nodes.jsonl")}
    assert "skill:legacy-gold-3333333333333333" in gsr_ids
    assert "skill:legacy-gold-3333333333333333" not in gsb_ids
    assert "skill:current-gold-4444444444444444" in gsb_ids
    assert "skill:current-gold-4444444444444444" not in gsr_ids

    build_rows = _rows(output / "G_SB" / "build-records.jsonl")
    assert set(build_rows[0]) == {
        "id",
        "name",
        "description",
        "content_hash",
        "layer_id",
        "skill_md_path",
    }
    serialized = json.dumps(build_rows).lower()
    assert "task-" not in serialized
    assert '"source"' not in serialized
    assert '"gt"' not in serialized
    assert "placement" not in serialized


def test_prepare_corpora_refuses_to_overwrite_existing_output(
    miniature_corpus: Path, tmp_path: Path
) -> None:
    output = tmp_path / "manifests"
    prepare_corpora(miniature_corpus, output, definitions=_definitions())

    with pytest.raises(FileExistsError, match="already exists"):
        prepare_corpora(miniature_corpus, output, definitions=_definitions())


def test_prepare_corpora_does_not_publish_before_generated_manifests_validate(
    miniature_corpus: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "manifests"

    def reject(*_args: object, **_kwargs: object) -> object:
        raise ValueError("generated corpus rejected")

    monkeypatch.setattr(corpus_module, "validate_prepared_corpus", reject)

    with pytest.raises(ValueError, match="generated corpus rejected"):
        prepare_corpora(miniature_corpus, output, definitions=_definitions())

    assert not output.exists()


def test_validate_prepared_corpus_rejects_source_index_metadata_drift(
    miniature_corpus: Path, tmp_path: Path
) -> None:
    output = tmp_path / "manifests"
    prepare_corpora(miniature_corpus, output, definitions=_definitions())
    layer = miniature_corpus / "skill_library"
    index = layer / "index.jsonl"
    rows = [json.loads(line) for line in index.read_text(encoding="utf-8").splitlines()]
    rows[0]["name"] = "renamed-after-prepare"
    index.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    manifest_path = layer / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["index"]["bytes"] = index.stat().st_size
    manifest["index"]["sha256"] = "sha256:" + hashlib.sha256(index.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="source layer"):
        validate_prepared_corpus(
            miniature_corpus,
            output / "G_SR",
            definition=_definitions()[GraphKind.G_SR],
        )


def test_validate_prepared_corpus_ignores_source_manifest_provenance_drift(
    miniature_corpus: Path, tmp_path: Path
) -> None:
    output = tmp_path / "manifests"
    prepare_corpora(miniature_corpus, output, definitions=_definitions())
    manifest_path = miniature_corpus / "skill_library" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["provenance"] = {"upstream_commit": "a" * 40}
    manifest_path.write_text(json.dumps(manifest) + "\n", encoding="utf-8")

    prepared = validate_prepared_corpus(
        miniature_corpus,
        output / "G_SR",
        definition=_definitions()[GraphKind.G_SR],
    )

    assert prepared.graph is GraphKind.G_SR


def test_validate_prepared_corpus_detects_skill_byte_drift(
    miniature_corpus: Path, tmp_path: Path
) -> None:
    output = tmp_path / "manifests"
    prepare_corpora(miniature_corpus, output, definitions=_definitions())
    changed = (
        miniature_corpus / "skill_library" / "skills" / "base-alpha-1111111111111111" / "SKILL.md"
    )
    changed.write_text("changed\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"byte count|digest"):
        validate_prepared_corpus(
            miniature_corpus,
            output / "G_SR",
            definition=_definitions()[GraphKind.G_SR],
        )


def test_prepare_corpora_rejects_duplicate_canonical_id(
    miniature_corpus: Path, tmp_path: Path
) -> None:
    packages_path = miniature_corpus / "skillsbench/gold" / "packages.jsonl"
    package = json.loads(packages_path.read_text(encoding="utf-8"))
    package["canonical_id"] = "skill:base-alpha-1111111111111111"
    packages_path.write_text(json.dumps(package) + "\n", encoding="utf-8")
    placements_path = miniature_corpus / "skillsbench/gold" / "placements.jsonl"
    placement = json.loads(placements_path.read_text(encoding="utf-8"))
    placement["canonical_id"] = "skill:base-alpha-1111111111111111"
    placements_path.write_text(json.dumps(placement) + "\n", encoding="utf-8")
    manifest_path = miniature_corpus / "skillsbench/gold" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for descriptor in manifest["files"]:
        if descriptor["path"] in {"packages.jsonl", "placements.jsonl"}:
            import hashlib

            target = packages_path if descriptor["path"] == "packages.jsonl" else placements_path
            descriptor["bytes"] = target.stat().st_size
            descriptor["sha256"] = "sha256:" + hashlib.sha256(target.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate canonical Skill ID"):
        prepare_corpora(miniature_corpus, tmp_path / "manifests", definitions=_definitions())

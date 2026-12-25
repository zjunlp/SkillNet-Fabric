from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from skillfabric_experiments.graph_build.corpus import prepare_corpora
from skillfabric_experiments.graph_build.loader import load_skill_nodes
from skillfabric_experiments.graph_build.models import GraphDefinition, GraphKind


def _definition() -> GraphDefinition:
    return GraphDefinition(
        graph=GraphKind.G_SR,
        corpus_id="skillrouter-hard@locked",
        included_layers=("registry-base", "skillrouter-gold"),
        excluded_layers=("skillsbench-v1.1-gold",),
        skill_count=3,
    )


def test_loader_preserves_exact_skill_text_and_hides_private_metadata(
    miniature_corpus: Path, tmp_path: Path
) -> None:
    manifest_root = tmp_path / "manifests"
    prepare_corpora(
        miniature_corpus,
        manifest_root,
        definitions={GraphKind.G_SR: _definition()},
    )

    nodes = load_skill_nodes(
        miniature_corpus,
        manifest_root / "G_SR",
        definition=_definition(),
    )

    by_id = {node.id: node for node in nodes}
    plain = by_id["skill:base-alpha-1111111111111111"]
    assert plain.raw_text == "plain body without frontmatter\n"
    assert plain.name == "base-alpha"
    assert plain.description == "Shared public capability"
    assert plain.content_hash == hashlib.sha256(plain.raw_text.encode("utf-8")).hexdigest()
    serialized = json.dumps([node.to_dict(include_raw_text=True) for node in nodes]).lower()
    assert '"source"' not in serialized
    assert "placement" not in serialized
    assert "task-" not in serialized


def test_loader_rejects_symlinked_skill_file(miniature_corpus: Path, tmp_path: Path) -> None:
    manifest_root = tmp_path / "manifests"
    prepare_corpora(
        miniature_corpus,
        manifest_root,
        definitions={GraphKind.G_SR: _definition()},
    )
    path = (
        miniature_corpus / "skill_library" / "skills" / "base-alpha-1111111111111111" / "SKILL.md"
    )
    content = path.read_bytes()
    target = tmp_path / "target.md"
    target.write_bytes(content)
    path.unlink()
    path.symlink_to(target)

    with pytest.raises(ValueError, match="symlink"):
        load_skill_nodes(
            miniature_corpus,
            manifest_root / "G_SR",
            definition=_definition(),
        )


def test_loader_rejects_unexpected_build_record_field(
    miniature_corpus: Path, tmp_path: Path
) -> None:
    manifest_root = tmp_path / "manifests"
    prepare_corpora(
        miniature_corpus,
        manifest_root,
        definitions={GraphKind.G_SR: _definition()},
    )
    records = manifest_root / "G_SR" / "build-records.jsonl"
    rows = [json.loads(line) for line in records.read_text(encoding="utf-8").splitlines()]
    rows[0]["source"] = "gt"
    records.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )
    provenance_path = manifest_root / "G_SR" / "provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    provenance["build_records"]["sha256"] = (
        "sha256:" + hashlib.sha256(records.read_bytes()).hexdigest()
    )
    provenance_path.write_text(json.dumps(provenance) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="canonical fields"):
        load_skill_nodes(
            miniature_corpus,
            manifest_root / "G_SR",
            definition=_definition(),
        )


def test_loader_preserves_crlf_bytes_in_raw_text(miniature_corpus: Path, tmp_path: Path) -> None:
    layer = miniature_corpus / "skill_library"
    skill = layer / "skills" / "base-alpha-1111111111111111" / "SKILL.md"
    body = b"first line\r\nsecond line\r\n"
    skill.write_bytes(body)
    index = layer / "index.jsonl"
    rows = [json.loads(line) for line in index.read_text(encoding="utf-8").splitlines()]
    rows[0]["body_bytes"] = len(body)
    rows[0]["body_sha256"] = "sha256:" + hashlib.sha256(body).hexdigest()
    index.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    manifest_path = layer / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["index"]["bytes"] = index.stat().st_size
    manifest["index"]["sha256"] = "sha256:" + hashlib.sha256(index.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest) + "\n", encoding="utf-8")

    manifests = tmp_path / "manifests"
    prepare_corpora(
        miniature_corpus,
        manifests,
        definitions={GraphKind.G_SR: _definition()},
    )
    nodes = load_skill_nodes(
        miniature_corpus,
        manifests / "G_SR",
        definition=_definition(),
    )

    assert {node.id: node.raw_text for node in nodes}[
        "skill:base-alpha-1111111111111111"
    ] == body.decode("utf-8")

"""Load prepared experiment records into clean SkillFabric nodes."""

from __future__ import annotations

import hashlib
from pathlib import Path

from skillfabric.registry.models import SkillNode

from skillfabric_experiments.core.artifacts import iter_jsonl
from skillfabric_experiments.graph_build.corpus import validate_prepared_corpus
from skillfabric_experiments.graph_build.models import BuildRecord, GraphDefinition


def load_skill_nodes(
    corpus_root: str | Path,
    manifest_root: str | Path,
    *,
    definition: GraphDefinition,
) -> list[SkillNode]:
    """Return graph-visible nodes without source role or benchmark placement metadata."""

    prepared = validate_prepared_corpus(
        corpus_root,
        manifest_root,
        definition=definition,
    )
    source_root = Path(corpus_root).resolve()
    records_path = prepared.root / "build-records.jsonl"
    result: list[SkillNode] = []
    for payload in iter_jsonl(records_path, label="build records"):
        record = BuildRecord.from_dict(payload)
        path = _verified_path(source_root, record)
        try:
            raw_bytes = path.read_bytes()
            raw_text = raw_bytes.decode("utf-8")
        except UnicodeError as exc:
            raise ValueError(f"Skill is not valid UTF-8: {record.id}") from exc
        if "sha256:" + hashlib.sha256(raw_bytes).hexdigest() != record.content_hash:
            raise ValueError(f"Skill digest mismatch: {record.id}")
        result.append(
            SkillNode(
                id=record.id,
                type="skill",
                name=record.name,
                description=record.description,
                content_hash=record.content_hash.removeprefix("sha256:"),
                raw_text=raw_text,
            )
        )
    if tuple((node.id, node.content_hash) for node in result) != prepared.nodes:
        raise ValueError("loaded Skill nodes differ from the prepared corpus closure")
    return result


def _verified_path(root: Path, record: BuildRecord) -> Path:
    current = root
    for part in Path(record.skill_md_path).parts:
        current /= part
        if current.is_symlink():
            raise ValueError(f"Skill path may not contain a symlink: {record.id}")
    try:
        current.resolve().relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Skill path escapes corpus root: {record.id}") from exc
    if not current.is_file():
        raise FileNotFoundError(f"Skill file is missing: {record.id}")
    return current


__all__ = ["load_skill_nodes"]

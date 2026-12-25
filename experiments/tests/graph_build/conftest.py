from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from skillfabric_experiments.graph_build.corpus import SOURCE_LAYERS


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def file_digest(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def package_digest(files: dict[str, bytes]) -> str:
    digest = hashlib.sha256()
    for relative, content in sorted(files.items()):
        relative_bytes = relative.encode("utf-8")
        content_digest = hashlib.sha256(content).digest()
        digest.update(relative_bytes)
        digest.update(b"\0")
        digest.update(content_digest)
    return "sha256:" + digest.hexdigest()


def write_index_layer(
    root: Path,
    layer_id: str,
    skills: list[tuple[str, str, str, str]],
    *,
    source: str,
) -> None:
    layer_root = root / SOURCE_LAYERS[layer_id]
    rows: list[dict[str, object]] = []
    for line, (skill_id, name, description, body) in enumerate(skills, start=1):
        folder = skill_id.removeprefix("skill:")
        skill_path = layer_root / "skills" / folder / "SKILL.md"
        skill_path.parent.mkdir(parents=True, exist_ok=True)
        skill_path.write_text(body, encoding="utf-8")
        rows.append(
            {
                "body_bytes": len(body.encode("utf-8")),
                "body_sha256": file_digest(skill_path),
                "canonical_id": skill_id,
                "description": description,
                "folder_name": folder,
                "name": name,
                "name_repair": None,
                "skill_path": f"skills/{folder}/SKILL.md",
                "source": source,
                "source_line": line,
                "source_name": name,
                "source_shard": "fixture.jsonl.gz",
                "source_skill_id": f"{source}/{name}",
            }
        )
    index = layer_root / "index.jsonl"
    write_jsonl(index, rows)
    write_json(
        layer_root / "manifest.json",
        {
            "schema_version": 1,
            "layer_id": layer_id,
            "index": {
                "bytes": index.stat().st_size,
                "path": "index.jsonl",
                "records": len(rows),
                "sha256": file_digest(index),
            },
        },
    )


def write_package_layer(
    root: Path,
    skills: list[tuple[str, str, str, str]],
) -> None:
    layer_id = "skillsbench-v1.1-gold"
    layer_root = root / SOURCE_LAYERS[layer_id]
    packages: list[dict[str, object]] = []
    placements: list[dict[str, object]] = []
    for index, (skill_id, name, description, body) in enumerate(skills, start=1):
        folder = skill_id.removeprefix("skill:")
        package_root = layer_root / "skills" / folder
        skill_path = package_root / "SKILL.md"
        skill_path.parent.mkdir(parents=True, exist_ok=True)
        skill_path.write_text(body, encoding="utf-8")
        files = {"SKILL.md": body.encode("utf-8")}
        packages.append(
            {
                "bytes": len(body.encode("utf-8")),
                "canonical_id": skill_id,
                "description": description,
                "file_count": 1,
                "folder_name": folder,
                "name": name,
                "name_repair": None,
                "package_path": f"skills/{folder}",
                "package_sha256": package_digest(files),
                "placement_count": 1,
                "skill_md_sha256": file_digest(skill_path),
                "skill_path": f"skills/{folder}/SKILL.md",
                "source_folder_names": [name],
                "source_name": name,
                "source_paths": [f"vendor/tasks/task-{index}/environment/skills/{name}"],
            }
        )
        placements.append(
            {
                "bytes": len(body.encode("utf-8")),
                "canonical_id": skill_id,
                "file_count": 1,
                "folder_name": folder,
                "package_path": f"skills/{folder}",
                "package_sha256": package_digest(files),
                "skill_md_sha256": file_digest(skill_path),
                "skill_path": f"skills/{folder}/SKILL.md",
                "source_folder_name": name,
                "source_path": f"vendor/tasks/task-{index}/environment/skills/{name}",
                "task_id": f"task-{index}",
            }
        )
    packages_path = layer_root / "packages.jsonl"
    placements_path = layer_root / "placements.jsonl"
    write_jsonl(packages_path, packages)
    write_jsonl(placements_path, placements)
    write_json(
        layer_root / "manifest.json",
        {
            "schema_version": 1,
            "layer_id": layer_id,
            "dataset": "skillsbench@1.1",
            "files": [
                {
                    "bytes": placements_path.stat().st_size,
                    "path": "placements.jsonl",
                    "records": len(placements),
                    "sha256": file_digest(placements_path),
                },
                {
                    "bytes": packages_path.stat().st_size,
                    "path": "packages.jsonl",
                    "records": len(packages),
                    "sha256": file_digest(packages_path),
                },
            ],
        },
    )


@pytest.fixture
def miniature_corpus(tmp_path: Path) -> Path:
    root = tmp_path / "SkillCorpus"
    write_index_layer(
        root,
        "registry-base",
        [
            (
                "skill:base-alpha-1111111111111111",
                "base-alpha",
                "Shared public capability",
                "plain body without frontmatter\n",
            ),
            (
                "skill:base-beta-2222222222222222",
                "base-beta",
                "Second public capability",
                "---\nname: base-beta\ndescription: Second public capability\n---\nBody\n",
            ),
        ],
        source="pool",
    )
    write_index_layer(
        root,
        "skillrouter-gold",
        [
            (
                "skill:legacy-gold-3333333333333333",
                "legacy-gold",
                "Legacy capability",
                "legacy body\n",
            )
        ],
        source="gt",
    )
    write_package_layer(
        root,
        [
            (
                "skill:current-gold-4444444444444444",
                "current-gold",
                "Current capability",
                "---\nname: current-gold\ndescription: Current capability\n---\nCurrent body\n",
            )
        ],
    )
    return root

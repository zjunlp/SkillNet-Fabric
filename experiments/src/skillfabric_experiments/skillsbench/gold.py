"""Validated SkillsBench gold mapping and formal package-store production."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any

from skillfabric_experiments.core.artifacts import file_sha256, is_sha256_digest
from skillfabric_experiments.core.corpus_schema import (
    PACKAGE_RECORD_FIELDS,
    PLACEMENT_RECORD_FIELDS,
)
from skillfabric_experiments.paths import DATA_ROOT
from skillfabric_experiments.skillsbench.config import (
    BENCHMARK_TAG,
    DATASET_ID,
    TASK_SNAPSHOT_COMMIT,
)
from skillfabric_experiments.skillsbench.identity import (
    canonical_runtime_folder,
    validate_canonical_id,
)
from skillfabric_experiments.skillsbench.packages import (
    load_package_catalog,
    package_tree_sha256,
    resolve_packages,
)

DEFAULT_GOLD_LAYER_ROOT = DATA_ROOT / "skillsbench" / "gold"
GOLD_LAYER_ID = "skillsbench-v1.1-gold"
GOLD_REPOSITORY = "benchflow-ai/skillsbench"
_LOCAL_SOURCE_PREFIX = PurePosixPath("Experiment/Data/SkillsBench/bench")


@dataclass(frozen=True, slots=True)
class GoldPackage:
    """One unique complete package in the frozen SkillsBench gold layer."""

    canonical_id: str
    name: str
    folder_name: str
    package_path: str
    skill_path: str
    skill_md_sha256: str
    package_sha256: str
    tree_sha256: str
    file_count: int
    byte_count: int
    placement_count: int
    source_folder_names: tuple[str, ...]
    source_paths: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class GoldLayer:
    """Fully verified deterministic task mapping and package metadata."""

    root: Path
    packages: tuple[GoldPackage, ...]
    task_to_canonical_ids: Mapping[str, tuple[str, ...]]
    skill_md_sha256: Mapping[str, str]
    manifest_sha256: str
    packages_sha256: str
    placements_sha256: str
    placement_count: int
    repository: str
    commit: str

    @property
    def task_count(self) -> int:
        return len(self.task_to_canonical_ids)

    @property
    def package_count(self) -> int:
        return len(self.packages)

    @property
    def metadata(self) -> dict[str, str]:
        return {
            "dataset": DATASET_ID,
            "gold_layer_id": GOLD_LAYER_ID,
            "gold_layer_manifest_sha256": self.manifest_sha256,
            "gold_packages_sha256": self.packages_sha256,
            "gold_placements_sha256": self.placements_sha256,
            "repository": self.repository,
            "commit": self.commit,
            "query_source": "task.md",
            "selection": "official-task-gold-packages",
        }


def load_gold_layer(
    layer_root: str | Path = DEFAULT_GOLD_LAYER_ROOT,
    *,
    expected_task_ids: Sequence[str],
) -> GoldLayer:
    """Load and verify the complete official gold layer and task mapping."""

    task_ids = _expected_task_ids(expected_task_ids)
    root = _required_directory(layer_root, "gold layer")
    manifest_path = _required_file(root / "manifest.json", "gold layer manifest")
    packages_path = _required_file(root / "packages.jsonl", "gold package index")
    placements_path = _required_file(root / "placements.jsonl", "gold placements")
    manifest = _read_json_object(manifest_path, "gold layer manifest")
    packages_payload = _read_jsonl(packages_path, "gold package index")
    placements_payload = _read_jsonl(placements_path, "gold placements")
    manifest_sha256 = file_sha256(manifest_path)
    packages_sha256 = file_sha256(packages_path)
    placements_sha256 = file_sha256(placements_path)
    repository, commit = _validate_manifest(
        manifest,
        packages_path=packages_path,
        placements_path=placements_path,
        package_records=len(packages_payload),
        placement_records=len(placements_payload),
        packages_sha256=packages_sha256,
        placements_sha256=placements_sha256,
    )

    packages = tuple(_parse_package(root, payload) for payload in packages_payload)
    packages_by_id = {package.canonical_id: package for package in packages}
    if len(packages_by_id) != len(packages):
        raise ValueError("gold package index contains duplicate canonical IDs")
    if len({package.folder_name for package in packages}) != len(packages):
        raise ValueError("gold package index contains duplicate canonical folders")

    mapping: dict[str, list[str]] = {task_id: [] for task_id in task_ids}
    placement_sources: dict[str, list[str]] = defaultdict(list)
    placement_folders: dict[str, set[str]] = defaultdict(set)
    seen_placements: set[tuple[str, str, str]] = set()
    for payload in placements_payload:
        task_id, canonical_id, source_path, source_folder = _validate_placement(
            payload,
            packages_by_id=packages_by_id,
            expected_task_ids=set(task_ids),
        )
        identity = (task_id, source_path, canonical_id)
        if identity in seen_placements:
            raise ValueError(f"duplicate gold placement: {task_id} / {source_path}")
        seen_placements.add(identity)
        mapping[task_id].append(canonical_id)
        placement_sources[canonical_id].append(source_path)
        placement_folders[canonical_id].add(source_folder)

    for task_id, canonical_ids in mapping.items():
        if not canonical_ids:
            raise ValueError(f"gold mapping is missing task: {task_id}")
        if len(canonical_ids) > 10:
            raise ValueError(f"gold mapping exceeds 10 Skills for task: {task_id}")
        if len(canonical_ids) != len(set(canonical_ids)):
            raise ValueError(f"gold mapping contains duplicate packages for task: {task_id}")
    for package in packages:
        if tuple(sorted(placement_sources[package.canonical_id])) != package.source_paths:
            raise ValueError(f"gold package source placements differ: {package.canonical_id}")
        if tuple(sorted(placement_folders[package.canonical_id])) != package.source_folder_names:
            raise ValueError(f"gold package source folders differ: {package.canonical_id}")
        if len(placement_sources[package.canonical_id]) != package.placement_count:
            raise ValueError(f"gold package placement count differs: {package.canonical_id}")

    statistics = manifest.get("statistics")
    expected_statistics = {
        "tasks": len(mapping),
        "placements": len(placements_payload),
        "unique_packages": len(packages),
        "materialized_packages": len(packages),
        "unique_folder_names": len({package.folder_name for package in packages}),
        "unique_skill_md": len({package.skill_md_sha256 for package in packages}),
        "package_files": sum(package.file_count for package in packages),
    }
    if not isinstance(statistics, dict) or any(
        statistics.get(key) != value for key, value in expected_statistics.items()
    ):
        raise ValueError("gold layer statistics differ from packages and placements")

    frozen_mapping = MappingProxyType({task_id: tuple(mapping[task_id]) for task_id in task_ids})
    skill_digests = MappingProxyType(
        {package.canonical_id: package.skill_md_sha256 for package in packages}
    )
    return GoldLayer(
        root=root,
        packages=packages,
        task_to_canonical_ids=frozen_mapping,
        skill_md_sha256=skill_digests,
        manifest_sha256=manifest_sha256,
        packages_sha256=packages_sha256,
        placements_sha256=placements_sha256,
        placement_count=len(placements_payload),
        repository=repository,
        commit=commit,
    )


def prepare_gold_package_store(
    gold: GoldLayer,
    *,
    release_root: str | Path,
    output_root: str | Path,
) -> dict[str, int | str]:
    """Copy verified official folders and atomically publish a formal package catalog."""

    if not isinstance(gold, GoldLayer):
        raise TypeError("gold must be a GoldLayer")
    release = _required_directory(release_root, "SkillsBench release")
    output = Path(output_root).expanduser()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"gold package store already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    parent = output.parent.resolve()
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=parent))
    try:
        staging.chmod(0o755)
        skills_root = staging / "skills"
        skills_root.mkdir()
        skills_root.chmod(0o755)
        catalog_records: list[dict[str, str]] = []
        for package in sorted(gold.packages, key=lambda item: item.canonical_id):
            source_paths = tuple(
                _verified_official_source(
                    release,
                    source_path,
                    package=package,
                )
                for source_path in package.source_paths
            )
            source = min(source_paths, key=lambda path: path.as_posix())
            destination = skills_root / package.folder_name
            shutil.copytree(source, destination, copy_function=shutil.copy2)
            content_digest, file_count, byte_count = _content_package_digest(destination)
            if (
                content_digest != package.package_sha256
                or file_count != package.file_count
                or byte_count != package.byte_count
                or file_sha256(destination / "SKILL.md") != package.skill_md_sha256
                or package_tree_sha256(destination) != package.tree_sha256
            ):
                raise ValueError(f"copied gold package differs: {package.canonical_id}")
            catalog_records.append(
                {
                    "canonical_id": package.canonical_id,
                    "name": package.name,
                    "folder_name": package.folder_name,
                    "repository": gold.repository,
                    "commit": gold.commit,
                    "source_path": _upstream_source_path(package.source_paths[0]),
                    "relative_local_path": f"skills/{package.folder_name}",
                    "skill_md_sha256": package.skill_md_sha256,
                    "tree_sha256": package.tree_sha256,
                }
            )
        catalog_path = staging / "catalog.jsonl"
        catalog_path.write_text(
            "".join(
                json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
                for record in catalog_records
            ),
            encoding="utf-8",
            newline="\n",
        )
        catalog_path.chmod(0o644)
        catalog = load_package_catalog(staging)
        resolved = resolve_packages(
            catalog,
            tuple(gold.skill_md_sha256),
            gold.skill_md_sha256,
        )
        if len(resolved) != gold.package_count:
            raise ValueError("formal gold catalog does not resolve every package")
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"gold package store already exists: {output}")
        staging.rename(output)
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    return {
        "catalog_path": str((output / "catalog.jsonl").resolve()),
        "package_count": gold.package_count,
        "placement_count": gold.placement_count,
        "task_count": gold.task_count,
    }


def _parse_package(root: Path, payload: Any) -> GoldPackage:
    if not isinstance(payload, dict) or set(payload) != PACKAGE_RECORD_FIELDS:
        raise ValueError("gold package record must use the exact schema")
    canonical_id = validate_canonical_id(payload["canonical_id"], label="gold canonical ID")
    folder_name = canonical_runtime_folder(canonical_id, label="gold canonical ID")
    if payload["folder_name"] != folder_name:
        raise ValueError(f"gold package folder differs: {canonical_id}")
    name = folder_name.rpartition("-")[0]
    if payload["name"] != name:
        raise ValueError(f"gold package name differs: {canonical_id}")
    package_path = f"skills/{folder_name}"
    skill_path = f"{package_path}/SKILL.md"
    if payload["package_path"] != package_path or payload["skill_path"] != skill_path:
        raise ValueError(f"gold package path differs: {canonical_id}")
    package_sha256 = _digest(payload["package_sha256"], "gold package digest")
    skill_md_sha256 = _digest(payload["skill_md_sha256"], "gold SKILL.md digest")
    file_count = _positive_int(payload["file_count"], "gold package file_count")
    byte_count = _positive_int(payload["bytes"], "gold package bytes")
    placement_count = _positive_int(payload["placement_count"], "gold placement_count")
    source_paths = _unique_string_tuple(payload["source_paths"], "gold source_paths")
    source_folders = _unique_string_tuple(
        payload["source_folder_names"],
        "gold source_folder_names",
    )
    package_root = _required_directory(root / PurePosixPath(package_path), "gold package")
    content_digest, actual_files, actual_bytes = _content_package_digest(package_root)
    if (
        content_digest != package_sha256
        or actual_files != file_count
        or actual_bytes != byte_count
        or file_sha256(package_root / "SKILL.md") != skill_md_sha256
    ):
        raise ValueError(f"gold package content differs: {canonical_id}")
    return GoldPackage(
        canonical_id=canonical_id,
        name=name,
        folder_name=folder_name,
        package_path=package_path,
        skill_path=skill_path,
        skill_md_sha256=skill_md_sha256,
        package_sha256=package_sha256,
        tree_sha256=package_tree_sha256(package_root),
        file_count=file_count,
        byte_count=byte_count,
        placement_count=placement_count,
        source_folder_names=source_folders,
        source_paths=source_paths,
    )


def _validate_placement(
    payload: Any,
    *,
    packages_by_id: Mapping[str, GoldPackage],
    expected_task_ids: set[str],
) -> tuple[str, str, str, str]:
    if not isinstance(payload, dict) or set(payload) != PLACEMENT_RECORD_FIELDS:
        raise ValueError("gold placement record must use the exact schema")
    task_id = _text(payload["task_id"], "gold placement task_id")
    if task_id not in expected_task_ids:
        raise ValueError(f"unexpected gold placement task: {task_id}")
    canonical_id = validate_canonical_id(
        payload["canonical_id"],
        label="gold placement canonical ID",
    )
    package = packages_by_id.get(canonical_id)
    if package is None:
        raise ValueError(f"gold placement references an unknown package: {canonical_id}")
    expected = {
        "bytes": package.byte_count,
        "file_count": package.file_count,
        "folder_name": package.folder_name,
        "package_path": package.package_path,
        "package_sha256": package.package_sha256,
        "skill_md_sha256": package.skill_md_sha256,
        "skill_path": package.skill_path,
    }
    if any(payload[key] != value for key, value in expected.items()):
        raise ValueError(f"gold placement differs from package: {task_id} / {canonical_id}")
    source_path = _text(payload["source_path"], "gold placement source_path")
    source_folder = _text(payload["source_folder_name"], "gold placement source folder")
    _validate_source_path(source_path, task_id=task_id, source_folder=source_folder)
    return task_id, canonical_id, source_path, source_folder


def _validate_manifest(
    manifest: Mapping[str, Any],
    *,
    packages_path: Path,
    placements_path: Path,
    package_records: int,
    placement_records: int,
    packages_sha256: str,
    placements_sha256: str,
) -> tuple[str, str]:
    if (
        manifest.get("schema_version") != 1
        or manifest.get("layer_id") != GOLD_LAYER_ID
        or manifest.get("dataset") != DATASET_ID
        or manifest.get("skills_root") != "skills"
        or manifest.get("materialization") != "copied-unique-complete-vendor-packages"
    ):
        raise ValueError("gold layer manifest identity is invalid")
    upstream = manifest.get("upstream")
    if (
        not isinstance(upstream, dict)
        or upstream.get("repository") != GOLD_REPOSITORY
        or upstream.get("commit") != TASK_SNAPSHOT_COMMIT
        or upstream.get("tag") != BENCHMARK_TAG
    ):
        raise ValueError("gold layer upstream provenance is invalid")
    files = manifest.get("files")
    if not isinstance(files, list) or len(files) != 2:
        raise ValueError("gold layer manifest file index is invalid")
    by_name = {
        item.get("path"): item
        for item in files
        if isinstance(item, dict) and isinstance(item.get("path"), str)
    }
    expected = {
        "packages.jsonl": (packages_path, package_records, packages_sha256),
        "placements.jsonl": (placements_path, placement_records, placements_sha256),
    }
    for name, (path, records, digest) in expected.items():
        entry = by_name.get(name)
        if (
            not isinstance(entry, dict)
            or entry.get("records") != records
            or entry.get("bytes") != path.stat().st_size
            or _digest(entry.get("sha256"), f"gold manifest {name} digest") != digest
        ):
            raise ValueError(f"gold layer manifest differs from {name}")
    return GOLD_REPOSITORY, TASK_SNAPSHOT_COMMIT


def _verified_official_source(
    release_root: Path,
    source_path: str,
    *,
    package: GoldPackage,
) -> Path:
    upstream = _upstream_source_path(source_path)
    source = _required_directory(release_root / PurePosixPath(upstream), "official gold package")
    try:
        source.relative_to(release_root)
    except ValueError as exc:
        raise ValueError(f"official gold package escapes release: {source_path}") from exc
    content_digest, file_count, byte_count = _content_package_digest(source)
    if (
        content_digest != package.package_sha256
        or file_count != package.file_count
        or byte_count != package.byte_count
        or file_sha256(source / "SKILL.md") != package.skill_md_sha256
        or package_tree_sha256(source) != package.tree_sha256
    ):
        raise ValueError(f"official gold package differs: {source_path}")
    return source


def _validate_source_path(source_path: str, *, task_id: str, source_folder: str) -> None:
    upstream = PurePosixPath(_upstream_source_path(source_path))
    if upstream.parts != (
        "tasks",
        task_id,
        "environment",
        "skills",
        source_folder,
    ):
        raise ValueError(f"gold source path differs from task placement: {source_path}")


def _upstream_source_path(source_path: str) -> str:
    path = PurePosixPath(_text(source_path, "gold source path"))
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"gold source path is unsafe: {source_path}")
    try:
        return path.relative_to(_LOCAL_SOURCE_PREFIX).as_posix()
    except ValueError as exc:
        raise ValueError(
            f"gold source path is outside the canonical release: {source_path}"
        ) from exc


def _content_package_digest(root: Path) -> tuple[str, int, int]:
    files: list[tuple[str, Path]] = []
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"gold package contains a symlink: {path}")
        if path.is_file():
            files.append((path.relative_to(root).as_posix(), path))
    digest = hashlib.sha256()
    total_bytes = 0
    for relative_path, path in sorted(files):
        content = path.read_bytes()
        digest.update(relative_path.encode("utf-8") + b"\0" + hashlib.sha256(content).digest())
        total_bytes += len(content)
    return f"sha256:{digest.hexdigest()}", len(files), total_bytes


def _read_json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_bytes())
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is not valid JSON: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must be a JSON object: {path}")
    return payload


def _read_jsonl(path: Path, label: str) -> tuple[Any, ...]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
        payload = tuple(json.loads(line) for line in lines if line.strip())
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is not valid JSONL: {path}") from exc
    if not payload:
        raise ValueError(f"{label} is empty: {path}")
    return payload


def _required_directory(value: str | Path, label: str) -> Path:
    path = Path(value).expanduser()
    if path.is_symlink() or not path.is_dir():
        raise FileNotFoundError(f"{label} is missing or invalid: {path}")
    return path.resolve()


def _required_file(path: Path, label: str) -> Path:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"{label} is missing or invalid: {path}")
    return path


def _expected_task_ids(values: Sequence[str]) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError("expected_task_ids must be a sequence")
    task_ids = tuple(_text(value, "expected task ID") for value in values)
    if not task_ids or len(task_ids) != len(set(task_ids)):
        raise ValueError("expected_task_ids must be non-empty and unique")
    return task_ids


def _unique_string_tuple(value: Any, label: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be a list")
    items = tuple(_text(item, label) for item in value)
    if not items or len(items) != len(set(items)) or items != tuple(sorted(items)):
        raise ValueError(f"{label} must be a non-empty sorted unique string list")
    return items


def _positive_int(value: Any, label: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _digest(value: Any, label: str) -> str:
    text = _text(value, label)
    if not is_sha256_digest(text):
        raise ValueError(f"{label} must be a sha256: digest")
    return text


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{label} must be a non-empty trimmed string")
    return value


__all__ = [
    "DEFAULT_GOLD_LAYER_ROOT",
    "GOLD_LAYER_ID",
    "GOLD_REPOSITORY",
    "GoldLayer",
    "GoldPackage",
    "load_gold_layer",
    "prepare_gold_package_store",
]

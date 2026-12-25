"""Deterministic full-pool Markdown corpus for the SkillsVote baseline."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any

from skillfabric_experiments.paths import CONFIG_ROOT, OUTPUT_ROOT
from skillfabric_experiments.skillrouter.artifacts import atomic_write_json, read_regular_bytes
from skillfabric_experiments.skillrouter.data import (
    HardSkillRecord,
    canonical_json_sha256,
    strict_json_loads,
)
from skillfabric_experiments.skillrouter.identity import IdentityMap

DEFAULT_WORKSPACE = OUTPUT_ROOT / "skillrouter" / "workspaces" / "skillsvote-corpus"
DEFAULT_MANIFEST = CONFIG_ROOT / "skillrouter" / "skillsvote-corpus.json"

_CORPUS_SUBDIRECTORY = "skills"
_PREFIX_MAP_FILE = "prefix-map.json"
_FORMAT = "skillsvote-hard-markdown-v1"
_MANIFEST_FIELDS = {
    "schema_version",
    "status",
    "format",
    "corpus_subdirectory",
    "prefix_map_file",
    "file_count",
    "prefix_count",
    "data_snapshot_sha256",
    "hard_skills_sha256",
    "identity_snapshot_sha256",
    "source_ids_sha256",
    "canonical_ids_sha256",
    "alias_paths_sha256",
    "prefix_map_sha256",
    "tree_sha256",
}
_SHA256_LENGTH = 64


@dataclass(frozen=True, slots=True)
class SkillsVoteCorpusManifest:
    """Small publishable identity for one immutable materialized corpus."""

    schema_version: int
    status: str
    format: str
    corpus_subdirectory: str
    prefix_map_file: str
    file_count: int
    prefix_count: int
    data_snapshot_sha256: str
    hard_skills_sha256: str
    identity_snapshot_sha256: str
    source_ids_sha256: str
    canonical_ids_sha256: str
    alias_paths_sha256: str
    prefix_map_sha256: str
    tree_sha256: str

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("corpus manifest schema_version must be integer 1")
        expected_text = {
            "status": "ready",
            "format": _FORMAT,
            "corpus_subdirectory": _CORPUS_SUBDIRECTORY,
            "prefix_map_file": _PREFIX_MAP_FILE,
        }
        for name, expected in expected_text.items():
            if getattr(self, name) != expected:
                raise ValueError(f"corpus manifest {name} must be {expected!r}")
        for name in ("file_count", "prefix_count"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"corpus manifest {name} must be a positive integer")
        if self.prefix_count > self.file_count:
            raise ValueError("corpus manifest prefix_count cannot exceed file_count")
        for name in (
            "data_snapshot_sha256",
            "hard_skills_sha256",
            "identity_snapshot_sha256",
            "source_ids_sha256",
            "canonical_ids_sha256",
            "alias_paths_sha256",
            "prefix_map_sha256",
            "tree_sha256",
        ):
            _require_sha256(getattr(self, name), name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "status": self.status,
            "format": self.format,
            "corpus_subdirectory": self.corpus_subdirectory,
            "prefix_map_file": self.prefix_map_file,
            "file_count": self.file_count,
            "prefix_count": self.prefix_count,
            "data_snapshot_sha256": self.data_snapshot_sha256,
            "hard_skills_sha256": self.hard_skills_sha256,
            "identity_snapshot_sha256": self.identity_snapshot_sha256,
            "source_ids_sha256": self.source_ids_sha256,
            "canonical_ids_sha256": self.canonical_ids_sha256,
            "alias_paths_sha256": self.alias_paths_sha256,
            "prefix_map_sha256": self.prefix_map_sha256,
            "tree_sha256": self.tree_sha256,
        }

    @classmethod
    def from_dict(cls, payload: Any) -> SkillsVoteCorpusManifest:
        if not isinstance(payload, dict) or set(payload) != _MANIFEST_FIELDS:
            raise ValueError("corpus manifest must use the canonical fields")
        return cls(**payload)  # type: ignore[arg-type]


@dataclass(frozen=True, slots=True)
class SkillsVoteResolution:
    """Normalized native slots and their valid canonical identities."""

    native_items: tuple[str, ...]
    canonical_ids: tuple[str, ...]
    invalid_items: tuple[str, ...]


class SkillsVoteCorpus:
    """Loaded corpus metadata with bounded, label-free path resolution."""

    def __init__(
        self,
        *,
        workspace: Path,
        manifest_path: Path,
        manifest: SkillsVoteCorpusManifest,
        prefix_map: Mapping[str, str],
        identity_map: IdentityMap,
    ) -> None:
        self.workspace = workspace
        self.manifest_path = manifest_path
        self.manifest = manifest
        self.root = workspace / manifest.corpus_subdirectory
        self.prefix_map = MappingProxyType(dict(prefix_map))
        self._reverse_prefix_map = {alias: prefix for prefix, alias in prefix_map.items()}
        self._identity_map = identity_map

    @classmethod
    def load(
        cls,
        *,
        workspace: str | Path = DEFAULT_WORKSPACE,
        manifest_path: str | Path = DEFAULT_MANIFEST,
        identity_map: IdentityMap,
    ) -> SkillsVoteCorpus:
        if not isinstance(identity_map, IdentityMap):
            raise ValueError("identity_map must be an IdentityMap")
        workspace_path = _regular_directory(workspace, "SkillsVote workspace")
        manifest_target = _regular_file(manifest_path, "SkillsVote corpus manifest")
        manifest_payload = strict_json_loads(
            read_regular_bytes(manifest_target, label="SkillsVote corpus manifest").decode("utf-8"),
            label=str(manifest_target),
        )
        manifest = SkillsVoteCorpusManifest.from_dict(manifest_payload)
        if manifest.identity_snapshot_sha256 != identity_map.report.snapshot_sha256:
            raise ValueError("corpus manifest identity snapshot does not match the identity map")
        if manifest.file_count != identity_map.report.hard_pool_ids:
            raise ValueError("corpus manifest file count does not match the identity map")
        root = _regular_directory(
            workspace_path / manifest.corpus_subdirectory,
            "SkillsVote candidate root",
        )
        if root.parent != workspace_path:
            raise ValueError("SkillsVote candidate root must be inside its workspace")
        prefix_path = _regular_file(
            workspace_path / manifest.prefix_map_file,
            "SkillsVote prefix map",
        )
        prefix_content = read_regular_bytes(prefix_path, label="SkillsVote prefix map")
        if hashlib.sha256(prefix_content).hexdigest() != manifest.prefix_map_sha256:
            raise ValueError("SkillsVote prefix map digest does not match the manifest")
        prefix_payload = strict_json_loads(prefix_content.decode("utf-8"), label=str(prefix_path))
        prefix_map = _validate_prefix_map(prefix_payload)
        if len(prefix_map) != manifest.prefix_count:
            raise ValueError("SkillsVote prefix count does not match the manifest")
        return cls(
            workspace=workspace_path,
            manifest_path=manifest_target,
            manifest=manifest,
            prefix_map=prefix_map,
            identity_map=identity_map,
        )

    def resolve(self, skill_paths: Iterable[str], *, budget: int) -> SkillsVoteResolution:
        if isinstance(skill_paths, (str, bytes)):
            raise ValueError("skill_paths must be an iterable of strings")
        if type(budget) is not int or budget < 1:
            raise ValueError("budget must be a positive integer")
        native_items: list[str] = []
        seen: set[str] = set()
        for value in skill_paths:
            if not isinstance(value, str):
                raise ValueError("skill paths must be strings")
            native, _relative = self._normalize_native_path(value)
            if native in seen:
                continue
            seen.add(native)
            native_items.append(native)
            if len(native_items) == budget:
                break

        canonical_ids: list[str] = []
        invalid_items: list[str] = []
        for native in native_items:
            _normalized, relative = self._normalize_native_path(native)
            canonical = self._canonical_for_relative(relative)
            if canonical is None:
                invalid_items.append(native)
            else:
                canonical_ids.append(canonical)
        return SkillsVoteResolution(
            native_items=tuple(native_items),
            canonical_ids=tuple(canonical_ids),
            invalid_items=tuple(invalid_items),
        )

    def verify(self) -> SkillsVoteCorpusManifest:
        prefix_path = self.workspace / self.manifest.prefix_map_file
        prefix_content = read_regular_bytes(prefix_path, label="SkillsVote prefix map")
        if hashlib.sha256(prefix_content).hexdigest() != self.manifest.prefix_map_sha256:
            raise ValueError("SkillsVote prefix map digest does not match the manifest")
        prefix_payload = strict_json_loads(prefix_content.decode("utf-8"), label=str(prefix_path))
        if _validate_prefix_map(prefix_payload) != dict(self.prefix_map):
            raise ValueError("SkillsVote prefix map content changed after loading")

        entries, alias_paths = _tree_records(self.root)
        if canonical_json_sha256(entries) != self.manifest.tree_sha256:
            raise ValueError("SkillsVote tree digest does not match the manifest")
        if len(alias_paths) != self.manifest.file_count:
            raise ValueError("SkillsVote file count does not match the manifest")
        if canonical_json_sha256(alias_paths) != self.manifest.alias_paths_sha256:
            raise ValueError("SkillsVote alias path digest does not match the manifest")

        source_ids: list[str] = []
        canonical_ids: list[str] = []
        for alias_path in alias_paths:
            canonical, source_id = self._identity_for_alias(PurePosixPath(alias_path))
            if canonical is None or source_id is None:
                raise ValueError(f"SkillsVote alias has no canonical identity: {alias_path}")
            source_ids.append(source_id)
            canonical_ids.append(canonical)
        if len(source_ids) != len(set(source_ids)):
            raise ValueError("SkillsVote corpus contains duplicate source identities")
        if set(source_ids) != set(self._identity_map.source_to_graph):
            raise ValueError("SkillsVote corpus does not close over the identity map")
        if canonical_json_sha256(sorted(source_ids)) != self.manifest.source_ids_sha256:
            raise ValueError("SkillsVote source identity digest does not match the manifest")
        if canonical_json_sha256(sorted(canonical_ids)) != self.manifest.canonical_ids_sha256:
            raise ValueError("SkillsVote canonical identity digest does not match the manifest")
        _require_read_only(self.workspace, prefix_path, self.root)
        return self.manifest

    def _normalize_native_path(self, value: str) -> tuple[str, PurePosixPath | None]:
        stripped = value.strip()
        if not stripped or "\\" in stripped:
            return stripped, None
        candidate = Path(stripped)
        if candidate.is_absolute():
            try:
                relative_text = candidate.relative_to(self.root).as_posix()
            except ValueError:
                return stripped, None
        else:
            relative_text = stripped.removeprefix("./")
        relative = PurePosixPath(relative_text)
        if relative.is_absolute() or len(relative.parts) < 2 or ".." in relative.parts:
            return stripped, None
        if relative.suffix != ".md":
            relative = PurePosixPath(f"{relative.as_posix()}.md")
        normalized = relative.as_posix()
        return normalized, relative

    def _canonical_for_relative(self, relative: PurePosixPath | None) -> str | None:
        if relative is None:
            return None
        canonical, _source_id = self._identity_for_alias(relative)
        return canonical

    def _identity_for_alias(
        self,
        relative: PurePosixPath,
    ) -> tuple[str | None, str | None]:
        parts = relative.parts
        if len(parts) < 2 or parts[0] not in self._reverse_prefix_map:
            return None, None
        path = self.root.joinpath(*parts)
        if path.is_symlink() or not path.is_file():
            return None, None
        name = PurePosixPath(*parts[1:]).as_posix()
        if not name.endswith(".md"):
            return None, None
        source_id = f"{self._reverse_prefix_map[parts[0]]}/{name[:-3]}"
        try:
            return self._identity_map.resolve_graph(source_id), source_id
        except KeyError:
            return None, None


def build_prefix_map(prefixes: Iterable[str]) -> dict[str, str]:
    """Apply the vendored sorted, one-based, zero-padded prefix algorithm."""

    checked = sorted(set(prefixes))
    if not checked:
        raise ValueError("SkillsVote corpus must contain at least one prefix")
    for prefix in checked:
        _validate_source_component(prefix, "skill prefix")
    width = len(str(len(checked)))
    return {prefix: f"{index:0{width}d}" for index, prefix in enumerate(checked, start=1)}


def materialize_skillsvote_corpus(
    *,
    records: Iterable[HardSkillRecord],
    identity_map: IdentityMap,
    data_snapshot_sha256: str,
    hard_skills_sha256: str,
    workspace: str | Path = DEFAULT_WORKSPACE,
    manifest_path: str | Path = DEFAULT_MANIFEST,
) -> SkillsVoteCorpusManifest:
    """Stream one full Hard pool into an immutable, atomically published workspace."""

    if not isinstance(identity_map, IdentityMap):
        raise ValueError("identity_map must be an IdentityMap")
    _require_sha256(data_snapshot_sha256, "data_snapshot_sha256")
    _require_sha256(hard_skills_sha256, "hard_skills_sha256")
    workspace_path = _unused_target(workspace, "SkillsVote workspace")
    manifest_target = _unused_target(manifest_path, "SkillsVote corpus manifest")
    workspace_path.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(
            prefix=f".{workspace_path.name}.",
            dir=workspace_path.parent,
        )
    )
    published = False
    try:
        temporary_root = staging / ".by-source"
        temporary_root.mkdir()
        prefix_directories: dict[str, Path] = {}
        seen_source_ids: set[str] = set()
        canonical_ids: set[str] = set()
        file_count = 0
        for record in records:
            if not isinstance(record, HardSkillRecord):
                raise ValueError("records must contain HardSkillRecord values")
            prefix, name = _split_skill_id(record.skill_id)
            if record.skill_id in seen_source_ids:
                raise ValueError(f"duplicate Hard skill ID: {record.skill_id}")
            try:
                canonical_id = identity_map.resolve_graph(record.skill_id)
            except KeyError:
                raise ValueError(
                    f"Hard skill has no canonical identity: {record.skill_id}"
                ) from None
            seen_source_ids.add(record.skill_id)
            canonical_ids.add(canonical_id)
            source_directory = prefix_directories.get(prefix)
            if source_directory is None:
                source_directory = temporary_root / f"{len(prefix_directories) + 1:08d}"
                source_directory.mkdir()
                prefix_directories[prefix] = source_directory
            relative_name = _skill_name_path(name)
            target = source_directory.joinpath(*relative_name.parts).with_suffix(
                f"{relative_name.suffix}.md"
            )
            if target.exists() or target.is_symlink():
                raise ValueError(f"duplicate SkillsVote alias path for {record.skill_id}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(_markdown_bytes(name, record.description, record.body))
            file_count += 1

        expected_sources = set(identity_map.source_to_graph)
        if seen_source_ids != expected_sources:
            missing = sorted(expected_sources - seen_source_ids)
            extra = sorted(seen_source_ids - expected_sources)
            raise ValueError(
                "Hard records and identity map must have exact closure; "
                f"missing={missing[:3]}, extra={extra[:3]}"
            )
        if file_count != identity_map.report.hard_pool_ids:
            raise ValueError("materialized file count does not match the identity report")
        if len(canonical_ids) != file_count:
            raise ValueError("canonical identity mapping must be one-to-one")

        prefix_map = build_prefix_map(prefix_directories)
        corpus_root = staging / _CORPUS_SUBDIRECTORY
        corpus_root.mkdir()
        for prefix, alias in prefix_map.items():
            os.replace(prefix_directories[prefix], corpus_root / alias)
        temporary_root.rmdir()
        prefix_path = staging / _PREFIX_MAP_FILE
        atomic_write_json(prefix_path, prefix_map)
        prefix_map_sha256 = hashlib.sha256(
            read_regular_bytes(prefix_path, label="SkillsVote prefix map")
        ).hexdigest()
        entries, alias_paths = _tree_records(corpus_root)
        manifest = SkillsVoteCorpusManifest(
            schema_version=1,
            status="ready",
            format=_FORMAT,
            corpus_subdirectory=_CORPUS_SUBDIRECTORY,
            prefix_map_file=_PREFIX_MAP_FILE,
            file_count=file_count,
            prefix_count=len(prefix_map),
            data_snapshot_sha256=data_snapshot_sha256,
            hard_skills_sha256=hard_skills_sha256,
            identity_snapshot_sha256=identity_map.report.snapshot_sha256,
            source_ids_sha256=canonical_json_sha256(sorted(seen_source_ids)),
            canonical_ids_sha256=canonical_json_sha256(sorted(canonical_ids)),
            alias_paths_sha256=canonical_json_sha256(alias_paths),
            prefix_map_sha256=prefix_map_sha256,
            tree_sha256=canonical_json_sha256(entries),
        )
        os.replace(staging, workspace_path)
        published = True
        _make_read_only(workspace_path)
        atomic_write_json(manifest_target, manifest.to_dict())
        loaded = SkillsVoteCorpus.load(
            workspace=workspace_path,
            manifest_path=manifest_target,
            identity_map=identity_map,
        )
        if loaded.manifest != manifest:
            raise ValueError("SkillsVote corpus manifest readback does not match")
        return loaded.verify()
    finally:
        if not published:
            shutil.rmtree(staging, ignore_errors=True)


def _split_skill_id(skill_id: str) -> tuple[str, str]:
    if not isinstance(skill_id, str) or skill_id != skill_id.strip() or "/" not in skill_id:
        raise ValueError("Hard skill ID must contain a prefix and name")
    prefix, name = skill_id.split("/", 1)
    _validate_source_component(prefix, "skill prefix")
    _skill_name_path(name)
    return prefix, name


def _skill_name_path(name: str) -> PurePosixPath:
    if not isinstance(name, str) or not name or name != name.strip() or "\\" in name:
        raise ValueError("Hard skill name must be a safe relative path")
    path = PurePosixPath(name)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError("Hard skill name must be a safe relative path")
    return path


def _validate_source_component(value: Any, label: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or value in {".", ".."}
        or "/" in value
        or "\\" in value
    ):
        raise ValueError(f"{label} must be a safe path component")
    return value


def _markdown_bytes(
    name: str,
    description: str | tuple[str, ...],
    body: str,
) -> bytes:
    description_value: str | list[str] = (
        list(description) if isinstance(description, tuple) and description else description or ""
    )
    frontmatter_name = json.dumps(name, ensure_ascii=False, separators=(",", ":"))
    frontmatter_description = json.dumps(
        description_value,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return (
        f"---\nname: {frontmatter_name}\ndescription: {frontmatter_description}\n"
        f"---\n\n{body or ''}\n"
    ).encode()


def _validate_prefix_map(payload: Any) -> dict[str, str]:
    if not isinstance(payload, dict) or not payload:
        raise ValueError("SkillsVote prefix map must be a non-empty object")
    prefix_map: dict[str, str] = {}
    for prefix, alias in payload.items():
        checked_prefix = _validate_source_component(prefix, "prefix map source prefix")
        if not isinstance(alias, str) or not alias.isdigit():
            raise ValueError("prefix map aliases must be numeric strings")
        prefix_map[checked_prefix] = alias
    if len(set(prefix_map.values())) != len(prefix_map):
        raise ValueError("prefix map aliases must be unique")
    if prefix_map != build_prefix_map(prefix_map):
        raise ValueError("prefix map does not use the vendored deterministic algorithm")
    return prefix_map


def _tree_records(root: Path) -> tuple[list[dict[str, str]], list[str]]:
    root = _regular_directory(root, "SkillsVote candidate root")
    entries: list[dict[str, str]] = []
    alias_paths: list[str] = []
    for directory, directory_names, file_names in os.walk(root, followlinks=False):
        directory_names.sort()
        file_names.sort()
        directory_path = Path(directory)
        for name in directory_names:
            path = directory_path / name
            if path.is_symlink() or not path.is_dir():
                raise ValueError("SkillsVote tree may not contain directory symlinks")
            relative = path.relative_to(root).as_posix()
            entries.append({"path": f"{relative}/", "type": "directory"})
        for name in file_names:
            path = directory_path / name
            if path.is_symlink() or not path.is_file() or path.suffix != ".md":
                raise ValueError("SkillsVote tree may contain only regular Markdown files")
            relative = path.relative_to(root).as_posix()
            alias_paths.append(relative)
            entries.append(
                {
                    "path": relative,
                    "type": "file",
                    "sha256": _file_sha256(path),
                }
            )
    entries.sort(key=lambda entry: entry["path"])
    alias_paths.sort()
    return entries, alias_paths


def _make_read_only(workspace: Path) -> None:
    for directory, directory_names, file_names in os.walk(workspace, topdown=False):
        directory_path = Path(directory)
        for name in file_names:
            (directory_path / name).chmod(0o444)
        for name in directory_names:
            (directory_path / name).chmod(0o555)
        directory_path.chmod(0o555)


def _require_read_only(workspace: Path, prefix_path: Path, root: Path) -> None:
    paths = [workspace, prefix_path, root]
    paths.extend(root.rglob("*"))
    for path in paths:
        if path.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH):
            raise ValueError(f"SkillsVote corpus must be read-only: {path.name}")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _require_sha256(value: Any, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != _SHA256_LENGTH
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _regular_file(path: str | Path, label: str) -> Path:
    target = Path(path).expanduser().absolute()
    if target.is_symlink() or not target.is_file():
        raise ValueError(f"{label} must be a regular file")
    return target


def _regular_directory(path: str | Path, label: str) -> Path:
    target = Path(path).expanduser().absolute()
    if target.is_symlink() or not target.is_dir():
        raise ValueError(f"{label} must be a regular directory")
    return target


def _unused_target(path: str | Path, label: str) -> Path:
    target = Path(path).expanduser().absolute()
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"{label} already exists: {target}")
    return target


__all__ = [
    "DEFAULT_MANIFEST",
    "DEFAULT_WORKSPACE",
    "SkillsVoteCorpus",
    "SkillsVoteCorpusManifest",
    "SkillsVoteResolution",
    "build_prefix_map",
    "materialize_skillsvote_corpus",
]

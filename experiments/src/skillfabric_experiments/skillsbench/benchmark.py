"""Strict SkillsBench 1.1 registry and task loading."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml

from skillfabric_experiments.core.artifacts import (
    bytes_sha256,
    canonical_json_sha256,
    is_sha256_digest,
)
from skillfabric_experiments.paths import DATA_ROOT
from skillfabric_experiments.skillsbench.config import (
    BENCHFLOW_COMPATIBILITY,
    BENCHMARK_GIT_URL,
    BENCHMARK_NAME,
    BENCHMARK_TAG,
    BENCHMARK_VERSION,
    DATASET_ID,
    EXPECTED_REGISTRY_SHA256,
    EXPECTED_ROSTER_SHA256,
    TASK_COUNT,
    TASK_SNAPSHOT_COMMIT,
)

DEFAULT_RELEASE_ROOT = DATA_ROOT / "skillsbench" / "bench"
DEFAULT_REGISTRY_PATH = DEFAULT_RELEASE_ROOT / "registry.json"
DEFAULT_TASKS_ROOT = DEFAULT_RELEASE_ROOT / "tasks"

DIFFICULTIES = ("easy", "medium", "hard")
_TASK_ID = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_RELEASE_FIELDS = {
    "name",
    "version",
    "description",
    "git_tag",
    "bench_version",
    "tasks",
    "notes",
}
_REGISTRY_TASK_FIELDS = {"name", "git_url", "git_commit_id", "path", "digest"}


@dataclass(frozen=True, slots=True)
class RegistryTask:
    """One task record pinned by the v1.1 release registry."""

    task_id: str
    git_url: str
    git_commit_id: str
    path: str
    digest: str


@dataclass(frozen=True, slots=True)
class RegistryRelease:
    """Validated release metadata and its immutable roster."""

    name: str
    version: str
    git_tag: str
    bench_version: str
    description: str
    notes: str
    commit: str
    tasks: tuple[RegistryTask, ...]
    registry_path: Path
    registry_sha256: str
    roster_sha256: str

    @property
    def dataset_id(self) -> str:
        return f"{self.name}@{self.version}"

    @property
    def task_ids(self) -> tuple[str, ...]:
        return tuple(task.task_id for task in self.tasks)


@dataclass(frozen=True, slots=True)
class ParsedTaskMarkdown:
    """Separated task metadata and route-visible instruction body."""

    frontmatter: Mapping[str, Any]
    body: str

    @property
    def route_query(self) -> str:
        return self.body


@dataclass(frozen=True, slots=True)
class TaskDefinition:
    """One validated benchmark task without verifier or gold-package fields."""

    task_id: str
    path: Path
    digest: str
    difficulty: str
    frontmatter: Mapping[str, Any]
    route_query: str


@dataclass(frozen=True, slots=True)
class BenchmarkValidation:
    """Publishable summary of a validated v1.1 benchmark release."""

    release: RegistryRelease
    tasks: tuple[TaskDefinition, ...]
    difficulty_groups: Mapping[str, tuple[str, ...]]
    excluded_task_ids: tuple[str, ...]

    @property
    def task_count(self) -> int:
        return len(self.tasks)

    @property
    def task_ids(self) -> tuple[str, ...]:
        return tuple(task.task_id for task in self.tasks)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_id": self.release.dataset_id,
            "git_tag": self.release.git_tag,
            "commit": self.release.commit,
            "bench_version": self.release.bench_version,
            "registry_sha256": self.release.registry_sha256,
            "roster_sha256": self.release.roster_sha256,
            "task_count": self.task_count,
            "task_ids": list(self.task_ids),
            "difficulty_groups": {
                difficulty: list(task_ids)
                for difficulty, task_ids in self.difficulty_groups.items()
            },
            "excluded_task_ids": list(self.excluded_task_ids),
        }


def task_directory_digest(task_dir: str | Path) -> str:
    """Return the BenchFlow 0.6.3 content digest for one task directory."""

    root = Path(task_dir)
    if not root.is_dir():
        raise NotADirectoryError(f"not a directory: {root}")
    files: list[tuple[str, Path]] = []
    for directory, _directory_names, file_names in os.walk(root):
        for file_name in file_names:
            path = Path(directory) / file_name
            if path.is_symlink() or not path.is_file():
                continue
            files.append((path.relative_to(root).as_posix(), path))
    digest = hashlib.sha256()
    for relative_path, path in sorted(files):
        digest.update(relative_path.encode("utf-8"))
        digest.update(b"\x00")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return f"sha256:{digest.hexdigest()}"


def parse_task_markdown(path: str | Path) -> ParsedTaskMarkdown:
    """Parse YAML frontmatter and return only the Markdown body as route input."""

    source = Path(path)
    try:
        raw_text = source.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"cannot read task markdown: {source}") from exc
    lines = raw_text.splitlines(keepends=True)
    if not lines or lines[0].rstrip("\r\n") != "---":
        raise ValueError(f"task.md requires YAML frontmatter: {source}")
    closing_index = next(
        (index for index, line in enumerate(lines[1:], start=1) if line.rstrip("\r\n") == "---"),
        None,
    )
    if closing_index is None:
        raise ValueError(f"task.md frontmatter closing delimiter is missing: {source}")
    yaml_text = "".join(lines[1:closing_index])
    try:
        parsed = yaml.safe_load(yaml_text) or {}
    except yaml.YAMLError as exc:
        raise ValueError(f"task.md contains invalid YAML frontmatter: {source}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"task.md frontmatter must be a mapping: {source}")
    metadata = parsed.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError(f"task.md frontmatter metadata must be a mapping: {source}")
    body = "".join(lines[closing_index + 1 :]).strip()
    if not body:
        raise ValueError(f"task.md body must be non-empty: {source}")
    return ParsedTaskMarkdown(frontmatter=_freeze_mapping(parsed), body=body)


def load_registry_release(
    registry_path: str | Path = DEFAULT_REGISTRY_PATH,
) -> RegistryRelease:
    """Load the one exact skillsbench@1.1 release from a registry file."""

    path = Path(registry_path)
    if path.is_dir():
        path = path / "registry.json"
    try:
        raw_bytes = path.read_bytes()
        payload = json.loads(raw_bytes)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read SkillsBench registry: {path}") from exc
    if not isinstance(payload, list):
        raise ValueError("SkillsBench registry must be a JSON array")
    matches = [
        entry
        for entry in payload
        if isinstance(entry, dict)
        and entry.get("name") == BENCHMARK_NAME
        and entry.get("version") == BENCHMARK_VERSION
    ]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one {DATASET_ID} registry entry, found {len(matches)}")
    entry = matches[0]
    if set(entry) != _RELEASE_FIELDS:
        raise ValueError(f"{DATASET_ID} registry entry must use the canonical fields")
    if entry["git_tag"] != BENCHMARK_TAG:
        raise ValueError(f"{DATASET_ID} git_tag must be {BENCHMARK_TAG}")
    if entry["bench_version"] != BENCHFLOW_COMPATIBILITY:
        raise ValueError(f"{DATASET_ID} bench_version must be {BENCHFLOW_COMPATIBILITY}")
    description = _required_string(entry["description"], "release description")
    notes = _required_string(entry["notes"], "release notes")
    raw_tasks = entry["tasks"]
    if not isinstance(raw_tasks, list) or len(raw_tasks) != TASK_COUNT:
        raise ValueError(f"{DATASET_ID} registry must contain exactly {TASK_COUNT} tasks")

    tasks: list[RegistryTask] = []
    for index, raw_task in enumerate(raw_tasks):
        if not isinstance(raw_task, dict) or set(raw_task) != _REGISTRY_TASK_FIELDS:
            raise ValueError(f"registry task {index} must use the canonical fields")
        task_id = _required_string(raw_task["name"], f"registry task {index} name")
        if _TASK_ID.fullmatch(task_id) is None:
            raise ValueError(f"invalid registry task name: {task_id!r}")
        expected_path = f"tasks/{task_id}"
        if raw_task["path"] != expected_path:
            raise ValueError(
                f"registry task path mismatch for {task_id}: expected {expected_path!r}"
            )
        if raw_task["git_url"] != BENCHMARK_GIT_URL:
            raise ValueError(f"registry task git_url mismatch for {task_id}")
        if raw_task["git_commit_id"] != TASK_SNAPSHOT_COMMIT:
            raise ValueError(f"registry task commit mismatch for {task_id}")
        digest = _required_string(raw_task["digest"], f"registry task {task_id} digest")
        if not is_sha256_digest(digest):
            raise ValueError(f"registry task digest is invalid for {task_id}")
        tasks.append(
            RegistryTask(
                task_id=task_id,
                git_url=BENCHMARK_GIT_URL,
                git_commit_id=TASK_SNAPSHOT_COMMIT,
                path=expected_path,
                digest=digest,
            )
        )
    task_ids = [task.task_id for task in tasks]
    if len(task_ids) != len(set(task_ids)):
        raise ValueError(f"{DATASET_ID} registry contains duplicate task names")
    tasks.sort(key=lambda task: task.task_id)
    roster = [{"task_id": task.task_id, "digest": task.digest} for task in tasks]
    registry_sha256 = bytes_sha256(raw_bytes)
    roster_sha256 = canonical_json_sha256(roster)
    if registry_sha256 != EXPECTED_REGISTRY_SHA256:
        raise ValueError(f"{DATASET_ID} registry sha256 does not match the frozen release")
    if roster_sha256 != EXPECTED_ROSTER_SHA256:
        raise ValueError(f"{DATASET_ID} roster sha256 does not match the frozen release")
    return RegistryRelease(
        name=BENCHMARK_NAME,
        version=BENCHMARK_VERSION,
        git_tag=BENCHMARK_TAG,
        bench_version=BENCHFLOW_COMPATIBILITY,
        description=description,
        notes=notes,
        commit=TASK_SNAPSHOT_COMMIT,
        tasks=tuple(tasks),
        registry_path=path.resolve(),
        registry_sha256=registry_sha256,
        roster_sha256=roster_sha256,
    )


def load_benchmark_tasks(
    release_root: str | Path = DEFAULT_RELEASE_ROOT,
    *,
    release: RegistryRelease | None = None,
) -> tuple[TaskDefinition, ...]:
    """Load only the exact registry roster under ``tasks/``."""

    root = Path(release_root)
    tasks_root = root / "tasks"
    if not tasks_root.is_dir():
        raise FileNotFoundError(f"SkillsBench tasks directory does not exist: {tasks_root}")
    resolved_release = release or load_registry_release(root / "registry.json")
    local_task_ids = sorted(
        path.name
        for path in tasks_root.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    )
    if local_task_ids != list(resolved_release.task_ids):
        raise ValueError("SkillsBench tasks directory does not match the v1.1 registry roster")

    tasks: list[TaskDefinition] = []
    for registry_task in resolved_release.tasks:
        task_root = tasks_root / registry_task.task_id
        if task_root.is_symlink():
            raise ValueError(f"benchmark task root may not be a symlink: {task_root}")
        actual_digest = task_directory_digest(task_root)
        if actual_digest != registry_task.digest:
            raise ValueError(
                f"SkillsBench task digest mismatch for {registry_task.task_id}: "
                f"expected {registry_task.digest}, got {actual_digest}"
            )
        parsed = parse_task_markdown(task_root / "task.md")
        metadata = parsed.frontmatter["metadata"]
        difficulty = metadata.get("difficulty") if isinstance(metadata, Mapping) else None
        if difficulty not in DIFFICULTIES:
            raise ValueError(
                f"SkillsBench task difficulty is invalid for {registry_task.task_id}: "
                f"{difficulty!r}"
            )
        tasks.append(
            TaskDefinition(
                task_id=registry_task.task_id,
                path=task_root.resolve(),
                digest=registry_task.digest,
                difficulty=difficulty,
                frontmatter=parsed.frontmatter,
                route_query=parsed.route_query,
            )
        )
    return tuple(tasks)


def difficulty_groups(
    tasks: Iterable[TaskDefinition],
) -> Mapping[str, tuple[str, ...]]:
    """Group exact task IDs by official human-estimated difficulty."""

    grouped: dict[str, list[str]] = {difficulty: [] for difficulty in DIFFICULTIES}
    seen: set[str] = set()
    for task in tasks:
        if task.task_id in seen:
            raise ValueError(f"duplicate benchmark task: {task.task_id}")
        seen.add(task.task_id)
        if task.difficulty not in grouped:
            raise ValueError(f"unsupported benchmark difficulty: {task.difficulty!r}")
        grouped[task.difficulty].append(task.task_id)
    return MappingProxyType(
        {difficulty: tuple(sorted(grouped[difficulty])) for difficulty in DIFFICULTIES}
    )


def validate_benchmark_release(
    release_root: str | Path = DEFAULT_RELEASE_ROOT,
) -> BenchmarkValidation:
    """Validate the full v1.1 roster, task bytes, and explicit exclusions."""

    root = Path(release_root)
    release = load_registry_release(root / "registry.json")
    tasks = load_benchmark_tasks(root, release=release)
    extra_root = root / "tasks-extra"
    excluded_task_ids = (
        tuple(
            sorted(
                path.name
                for path in extra_root.iterdir()
                if path.is_dir() and not path.name.startswith(".")
            )
        )
        if extra_root.is_dir()
        else ()
    )
    overlap = set(release.task_ids).intersection(excluded_task_ids)
    if overlap:
        raise ValueError(f"tasks-extra entries overlap the published roster: {sorted(overlap)}")
    return BenchmarkValidation(
        release=release,
        tasks=tasks,
        difficulty_groups=difficulty_groups(tasks),
        excluded_task_ids=excluded_task_ids,
    )


def _freeze_mapping(value: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType({str(key): _freeze(item) for key, item in value.items()})


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return _freeze_mapping(value)
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


def _required_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value.strip()

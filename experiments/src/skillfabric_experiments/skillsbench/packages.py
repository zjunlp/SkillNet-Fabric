"""Verified, local-only package resolution for SkillsBench trials."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import shutil
import stat
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from skillfabric_experiments.core.artifacts import (
    atomic_write_json,
    bytes_sha256,
    is_sha256_digest,
    json_bytes,
    write_immutable_bytes,
)
from skillfabric_experiments.skillsbench.identity import (
    canonical_runtime_folder,
    validate_canonical_id,
)

SCHEMA_VERSION = 1
PACKAGE_TREE_DIGEST_DOMAIN = b"skillsbench-package-tree-v1\0"
_CLOSURE_RECORD_FIELDS = {
    "canonical_id",
    "folder_name",
    "name",
    "repository",
    "commit",
    "source_path",
    "relative_local_path",
    "skill_md_sha256",
    "tree_sha256",
}


class PackageResolutionError(RuntimeError):
    """A selected canonical package cannot be resolved exactly."""


class PackageIntegrityError(PackageResolutionError):
    """A package exists but does not match its immutable provenance."""


@dataclass(frozen=True, slots=True)
class PackageRecord:
    """One catalog entry using store-relative paths only."""

    canonical_id: str
    name: str
    folder_name: str
    package_path: str
    skill_path: str
    skill_md_sha256: str
    package_sha256: str
    repository: str
    commit: str
    source_path: str

    @property
    def relative_local_path(self) -> str:
        return self.package_path

    @property
    def tree_sha256(self) -> str:
        return self.package_sha256


@dataclass(frozen=True, slots=True)
class PackageCatalog(Mapping[str, PackageRecord]):
    """A strict canonical-ID index over one local package store."""

    store_root: Path
    catalog_path: Path
    records: tuple[PackageRecord, ...]
    _by_id: Mapping[str, PackageRecord]
    _store_identity: tuple[int, int]
    _catalog_identity: tuple[int, int, int, int, int, int, int]
    _catalog_sha256: str

    def __getitem__(self, canonical_id: str) -> PackageRecord:
        return self._by_id[canonical_id]

    def __iter__(self) -> Iterator[str]:
        return iter(self._by_id)

    def __len__(self) -> int:
        return len(self._by_id)


@dataclass(frozen=True, slots=True)
class ResolvedPackage:
    """A catalog package whose graph, file, and tree digests all agree."""

    canonical_id: str
    name: str
    folder_name: str
    package_path: str
    skill_path: str
    skill_md_sha256: str
    package_sha256: str
    path: Path
    repository: str
    commit: str
    source_path: str

    @property
    def relative_local_path(self) -> str:
        return self.package_path

    @property
    def tree_sha256(self) -> str:
        return self.package_sha256

    def closure_dict(self) -> dict[str, str]:
        return {
            "canonical_id": self.canonical_id,
            "folder_name": self.folder_name,
            "name": self.name,
            "repository": self.repository,
            "commit": self.commit,
            "source_path": self.source_path,
            "relative_local_path": self.relative_local_path,
            "skill_md_sha256": self.skill_md_sha256,
            "tree_sha256": self.tree_sha256,
        }


@dataclass(frozen=True, slots=True)
class PackageResolutionBatch:
    """One validated batch partitioned into resolved and unresolved canonical IDs."""

    resolved: tuple[ResolvedPackage, ...]
    unresolved_canonical_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RuntimeSkillsArtifact:
    """Verified first-level runtime package directories."""

    root: Path
    runtime_names: tuple[str, ...]
    packages: tuple[ResolvedPackage, ...]


def load_package_catalog(store_root: str | Path) -> PackageCatalog:
    """Load a local JSONL package catalog without resolving by display name."""

    raw_root = Path(store_root).expanduser()
    root_stat = _lstat_or_missing(raw_root, "package store")
    if root_stat is None:
        raise FileNotFoundError(f"package store does not exist: {raw_root.resolve()}")
    if stat.S_ISLNK(root_stat.st_mode):
        raise PackageIntegrityError(f"package store may not be a symlink: {raw_root}")
    if not stat.S_ISDIR(root_stat.st_mode):
        raise PackageIntegrityError(f"package store is not a directory: {raw_root}")
    requested_root = raw_root.resolve()
    catalog_path = _locate_catalog(requested_root)
    catalog_stat = _lstat_or_missing(catalog_path, "package catalog")
    if catalog_stat is None:
        raise PackageIntegrityError(f"package catalog changed before loading: {catalog_path}")
    if stat.S_ISLNK(catalog_stat.st_mode):
        raise PackageIntegrityError(f"package catalog may not be a symlink: {catalog_path}")
    catalog_parent_stat = _lstat_or_missing(
        catalog_path.parent,
        "package catalog directory",
    )
    if catalog_parent_stat is None:
        raise PackageIntegrityError(
            f"package catalog directory changed before loading: {catalog_path.parent}"
        )
    if stat.S_ISLNK(catalog_parent_stat.st_mode):
        raise PackageIntegrityError(
            f"package catalog directory may not be a symlink: {catalog_path.parent}"
        )
    if not stat.S_ISDIR(catalog_parent_stat.st_mode):
        raise PackageIntegrityError(
            f"package catalog parent is not a directory: {catalog_path.parent}"
        )
    root = catalog_path.parent.resolve()
    store_identity = _package_store_identity(root)
    catalog_text, catalog_identity, catalog_sha256 = _read_catalog_snapshot(catalog_path)
    records: list[PackageRecord] = []
    by_id: dict[str, PackageRecord] = {}
    folder_owners: dict[str, str] = {}
    for line_number, line in enumerate(catalog_text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid package catalog JSON on line {line_number}") from exc
        record = _parse_catalog_record(payload, line_number)
        if record.canonical_id in by_id:
            raise ValueError(f"duplicate canonical ID in package catalog: {record.canonical_id}")
        previous = folder_owners.setdefault(record.folder_name, record.canonical_id)
        if previous != record.canonical_id:
            raise ValueError(
                f"duplicate package folder in catalog: {record.folder_name} "
                f"({previous}, {record.canonical_id})"
            )
        by_id[record.canonical_id] = record
        records.append(record)
    if not records:
        raise ValueError(f"package catalog is empty: {catalog_path}")
    _validate_package_store_identity(root, store_identity)
    _validate_package_catalog_snapshot(
        catalog_path,
        catalog_identity,
        catalog_sha256,
    )
    return PackageCatalog(
        store_root=root,
        catalog_path=catalog_path,
        records=tuple(records),
        _by_id=by_id,
        _store_identity=store_identity,
        _catalog_identity=catalog_identity,
        _catalog_sha256=catalog_sha256,
    )


def resolve_packages(
    store_root: str | Path | PackageCatalog,
    canonical_ids: Sequence[str],
    expected_skill_digests: Mapping[str, str],
) -> tuple[ResolvedPackage, ...]:
    """Resolve selected IDs and verify optional expected, file, and tree digests."""

    catalog = (
        store_root if isinstance(store_root, PackageCatalog) else load_package_catalog(store_root)
    )
    return _resolve_package_transaction(
        catalog,
        canonical_ids,
        expected_skill_digests,
        collect_unresolved=False,
    ).resolved


def resolve_package_batch(
    store_root: str | Path | PackageCatalog,
    canonical_ids: Sequence[str],
    expected_skill_digests: Mapping[str, str],
) -> PackageResolutionBatch:
    """Resolve one canonical-ID batch while retaining ordinary missing-package outcomes."""

    catalog = (
        store_root if isinstance(store_root, PackageCatalog) else load_package_catalog(store_root)
    )
    return _resolve_package_transaction(
        catalog,
        canonical_ids,
        expected_skill_digests,
        collect_unresolved=True,
    )


def _resolve_package_transaction(
    catalog: PackageCatalog,
    canonical_ids: Sequence[str],
    expected_skill_digests: Mapping[str, str],
    *,
    collect_unresolved: bool,
) -> PackageResolutionBatch:
    _validate_package_store_identity(catalog.store_root, catalog._store_identity)
    _validate_package_catalog_snapshot(
        catalog.catalog_path,
        catalog._catalog_identity,
        catalog._catalog_sha256,
    )
    try:
        requested = _canonical_ids(canonical_ids, catalog=catalog)
        if not isinstance(expected_skill_digests, Mapping):
            raise TypeError(
                "expected_skill_digests must map canonical IDs to graph content digests"
            )

        resolved: list[ResolvedPackage] = []
        unresolved: list[str] = []
        for canonical_id in requested:
            try:
                resolved.append(_resolve_package(catalog, canonical_id, expected_skill_digests))
            except PackageIntegrityError:
                raise
            except PackageResolutionError:
                if not collect_unresolved:
                    raise
                unresolved.append(canonical_id)
        return PackageResolutionBatch(
            resolved=tuple(resolved),
            unresolved_canonical_ids=tuple(unresolved),
        )
    finally:
        try:
            _validate_package_store_identity(catalog.store_root, catalog._store_identity)
        finally:
            _validate_package_catalog_snapshot(
                catalog.catalog_path,
                catalog._catalog_identity,
                catalog._catalog_sha256,
            )


def _resolve_package(
    catalog: PackageCatalog,
    canonical_id: str,
    expected_skill_digests: Mapping[str, str],
) -> ResolvedPackage:
    record = catalog._by_id.get(canonical_id)
    if record is None:
        raise PackageResolutionError(f"missing package canonical ID: {canonical_id}")
    try:
        if record.canonical_id != canonical_id:
            raise ValueError("package catalog index differs from record canonical ID")
        _runtime_folder(
            record.canonical_id,
            record.folder_name,
            label=f"catalog package {canonical_id}",
        )
    except ValueError as exc:
        raise PackageIntegrityError(str(exc)) from exc
    graph_digest: str | None = None
    if expected_skill_digests:
        if canonical_id not in expected_skill_digests:
            raise PackageIntegrityError(
                f"graph content digest is missing for canonical ID: {canonical_id}"
            )
        graph_digest = normalize_sha256(
            expected_skill_digests[canonical_id],
            f"graph content digest for {canonical_id}",
        )

    _reject_path_component_symlinks(
        catalog.store_root,
        record.package_path,
        f"package path for {canonical_id}",
    )
    package = catalog.store_root / PurePosixPath(record.package_path)
    package_stat = _lstat_or_missing(package, f"package for canonical ID {canonical_id}")
    if package_stat is None:
        raise PackageResolutionError(f"missing package for canonical ID: {canonical_id}")
    if stat.S_ISLNK(package_stat.st_mode):
        raise PackageIntegrityError(f"package may not be a symlink: {canonical_id}")
    if not stat.S_ISDIR(package_stat.st_mode):
        raise PackageIntegrityError(f"package is not a directory for canonical ID: {canonical_id}")
    _within(catalog.store_root, package, f"package path for {canonical_id}")

    _reject_path_component_symlinks(
        catalog.store_root,
        record.skill_path,
        f"SKILL.md path for {canonical_id}",
    )
    skill_md = catalog.store_root / PurePosixPath(record.skill_path)
    _within(package, skill_md, f"SKILL.md path for {canonical_id}")
    skill_stat = _lstat_or_missing(skill_md, f"package SKILL.md for canonical ID {canonical_id}")
    if skill_stat is None:
        raise PackageResolutionError(f"missing package SKILL.md: {canonical_id}")
    if stat.S_ISLNK(skill_stat.st_mode):
        raise PackageIntegrityError(f"SKILL.md may not be a symlink: {canonical_id}")
    if not stat.S_ISREG(skill_stat.st_mode):
        raise PackageIntegrityError(f"package SKILL.md is not a regular file: {canonical_id}")
    try:
        actual_skill_digest = bytes_sha256(skill_md.read_bytes())
    except OSError as exc:
        raise PackageIntegrityError(
            f"cannot read package SKILL.md for canonical ID: {canonical_id}"
        ) from exc
    if actual_skill_digest != record.skill_md_sha256:
        raise PackageIntegrityError(f"SKILL.md digest mismatch for {canonical_id}")
    if graph_digest is not None and actual_skill_digest != graph_digest:
        raise PackageIntegrityError(f"graph content digest mismatch for {canonical_id}")

    try:
        actual_package_digest = package_tree_sha256(package)
    except PackageIntegrityError:
        raise
    except PackageResolutionError as exc:
        raise PackageIntegrityError(
            f"package tree validation failed for canonical ID: {canonical_id}"
        ) from exc
    if actual_package_digest != record.package_sha256:
        raise PackageIntegrityError(f"package tree digest mismatch for {canonical_id}")
    _reject_path_component_symlinks(
        catalog.store_root,
        record.package_path,
        f"package path for {canonical_id}",
    )
    final_package_stat = _lstat_or_missing(
        package,
        f"package for canonical ID {canonical_id}",
    )
    if final_package_stat is None:
        raise PackageIntegrityError(f"package disappeared during resolution: {canonical_id}")
    if stat.S_ISLNK(final_package_stat.st_mode):
        raise PackageIntegrityError(f"package may not be a symlink: {canonical_id}")
    if not stat.S_ISDIR(final_package_stat.st_mode):
        raise PackageIntegrityError(f"package is not a directory for canonical ID: {canonical_id}")
    _within(catalog.store_root, package, f"package path for {canonical_id}")
    return ResolvedPackage(
        canonical_id=record.canonical_id,
        name=record.name,
        folder_name=record.folder_name,
        package_path=record.package_path,
        skill_path=record.skill_path,
        skill_md_sha256=actual_skill_digest,
        package_sha256=actual_package_digest,
        path=package,
        repository=record.repository,
        commit=record.commit,
        source_path=record.source_path,
    )


def write_closure_report(
    output_root: str | Path,
    canonical_ids: Sequence[str],
    resolved_packages: Sequence[ResolvedPackage],
    unresolved_canonical_ids: Sequence[str],
    *,
    freeze_missing: bool = False,
) -> dict[str, Any]:
    """Publish pre-freeze resolution state or atomically freeze an immutable closure."""

    requested = _canonical_ids(canonical_ids)
    unresolved = _canonical_ids(unresolved_canonical_ids)
    resolved = _validated_resolved_packages(resolved_packages)
    resolved_by_id = {item.canonical_id: item for item in resolved}
    if len(resolved_by_id) != len(resolved):
        raise ValueError("resolved packages contain duplicate canonical IDs")
    if set(resolved_by_id) & set(unresolved):
        raise ValueError("resolved and unresolved canonical IDs overlap")
    if set(requested) != set(resolved_by_id) | set(unresolved):
        raise ValueError("resolved and unresolved IDs must exactly partition requested IDs")
    records_by_id = {
        item.canonical_id: validate_closure_package_record(
            item.closure_dict(),
            label=f"resolved package {item.canonical_id}",
        )
        for item in resolved
    }
    ordered_packages = [records_by_id[item] for item in requested if item in records_by_id]

    root = Path(output_root).expanduser()
    if root.is_symlink():
        raise PackageResolutionError(f"closure output may not be a symlink: {root}")
    root.mkdir(parents=True, exist_ok=True)
    root = root.resolve()
    report_path = root / "closure_report.json"
    closure_path = root / "package_closure.json"

    closure_payload = {
        "schema_version": SCHEMA_VERSION,
        "canonical_ids": list(requested),
        "package_count": len(ordered_packages),
        "packages": ordered_packages,
    }
    if freeze_missing and unresolved:
        closure_payload["unresolved_canonical_ids"] = sorted(unresolved)
    closure_bytes = json_bytes(closure_payload)
    if closure_path.is_symlink():
        raise PackageResolutionError("immutable package_closure.json may not be a symlink")
    if unresolved and closure_path.exists():
        raise PackageResolutionError("immutable package_closure.json already exists")

    if unresolved and not freeze_missing:
        status = "awaiting_materialization"
        frozen = False
        closure_digest: str | None = None
    else:
        status = "partial" if unresolved else "resolved"
        frozen = True
        try:
            write_immutable_bytes(closure_path, closure_bytes, read_only=True)
        except (FileExistsError, ValueError) as exc:
            raise PackageResolutionError("immutable package_closure.json already exists") from exc
        closure_digest = bytes_sha256(closure_bytes)

    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "frozen": frozen,
        "canonical_ids": list(requested),
        "resolved": ordered_packages,
        "unresolved_canonical_ids": list(unresolved),
        "package_closure_sha256": closure_digest,
    }
    try:
        atomic_write_json(report_path, report)
    except ValueError as exc:
        raise PackageResolutionError(str(exc)) from exc
    return report


def materialize_runtime_skills(
    runtime_skills_root: str | Path,
    resolved_packages: Sequence[ResolvedPackage],
) -> RuntimeSkillsArtifact:
    """Atomically copy verified packages under their canonical runtime names."""

    packages = _validated_resolved_packages(resolved_packages)
    canonical_ids = [item.canonical_id for item in packages]
    if len(canonical_ids) != len(set(canonical_ids)):
        raise ValueError("resolved packages contain duplicate canonical IDs")
    runtime_names = tuple(
        canonical_runtime_folder(
            item.canonical_id,
            label="resolved package canonical ID",
        )
        for item in packages
    )
    if len(runtime_names) != len(set(runtime_names)):
        raise ValueError("resolved packages contain duplicate runtime directory names")

    for package in packages:
        _verify_package_before_materialization(package)

    target = Path(runtime_skills_root).expanduser()
    if target.is_symlink():
        raise PackageIntegrityError(f"runtime skills root may not be a symlink: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    parent = target.parent.resolve()
    if target.exists():
        if not target.is_dir() or any(target.iterdir()):
            raise FileExistsError(f"runtime skills root must be absent or empty: {target}")
        target.rmdir()

    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=parent))
    try:
        for package, runtime_name in zip(packages, runtime_names, strict=True):
            _verify_package_before_materialization(package)
            destination = staging / runtime_name
            shutil.copytree(package.path, destination, copy_function=shutil.copy2)
            if package_tree_sha256(destination) != package.package_sha256:
                raise PackageIntegrityError(
                    f"package tree digest mismatch after materialization: {package.canonical_id}"
                )
        staging.replace(target)
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    return RuntimeSkillsArtifact(
        root=target.resolve(),
        runtime_names=runtime_names,
        packages=packages,
    )


def package_tree_sha256(package_root: str | Path) -> str:
    """Return the versioned formal package-tree digest.

    The SHA-256 byte stream starts with ``skillsbench-package-tree-v1\\0``.
    It then contains a root record followed by every descendant sorted by its
    UTF-8 POSIX relative path.  Each record is encoded as
    ``kind\\0git_mode\\0path\\0``; regular-file records additionally append
    the fixed 32-byte SHA-256 of the file content and a trailing NUL.  The root
    record fields are kind ``root``, mode ``040755``, and path ``.``.
    Descendant kinds are ``dir`` and ``file``, with modes ``040755``,
    ``100644``, or ``100755``.

    Package roots and directories must be exactly 0755; regular files must be
    exactly 0644 or 0755.  Symlinks and all other entry kinds are rejected.
    The digest intentionally excludes mtime, uid, and gid.
    """

    root = Path(package_root)
    root_descriptor = _open_tree_root(root)
    try:
        root_stat = os.fstat(root_descriptor)
        root_kind, root_mode_token = _tree_entry_metadata(
            root,
            root_stat.st_mode,
            is_root=True,
        )
        entries = _tree_descendants_from_descriptor(root_descriptor, root)
        _validate_tree_root_identity(root, root_stat)
    finally:
        os.close(root_descriptor)

    digest = hashlib.sha256()
    digest.update(PACKAGE_TREE_DIGEST_DOMAIN)
    digest.update(_tree_digest_record(root_kind, root_mode_token, b"."))
    for relative, kind, mode_token, content_digest in entries:
        digest.update(
            _tree_digest_record(
                kind,
                mode_token,
                relative,
                content_digest=content_digest,
            )
        )
    return f"sha256:{digest.hexdigest()}"


def _verify_package_before_materialization(package: ResolvedPackage) -> None:
    try:
        actual_digest = package_tree_sha256(package.path)
    except PackageResolutionError as exc:
        raise PackageIntegrityError(
            f"package tree validation failed before materialization: {package.canonical_id}"
        ) from exc
    if actual_digest != package.package_sha256:
        raise PackageIntegrityError(
            f"package tree digest mismatch before materialization: {package.canonical_id}"
        )


def _open_tree_root(root: Path) -> int:
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW
    try:
        return os.open(root, flags)
    except OSError as exc:
        try:
            mode = _tree_lstat(root)
        except PackageResolutionError:
            raise PackageResolutionError(f"package tree is missing: {root}") from exc
        if stat.S_ISLNK(mode):
            raise PackageIntegrityError(f"package tree contains a symlink: {root}") from exc
        if not stat.S_ISDIR(mode):
            raise PackageResolutionError(f"package tree is missing: {root}") from exc
        raise PackageResolutionError(f"cannot open package tree directory: {root}") from exc


def _validate_tree_root_identity(root: Path, opened: os.stat_result) -> None:
    try:
        current = os.stat(root, follow_symlinks=False)
    except OSError as exc:
        raise PackageIntegrityError(f"package tree root changed during digest: {root}") from exc
    if not stat.S_ISDIR(current.st_mode) or _tree_stat_identity(current) != _tree_stat_identity(
        opened
    ):
        raise PackageIntegrityError(f"package tree root changed during digest: {root}")


def _tree_descendants_from_descriptor(
    root_descriptor: int,
    root: Path,
) -> list[tuple[bytes, bytes, bytes, bytes | None]]:
    entries: list[tuple[bytes, bytes, bytes, bytes | None]] = []

    def visit(directory_descriptor: int, relative_parent: bytes) -> None:
        before = _tree_directory_snapshot(directory_descriptor, root, relative_parent)
        for name, encoded_name, expected_identity in before:
            relative = (
                encoded_name if not relative_parent else relative_parent + b"/" + encoded_name
            )
            display_path = root / relative.decode("utf-8", errors="strict")
            child_descriptor, mode = _open_tree_child(
                directory_descriptor,
                name,
                display_path,
                expected_identity,
            )
            try:
                kind, mode_token = _tree_entry_metadata(
                    display_path,
                    mode,
                    is_root=False,
                )
                content_digest: bytes | None = None
                if kind == b"file":
                    content_digest = _tree_file_digest(child_descriptor, display_path)
                entries.append((relative, kind, mode_token, content_digest))
                if kind == b"dir":
                    visit(child_descriptor, relative)
            finally:
                os.close(child_descriptor)
        try:
            after = _tree_directory_snapshot(directory_descriptor, root, relative_parent)
        except PackageResolutionError as exc:
            raise PackageIntegrityError(
                f"package tree directory changed during digest: {root}"
            ) from exc
        if after != before:
            raise PackageIntegrityError(f"package tree directory changed during digest: {root}")

    visit(root_descriptor, b"")
    entries.sort(key=lambda item: item[0])
    return entries


def _open_tree_child(
    directory_descriptor: int,
    name: str,
    display_path: Path,
    expected_identity: tuple[int, int, int, int, int, int, int],
) -> tuple[int, int]:
    try:
        before = os.stat(name, dir_fd=directory_descriptor, follow_symlinks=False)
    except FileNotFoundError as exc:
        raise PackageResolutionError(f"package tree is missing: {display_path}") from exc
    except OSError as exc:
        raise PackageResolutionError(f"cannot inspect package tree entry: {display_path}") from exc
    if _tree_stat_identity(before) != expected_identity:
        raise PackageIntegrityError(f"package tree entry changed while opening: {display_path}")
    kind, _mode_token = _tree_entry_metadata(display_path, before.st_mode, is_root=False)
    flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW
    if kind == b"dir":
        flags |= os.O_DIRECTORY
    try:
        descriptor = os.open(name, flags, dir_fd=directory_descriptor)
    except OSError as exc:
        raise PackageIntegrityError(
            f"package tree entry changed while opening: {display_path}"
        ) from exc
    try:
        after = os.fstat(descriptor)
        if _tree_stat_identity(after) != expected_identity:
            raise PackageIntegrityError(f"package tree entry changed while opening: {display_path}")
        _tree_entry_metadata(display_path, after.st_mode, is_root=False)
        return descriptor, after.st_mode
    except BaseException:
        os.close(descriptor)
        raise


def _tree_directory_snapshot(
    directory_descriptor: int,
    root: Path,
    relative_parent: bytes,
) -> tuple[tuple[str, bytes, tuple[int, int, int, int, int, int, int]], ...]:
    try:
        with os.scandir(directory_descriptor) as children:
            names = [child.name for child in children]
    except OSError as exc:
        raise PackageResolutionError(f"cannot inspect package tree directory: {root}") from exc
    snapshot: list[tuple[str, bytes, tuple[int, int, int, int, int, int, int]]] = []
    for name in names:
        try:
            encoded_name = name.encode("utf-8", errors="strict")
        except UnicodeEncodeError as exc:
            raise PackageIntegrityError(
                f"package tree path is not valid UTF-8 relative text: {root / name}"
            ) from exc
        relative = encoded_name if not relative_parent else relative_parent + b"/" + encoded_name
        display_path = root / relative.decode("utf-8", errors="strict")
        try:
            entry_stat = os.stat(name, dir_fd=directory_descriptor, follow_symlinks=False)
        except OSError as exc:
            raise PackageResolutionError(
                f"cannot inspect package tree entry: {display_path}"
            ) from exc
        _tree_entry_metadata(display_path, entry_stat.st_mode, is_root=False)
        snapshot.append((name, encoded_name, _tree_stat_identity(entry_stat)))
    snapshot.sort(key=lambda item: item[1])
    return tuple(snapshot)


def _tree_stat_identity(value: os.stat_result) -> tuple[int, int, int, int, int, int, int]:
    return (
        value.st_dev,
        value.st_ino,
        stat.S_IFMT(value.st_mode),
        stat.S_IMODE(value.st_mode),
        value.st_size,
        value.st_mtime_ns,
        value.st_ctime_ns,
    )


def _tree_file_digest(descriptor: int, path: Path) -> bytes:
    digest = hashlib.sha256()
    try:
        os.lseek(descriptor, 0, os.SEEK_SET)
        while chunk := os.read(descriptor, 1024 * 1024):
            digest.update(chunk)
    except OSError as exc:
        raise PackageResolutionError(f"cannot read package tree file: {path}") from exc
    return digest.digest()


def _tree_lstat(path: Path) -> int:
    try:
        return path.lstat().st_mode
    except FileNotFoundError as exc:
        raise PackageResolutionError(f"package tree is missing: {path}") from exc
    except OSError as exc:
        raise PackageResolutionError(f"cannot inspect package tree entry: {path}") from exc


def _tree_entry_metadata(
    path: Path,
    mode: int,
    *,
    is_root: bool,
) -> tuple[bytes, bytes]:
    permissions = stat.S_IMODE(mode)
    if stat.S_ISLNK(mode):
        raise PackageIntegrityError(f"package tree contains a symlink: {path}")
    if stat.S_ISDIR(mode):
        if permissions != 0o755:
            raise PackageIntegrityError(
                f"package tree directory has non-canonical mode {permissions:04o}: {path}"
            )
        return (b"root" if is_root else b"dir", b"040755")
    if is_root:
        raise PackageResolutionError(f"package tree is missing: {path}")
    if stat.S_ISREG(mode):
        if permissions == 0o644:
            return b"file", b"100644"
        if permissions == 0o755:
            return b"file", b"100755"
        raise PackageIntegrityError(
            f"package tree file has non-canonical mode {permissions:04o}: {path}"
        )
    raise PackageIntegrityError(f"package tree contains a non-regular entry: {path}")


def _tree_digest_record(
    kind: bytes,
    mode: bytes,
    relative_path: bytes,
    *,
    content_digest: bytes | None = None,
) -> bytes:
    record = kind + b"\0" + mode + b"\0" + relative_path + b"\0"
    if content_digest is not None:
        record += content_digest + b"\0"
    return record


def validate_closure_package_record(
    value: Any,
    *,
    label: str = "closure package record",
) -> dict[str, str]:
    """Validate and return one exact immutable package provenance record."""

    if not isinstance(value, dict) or set(value) != _CLOSURE_RECORD_FIELDS:
        raise ValueError(f"{label} must use the exact closure record schema")
    canonical_id = validate_canonical_id(
        value["canonical_id"],
        label=f"{label} canonical ID",
    )
    folder_name = _runtime_folder(
        canonical_id,
        value["folder_name"],
        label=label,
    )
    name = _text(value["name"], f"{label} name")
    if name != _canonical_name_from_runtime_folder(folder_name):
        raise ValueError(f"{label} name must exactly match its canonical Skill ID")
    repository = _text(value["repository"], f"{label} repository")
    commit = _git_commit(value["commit"], f"{label} commit")
    source_path = _relative_path(
        value["source_path"],
        f"{label} source_path",
    ).as_posix()
    relative_local_path = _relative_path(
        value["relative_local_path"],
        f"{label} relative_local_path",
    ).as_posix()
    expected_local_path = (PurePosixPath("skills") / folder_name).as_posix()
    if relative_local_path != expected_local_path:
        raise ValueError(f"{label} relative_local_path must use the canonical runtime folder")
    skill_md_sha256 = _prefixed_digest(
        value["skill_md_sha256"],
        f"{label} skill_md_sha256",
    )
    tree_sha256 = _prefixed_digest(
        value["tree_sha256"],
        f"{label} tree_sha256",
    )
    return {
        "canonical_id": canonical_id,
        "folder_name": folder_name,
        "name": name,
        "repository": repository,
        "commit": commit,
        "source_path": source_path,
        "relative_local_path": relative_local_path,
        "skill_md_sha256": skill_md_sha256,
        "tree_sha256": tree_sha256,
    }


def _locate_catalog(root: Path) -> Path:
    candidate = root / "catalog.jsonl"
    candidate_stat = _lstat_or_missing(candidate, "package catalog")
    if candidate_stat is not None:
        if stat.S_ISLNK(candidate_stat.st_mode):
            raise PackageIntegrityError(f"package catalog may not be a symlink: {candidate}")
        if not stat.S_ISREG(candidate_stat.st_mode):
            raise PackageIntegrityError(
                f"package catalog is not a private regular file: {candidate}"
            )
        return candidate
    raise FileNotFoundError(f"formal package catalog.jsonl does not exist under: {root}")


def _parse_catalog_record(
    payload: Any,
    line_number: int,
) -> PackageRecord:
    required = {
        "canonical_id",
        "repository",
        "commit",
        "source_path",
        "relative_local_path",
        "skill_md_sha256",
        "tree_sha256",
    }
    optional = {"name", "folder_name"}
    if (
        not isinstance(payload, dict)
        or not required <= set(payload)
        or set(payload) - required - optional
    ):
        raise ValueError(
            f"formal package catalog line {line_number} must use exact provenance fields"
        )
    values = {
        field: (
            payload[field]
            if field == "canonical_id"
            else _text(payload[field], f"catalog line {line_number} {field}")
        )
        for field in required
    }
    canonical_id = values["canonical_id"]
    try:
        runtime_folder = canonical_runtime_folder(
            canonical_id,
            label=f"catalog line {line_number} canonical ID",
        )
    except ValueError as exc:
        raise ValueError(
            f"catalog line {line_number} has an invalid canonical Skill ID or runtime folder"
        ) from exc
    folder_name = _text(
        payload.get("folder_name", runtime_folder),
        f"catalog line {line_number} folder_name",
    )
    if folder_name != runtime_folder:
        raise ValueError(f"catalog line {line_number} folder_name must match canonical ID")
    canonical_name = _canonical_name_from_runtime_folder(runtime_folder)
    name = _text(
        payload.get("name", canonical_name),
        f"catalog line {line_number} name",
    )
    if name != canonical_name:
        raise ValueError(
            f"formal package catalog line {line_number} name must exactly match canonical ID"
        )
    package_path = _relative_path(
        values["relative_local_path"],
        f"catalog line {line_number} package_path",
    )
    if package_path != PurePosixPath("skills") / folder_name:
        raise ValueError(
            f"formal package catalog line {line_number} path must use the canonical runtime folder"
        )
    skill_path = package_path / "SKILL.md"
    repository = values["repository"]
    commit = _git_commit(
        values["commit"],
        f"formal package catalog line {line_number} commit",
    )
    source_path = _relative_path(
        values["source_path"],
        f"formal package catalog line {line_number} source_path",
    ).as_posix()
    return PackageRecord(
        canonical_id=canonical_id,
        name=name,
        folder_name=folder_name,
        package_path=package_path.as_posix(),
        skill_path=skill_path.as_posix(),
        skill_md_sha256=normalize_sha256(values["skill_md_sha256"], "catalog SKILL.md digest"),
        package_sha256=normalize_sha256(
            values["tree_sha256"],
            "catalog package digest",
        ),
        repository=repository,
        commit=commit,
        source_path=source_path,
    )


def _canonical_ids(
    values: Sequence[str],
    *,
    catalog: PackageCatalog | None = None,
) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError("canonical IDs must be a sequence of strings")
    result: list[str] = []
    aliases = (
        {item.name for item in catalog.records} | {item.folder_name for item in catalog.records}
        if catalog is not None
        else set()
    )
    for item in values:
        try:
            result.append(validate_canonical_id(item, label="canonical ID"))
        except ValueError as exc:
            if catalog is not None:
                if isinstance(item, str) and (item in aliases or not item.startswith("skill:")):
                    raise PackageResolutionError(
                        f"package resolution requires an exact canonical ID, not a name: {item}"
                    ) from exc
                raise PackageResolutionError(f"invalid package canonical ID: {item}") from exc
            raise
    validated = tuple(result)
    if len(validated) != len(set(validated)):
        raise ValueError("canonical IDs contain duplicates")
    return validated


def _validated_resolved_packages(
    values: Sequence[ResolvedPackage],
) -> tuple[ResolvedPackage, ...]:
    packages = tuple(values)
    if any(not isinstance(item, ResolvedPackage) for item in packages):
        raise TypeError("resolved_packages must contain ResolvedPackage values")
    for item in packages:
        _runtime_folder(
            item.canonical_id,
            item.folder_name,
            label="resolved package",
        )
    return packages


def _runtime_folder(canonical_id: Any, folder_name: Any, *, label: str) -> str:
    expected = canonical_runtime_folder(
        canonical_id,
        label=f"{label} canonical ID",
    )
    if not isinstance(folder_name, str) or folder_name != expected:
        raise ValueError(f"{label} runtime folder must match its canonical Skill ID")
    return expected


def _canonical_name_from_runtime_folder(folder_name: str) -> str:
    return folder_name.rpartition("-")[0]


def _relative_path(value: Any, label: str) -> PurePosixPath:
    text = _text(value, label)
    path = PurePosixPath(text)
    if path.is_absolute() or ".." in path.parts or "." in path.parts or text != path.as_posix():
        raise ValueError(f"{label} must be a normalized relative path")
    return path


def _within(root: Path, path: Path, label: str) -> Path:
    resolved_root = root.resolve()
    resolved_path = path.resolve()
    try:
        resolved_path.relative_to(resolved_root)
    except ValueError as exc:
        raise PackageIntegrityError(f"{label} escapes its root") from exc
    return resolved_path


def _lstat_or_missing(path: Path, label: str) -> os.stat_result | None:
    try:
        return os.stat(path, follow_symlinks=False)
    except OSError as exc:
        if exc.errno == errno.ENOENT:
            return None
        raise PackageIntegrityError(f"cannot inspect {label}: {path}") from exc


def _reject_path_component_symlinks(root: Path, relative_path: str, label: str) -> None:
    cursor = root
    for part in PurePosixPath(relative_path).parts:
        cursor /= part
        if cursor.is_symlink():
            raise PackageIntegrityError(f"{label} contains a symlink: {cursor}")


def _read_catalog_snapshot(
    path: Path,
) -> tuple[str, tuple[int, int, int, int, int, int, int], str]:
    flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise PackageIntegrityError(f"package catalog is missing or invalid: {path}") from exc
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise PackageIntegrityError(f"package catalog is not a private regular file: {path}")
        chunks: list[bytes] = []
        while chunk := os.read(descriptor, 1024 * 1024):
            chunks.append(chunk)
        encoded = b"".join(chunks)
        after = os.fstat(descriptor)
        try:
            named = os.stat(path, follow_symlinks=False)
        except OSError as exc:
            raise PackageIntegrityError(
                f"package catalog changed while being read: {path}"
            ) from exc
        identity = _tree_stat_identity(before)
        if (
            before.st_nlink != 1
            or after.st_nlink != 1
            or named.st_nlink != 1
            or not stat.S_ISREG(named.st_mode)
            or _tree_stat_identity(after) != identity
            or _tree_stat_identity(named) != identity
        ):
            raise PackageIntegrityError(f"package catalog changed while being read: {path}")
    except OSError as exc:
        raise PackageIntegrityError(f"cannot read package catalog: {path}") from exc
    finally:
        os.close(descriptor)
    try:
        text = encoded.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise ValueError(f"cannot read package catalog: {path}") from exc
    return text, identity, bytes_sha256(encoded)


def _validate_package_catalog_snapshot(
    path: Path,
    expected_identity: tuple[int, int, int, int, int, int, int],
    expected_sha256: str,
) -> None:
    try:
        _, current_identity, current_sha256 = _read_catalog_snapshot(path)
    except (OSError, ValueError, PackageIntegrityError) as exc:
        raise PackageIntegrityError(f"package catalog changed after loading: {path}") from exc
    if current_identity != expected_identity or current_sha256 != expected_sha256:
        raise PackageIntegrityError(f"package catalog changed after loading: {path}")


def _package_store_identity(root: Path) -> tuple[int, int]:
    try:
        root_stat = os.stat(root, follow_symlinks=False)
    except OSError as exc:
        raise PackageIntegrityError(f"package store root is missing or invalid: {root}") from exc
    if not stat.S_ISDIR(root_stat.st_mode):
        raise PackageIntegrityError(f"package store root is not a directory: {root}")
    return root_stat.st_dev, root_stat.st_ino


def _validate_package_store_identity(root: Path, expected: tuple[int, int]) -> None:
    if _package_store_identity(root) != expected:
        raise PackageIntegrityError(f"package store root identity changed: {root}")


def normalize_sha256(value: Any, label: str) -> str:
    """Graph and catalog entries may omit the prefix required by the frozen closure."""
    text = _text(value, label)
    digest = text if text.startswith("sha256:") else f"sha256:{text}"
    if not is_sha256_digest(digest):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return digest


def _prefixed_digest(value: Any, label: str) -> str:
    text = _text(value, label)
    if not text.startswith("sha256:"):
        raise ValueError(f"{label} must be a sha256: lowercase SHA-256 digest")
    return normalize_sha256(text, label)


def _git_commit(value: Any, label: str) -> str:
    text = _text(value, label)
    if len(text) != 40 or any(character not in "0123456789abcdef" for character in text):
        raise ValueError(f"{label} must be a 40-character lowercase Git SHA")
    return text


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{label} must be a non-empty, trimmed string")
    try:
        value.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{label} must be valid UTF-8 text") from exc
    return value


__all__ = [
    "PACKAGE_TREE_DIGEST_DOMAIN",
    "PackageCatalog",
    "PackageIntegrityError",
    "PackageRecord",
    "PackageResolutionBatch",
    "PackageResolutionError",
    "ResolvedPackage",
    "RuntimeSkillsArtifact",
    "load_package_catalog",
    "materialize_runtime_skills",
    "normalize_sha256",
    "package_tree_sha256",
    "resolve_package_batch",
    "resolve_packages",
    "validate_closure_package_record",
    "write_closure_report",
]

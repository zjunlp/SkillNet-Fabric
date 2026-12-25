from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import stat
from collections.abc import Iterable, Mapping
from contextlib import suppress
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO


def is_sha256_digest(value: object) -> bool:
    """Check the prefixed lowercase digest used in artifact manifests."""
    return isinstance(value, str) and re.fullmatch(r"sha256:[0-9a-f]{64}", value) is not None


def bytes_sha256(data: bytes) -> str:
    return f"sha256:{hashlib.sha256(data).hexdigest()}"


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def canonical_json_sha256(value: Any) -> str:
    return bytes_sha256(canonical_json_bytes(value))


def json_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")


def file_sha256(path: str | Path) -> str:
    target = Path(path)
    digest = hashlib.sha256()
    descriptor = _open_regular_file(target, label="artifact")
    try:
        with os.fdopen(descriptor, "rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as exc:
        raise ValueError(f"cannot read artifact: {target}") from exc
    return f"sha256:{digest.hexdigest()}"


def file_sha256_hex(path: str | Path) -> str:
    """Return a raw lowercase SHA-256 digest for one regular file."""

    return file_sha256(path).removeprefix("sha256:")


def tree_file_digests(
    roots: str | Path | Mapping[str, str | Path],
) -> tuple[dict[str, str], ...]:
    """Return deterministic logical paths and raw file digests for directory trees."""

    def onerror(error: OSError) -> None:
        raise error

    named_roots: list[tuple[str, Path]] = []
    if isinstance(roots, Mapping):
        for label, raw_root in sorted(roots.items()):
            logical = PurePosixPath(label)
            if (
                not isinstance(label, str)
                or not label
                or logical.is_absolute()
                or ".." in logical.parts
            ):
                raise ValueError("tree labels must be non-empty relative POSIX paths")
            named_roots.append((logical.as_posix(), Path(raw_root).expanduser().absolute()))
    else:
        named_roots.append(("", Path(roots).expanduser().absolute()))

    records: list[dict[str, str]] = []
    for label, root in named_roots:
        if root.is_symlink() or not root.is_dir():
            raise ValueError(f"tree root must be a regular directory: {root}")
        for directory, directory_names, file_names in os.walk(root, onerror=onerror):
            directory_names.sort()
            file_names.sort()
            directory_path = Path(directory)
            for name in directory_names:
                if (directory_path / name).is_symlink():
                    raise ValueError("tree may not contain symlinked directories")
            for name in file_names:
                child = directory_path / name
                relative = child.relative_to(root).as_posix()
                logical_path = f"{label}/{relative}" if label else relative
                records.append(
                    {
                        "path": logical_path,
                        "sha256": file_sha256_hex(child),
                    }
                )
    return tuple(sorted(records, key=lambda record: record["path"]))


def tree_sha256_hex(roots: str | Path | Mapping[str, str | Path]) -> str:
    """Hash a tree from its sorted logical file paths and file content digests."""

    return hashlib.sha256(canonical_json_bytes(list(tree_file_digests(roots)))).hexdigest()


def read_regular_bytes(path: str | Path, *, label: str = "artifact") -> bytes:
    target = Path(path)
    descriptor = _open_regular_file(target, label=label)
    chunks: list[bytes] = []
    try:
        while chunk := os.read(descriptor, 1024 * 1024):
            chunks.append(chunk)
    finally:
        os.close(descriptor)
    return b"".join(chunks)


def strict_json_loads(text: str, *, label: str) -> Any:
    def object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        for key, value in pairs:
            if key in payload:
                raise ValueError(f"{label} contains duplicate key {key!r}")
            payload[key] = value
        return payload

    def reject_constant(constant: str) -> Any:
        raise ValueError(f"{label} contains non-finite number {constant}")

    try:
        return json.loads(
            text,
            object_pairs_hook=object_pairs,
            parse_constant=reject_constant,
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} is not valid JSON") from exc


def read_json_object(path: str | Path, *, label: str) -> dict[str, Any]:
    target = Path(path)
    try:
        text = read_regular_bytes(target, label=label).decode("utf-8")
        payload = strict_json_loads(text, label=label)
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"cannot read {label}: {target}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must be a JSON object")
    return payload


def iter_jsonl(path: str | Path, *, label: str) -> Iterable[dict[str, Any]]:
    target = Path(path)
    descriptor = _open_regular_file(target, label=label)
    try:
        with os.fdopen(descriptor, "r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    raise ValueError(f"{label} contains blank line {line_number}")
                payload = strict_json_loads(
                    line,
                    label=f"{label} line {line_number}",
                )
                if not isinstance(payload, dict):
                    raise ValueError(f"{label} line {line_number} must be an object")
                yield payload
    except UnicodeError as exc:
        raise ValueError(f"{label} is not valid UTF-8") from exc
    except OSError as exc:
        raise ValueError(f"cannot read {label}: {target}") from exc


def atomic_write_json(path: str | Path, payload: Any) -> None:
    _atomic_write(Path(path), (json_bytes(payload),))


def atomic_write_jsonl(path: str | Path, rows: Iterable[Any]) -> None:
    def encoded_rows() -> Iterable[bytes]:
        for row in rows:
            yield canonical_json_bytes(row) + b"\n"

    _atomic_write(Path(path), encoded_rows())


def atomic_write_bytes(path: str | Path, data: bytes) -> None:
    if not isinstance(data, bytes):
        raise TypeError("artifact data must be bytes")
    _atomic_write(Path(path), (data,))


def atomic_write_text(path: str | Path, text: str) -> None:
    if not isinstance(text, str):
        raise TypeError("artifact text must be a string")
    atomic_write_bytes(path, text.encode("utf-8"))


def write_immutable_bytes(path: str | Path, data: bytes, *, read_only: bool = False) -> bool:
    """Publish once, returning False for an identical file without rewriting it."""

    if not isinstance(data, bytes):
        raise TypeError("artifact data must be bytes")
    target = Path(path)
    parent_descriptor, name = open_parent_directory(target, create_mode=0o755)
    temporary_name: str | None = None

    def check_existing() -> None:
        descriptor = _open_regular_at(parent_descriptor, name, label="immutable artifact")
        with os.fdopen(descriptor, "rb") as stream:
            if stream.read() != data:
                raise FileExistsError(f"immutable artifact differs: {target}")

    try:
        try:
            check_existing()
        except FileNotFoundError:
            pass
        else:
            return False
        descriptor, temporary_name = _create_temporary(parent_descriptor, name)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            if read_only:
                os.fchmod(stream.fileno(), 0o444)
            os.fsync(stream.fileno())
        try:
            os.link(
                temporary_name,
                name,
                src_dir_fd=parent_descriptor,
                dst_dir_fd=parent_descriptor,
            )
        except FileExistsError:
            check_existing()
            return False
        os.fsync(parent_descriptor)
        return True
    finally:
        if temporary_name is not None:
            with suppress(FileNotFoundError):
                os.unlink(temporary_name, dir_fd=parent_descriptor)
        os.close(parent_descriptor)


def _atomic_write(target: Path, chunks: Iterable[bytes]) -> None:
    parent_descriptor, name = open_parent_directory(target, create_mode=0o755)
    temporary_name: str | None = None
    try:
        with suppress(FileNotFoundError):
            existing = _open_regular_at(parent_descriptor, name, label=f"artifact target {target}")
            os.close(existing)
        descriptor, temporary_name = _create_temporary(parent_descriptor, name)
        with os.fdopen(descriptor, "wb") as stream:
            _write_chunks(stream, chunks)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(
            temporary_name,
            name,
            src_dir_fd=parent_descriptor,
            dst_dir_fd=parent_descriptor,
        )
        os.fsync(parent_descriptor)
    finally:
        if temporary_name is not None:
            with suppress(FileNotFoundError):
                os.unlink(temporary_name, dir_fd=parent_descriptor)
        os.close(parent_descriptor)


def _write_chunks(stream: BinaryIO, chunks: Iterable[bytes]) -> None:
    for chunk in chunks:
        stream.write(chunk)


def _open_regular_file(target: Path, *, label: str) -> int:
    parent_descriptor, name = open_parent_directory(target)
    try:
        return _open_regular_at(parent_descriptor, name, label=label)
    finally:
        os.close(parent_descriptor)


def _open_regular_at(parent_descriptor: int, name: str, *, label: str) -> int:
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        descriptor = os.open(name, flags, dir_fd=parent_descriptor)
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise ValueError(f"{label} must be a regular file without symlinks") from exc
    if not stat.S_ISREG(os.fstat(descriptor).st_mode):
        os.close(descriptor)
        raise ValueError(f"{label} must be a regular file")
    return descriptor


def open_parent_directory(target: Path, *, create_mode: int | None = None) -> tuple[int, str]:
    """Return a parent fd owned by the caller and the file name, without following links.

    Missing directories are created only when a mode is supplied.
    """
    absolute = target.expanduser().absolute()
    if not absolute.name:
        raise ValueError(f"artifact target must name a file: {target}")
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(absolute.anchor, flags)
    cursor = Path(absolute.anchor)
    try:
        for component in absolute.parent.parts[1:]:
            cursor /= component
            try:
                child_descriptor = os.open(component, flags, dir_fd=descriptor)
            except FileNotFoundError:
                if create_mode is None:
                    raise
                with suppress(FileExistsError):
                    os.mkdir(component, mode=create_mode, dir_fd=descriptor)
                child_descriptor = os.open(component, flags, dir_fd=descriptor)
            except OSError as exc:
                raise ValueError(
                    f"artifact parent may not contain symlinks or non-directories: {cursor}"
                ) from exc
            os.close(descriptor)
            descriptor = child_descriptor
        return descriptor, absolute.name
    except BaseException:
        os.close(descriptor)
        raise


def _create_temporary(parent_descriptor: int, name: str) -> tuple[int, str]:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    for _ in range(100):
        candidate = f".{name}.{secrets.token_hex(8)}.tmp"
        try:
            return os.open(candidate, flags, 0o600, dir_fd=parent_descriptor), candidate
        except FileExistsError:
            continue
    raise FileExistsError(f"cannot allocate temporary artifact beside {name}")

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Literal

_SAFE_COMPONENT = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?")


def require_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value.strip()


def require_safe_component(value: Any, label: str) -> str:
    text = require_text(value, label)
    if _SAFE_COMPONENT.fullmatch(text) is None:
        raise ValueError(f"{label} must be a safe path component")
    return text


def require_integer(
    value: Any,
    label: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"{label} must be at least {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{label} must be at most {maximum}")
    return value


def require_number(
    value: Any,
    label: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    resolved = float(value)
    if not math.isfinite(resolved):
        raise ValueError(f"{label} must be a finite number")
    if minimum is not None and resolved < minimum:
        raise ValueError(f"{label} must be at least {minimum}")
    if maximum is not None and resolved > maximum:
        raise ValueError(f"{label} must be at most {maximum}")
    return resolved


def resolve_path(
    value: str | Path,
    label: str,
    *,
    base: str | Path | None = None,
    must_exist: bool = False,
    kind: Literal["file", "directory"] | None = None,
    allow_symlink: bool = False,
) -> Path:
    if kind not in {None, "file", "directory"}:
        raise ValueError(f"{label} has an unsupported path kind: {kind}")
    try:
        path = Path(value).expanduser()
    except TypeError as error:
        raise ValueError(f"{label} must be a path") from error
    if not path.is_absolute() and base is not None:
        path = Path(base).expanduser() / path
    if not allow_symlink:
        reject_symlink_components(path, label)
    resolved = path.resolve()
    if must_exist and not resolved.exists():
        raise ValueError(f"{label} does not exist: {resolved}")
    if kind == "file" and not resolved.is_file():
        raise ValueError(f"{label} must be a file: {resolved}")
    if kind == "directory" and not resolved.is_dir():
        raise ValueError(f"{label} must be a directory: {resolved}")
    return resolved


def reject_symlink_components(path: str | Path, label: str) -> None:
    cursor = Path(path)
    while True:
        if cursor.is_symlink():
            raise ValueError(f"{label} path may not contain a symlink: {cursor}")
        parent = cursor.parent
        if parent == cursor:
            return
        cursor = parent

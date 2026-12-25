"""Safe, deterministic artifact I/O for SkillRouter runs."""

from __future__ import annotations

import math
import os
import re
import stat
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from skillfabric_experiments.core.artifacts import (
    atomic_write_bytes,
    atomic_write_jsonl,
    canonical_json_bytes,
    open_parent_directory,
    read_regular_bytes,
)
from skillfabric_experiments.skillrouter.data import strict_json_loads
from skillfabric_experiments.skillrouter.models import TerminalResult

_REDACTED = "[REDACTED]"
_REDACTED_PATH = "[REDACTED_PATH]"
_SECRET_ASSIGNMENT = re.compile(
    r"(?i)\b("
    r"[A-Za-z0-9_]*(?:api_?key|token|password|passwd|secret|authorization|credential)"
    r"[A-Za-z0-9_]*"
    r")\s*[:=]\s*"
    r"(?:(?:Basic|Bearer)\s+[^\s,;]+|\"[^\"\r\n]*\"|'[^'\r\n]*'|[^\s,;]+)"
)
_BEARER_TOKEN = re.compile(r"(?i)\bBearer\s+[^\s,;]+")
_OPENAI_TOKEN = re.compile(r"(?i)(?<![A-Za-z0-9])sk-[A-Za-z0-9][A-Za-z0-9._-]*")
_WINDOWS_ABSOLUTE_PATH = re.compile(r"(?i)(?<![A-Za-z0-9_])[A-Z]:[\\/][^\s<>\"'|,;]+")
_WINDOWS_UNC_PATH = re.compile(r"(?<![A-Za-z0-9_:/\\])\\\\[^\\\s<>\"'|,;]+\\[^\s<>\"'|,;]+")
_FILE_URI_PATH = re.compile(r"(?i)(?<![A-Za-z0-9+.-])file:///[^\s<>\"'|,;]+")
_POSIX_ABSOLUTE_PATH = re.compile(r"(?<!\[REDACTED_PATH\])(?<![A-Za-z0-9_/\\])/(?!/)[^\s<>\"'|,;]+")
_DOTENV_PATH = re.compile(
    r"(?i)(?<![A-Za-z0-9_.-])"
    r"(?:[A-Za-z0-9_.-]+[\\/])*\.env(?:\.[A-Za-z0-9_.-]+)?"
    r"(?![A-Za-z0-9_.-])"
)
_SENSITIVE_KEYS = {
    "api_key",
    "apikey",
    "auth",
    "authorization",
    "cookie",
    "credential",
    "credentials",
    "key",
    "password",
    "passwd",
    "private_key",
    "secret",
    "set_cookie",
    "token",
}
_SENSITIVE_KEY_SUFFIXES = ("_key", "_password", "_secret", "_token")


def atomic_write_json(path: str | Path, payload: Any) -> None:
    """Write one deterministic UTF-8 JSON document."""

    atomic_write_bytes(path, canonical_json_bytes(payload) + b"\n")


def load_terminal_result(
    path: str | Path,
    *,
    expected_task_id: str | None = None,
    expected_method: str | None = None,
    expected_budget: int | None = None,
    expected_run_id: str | None = None,
) -> TerminalResult:
    """Strictly load one schema-valid terminal checkpoint."""

    target = Path(path)
    payload = strict_json_loads(
        read_regular_bytes(target, label="terminal result").decode("utf-8"),
        label=str(target),
    )
    result = TerminalResult.from_dict(payload)
    expected_fields = (
        ("task_id", result.task_id, expected_task_id),
        ("method", result.method_metadata.method, expected_method),
        ("budget", result.budget, expected_budget),
        ("run_id", result.run_id, expected_run_id),
    )
    for field_name, actual, expected in expected_fields:
        if expected is not None and actual != expected:
            raise ValueError(f"terminal result {field_name} does not match expected value")
    return result


def probe_terminal_result(
    path: str | Path,
    *,
    expected_task_id: str | None = None,
    expected_method: str | None = None,
    expected_budget: int | None = None,
    expected_run_id: str | None = None,
) -> TerminalResult | None:
    """Return a resumable checkpoint, or ``None`` when none is usable."""

    try:
        return load_terminal_result(
            path,
            expected_task_id=expected_task_id,
            expected_method=expected_method,
            expected_budget=expected_budget,
            expected_run_id=expected_run_id,
        )
    except (OSError, UnicodeError, ValueError):
        return None


def sanitize_text(value: str, *, roots: Iterable[str | Path] = ()) -> str:
    """Redact credentials and configured machine-local roots from text."""

    if not isinstance(value, str):
        raise ValueError("value must be text")
    sanitized = _SECRET_ASSIGNMENT.sub(lambda match: f"{match.group(1)}={_REDACTED}", value)
    sanitized = _BEARER_TOKEN.sub(f"Bearer {_REDACTED}", sanitized)
    sanitized = _OPENAI_TOKEN.sub(_REDACTED, sanitized)
    path_values = {_absolute_path(Path.home() / ".codex")}
    for root in roots:
        try:
            path_values.add(_absolute_path(Path(root).expanduser()))
        except TypeError as exc:
            raise ValueError("redaction roots must be paths") from exc
    for machine_path in sorted(path_values, key=len, reverse=True):
        sanitized = sanitized.replace(machine_path, _REDACTED_PATH)
    sanitized = _FILE_URI_PATH.sub(_REDACTED_PATH, sanitized)
    sanitized = _WINDOWS_ABSOLUTE_PATH.sub(_REDACTED_PATH, sanitized)
    sanitized = _WINDOWS_UNC_PATH.sub(_REDACTED_PATH, sanitized)
    sanitized = _POSIX_ABSOLUTE_PATH.sub(_REDACTED_PATH, sanitized)
    return _DOTENV_PATH.sub(_REDACTED_PATH, sanitized)


def sanitize_json(value: Any, *, roots: Iterable[str | Path] = ()) -> Any:
    """Return a redacted, JSON-safe deep copy of a JSON value."""

    root_tuple = tuple(roots)
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("value must be JSON-safe")
        return value
    if isinstance(value, str):
        return sanitize_text(value, roots=root_tuple)
    if isinstance(value, list):
        return [sanitize_json(item, roots=root_tuple) for item in value]
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("JSON object keys must be strings")
            sanitized_key = sanitize_text(key, roots=root_tuple)
            if sanitized_key in result:
                raise ValueError("redaction produces duplicate JSON object keys")
            result[sanitized_key] = (
                _REDACTED if _is_sensitive_key(key) else sanitize_json(item, roots=root_tuple)
            )
        return result
    raise ValueError("value must be JSON-safe")


def append_log_line(
    path: str | Path,
    message: str,
    *,
    roots: Iterable[str | Path] = (),
) -> None:
    """Append one sanitized UTF-8 message to a regular log file."""

    target = Path(path)
    sanitized = sanitize_text(message, roots=roots)
    encoded = (" ".join(sanitized.splitlines()) + "\n").encode("utf-8")
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
    flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    parent_descriptor, name = open_parent_directory(target, create_mode=0o700)
    try:
        try:
            file_descriptor = os.open(name, flags, 0o600, dir_fd=parent_descriptor)
        except OSError as exc:
            raise ValueError(
                f"log target may not be a symlink and must be a regular file: {target}"
            ) from exc
        try:
            if not stat.S_ISREG(os.fstat(file_descriptor).st_mode):
                raise ValueError(f"log target must be a regular file: {target}")
            if os.write(file_descriptor, encoded) != len(encoded):
                raise OSError("incomplete log write")
            os.fsync(file_descriptor)
        finally:
            os.close(file_descriptor)
    finally:
        os.close(parent_descriptor)


def _is_sensitive_key(key: str) -> bool:
    snake_case = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", key)
    normalized = re.sub(r"[^a-z0-9]+", "_", snake_case.casefold()).strip("_")
    return normalized in _SENSITIVE_KEYS or normalized.endswith(_SENSITIVE_KEY_SUFFIXES)


def _absolute_path(path: Path) -> str:
    return str(path.absolute())


__all__ = [
    "append_log_line",
    "atomic_write_json",
    "atomic_write_jsonl",
    "load_terminal_result",
    "probe_terminal_result",
    "read_regular_bytes",
    "sanitize_json",
    "sanitize_text",
]

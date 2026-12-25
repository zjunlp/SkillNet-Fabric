from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from skillfabric_experiments.core.config import is_secret_key

_ASSIGNMENT = re.compile(
    r"\b((?:[A-Za-z0-9_]*API_KEY|[A-Za-z0-9_]*AUTH_TOKEN|"
    r"[A-Za-z0-9_]*PASSWORD|[A-Za-z0-9_]*SECRET))=([^\s]+)",
    re.IGNORECASE,
)
_AUTHORIZATION = re.compile(
    r"(Authorization:\s*Bearer\s+)([A-Za-z0-9._:/+~-]+)",
    re.IGNORECASE,
)
_OPENAI_TOKEN = re.compile(r"\bsk-[A-Za-z0-9._-]+")


def redact_text(value: str, *, roots: Iterable[str | Path] = ()) -> str:
    if not isinstance(value, str):
        raise TypeError("redact_text value must be a string")
    redacted = value
    normalized_roots = sorted(
        {str(Path(root).expanduser()) for root in roots if str(root)},
        key=len,
        reverse=True,
    )
    for root in normalized_roots:
        redacted = redacted.replace(root, "<root>")
    redacted = _AUTHORIZATION.sub(r"\1[redacted]", redacted)
    redacted = _ASSIGNMENT.sub(r"\1=[redacted]", redacted)
    return _OPENAI_TOKEN.sub("[redacted]", redacted)


def redact_json(value: Any, *, roots: Iterable[str | Path] = ()) -> Any:
    normalized_roots = tuple(roots)
    if isinstance(value, Mapping):
        return {
            key: (
                "[redacted]"
                if is_secret_key(str(key).lower())
                else redact_json(nested, roots=normalized_roots)
            )
            for key, nested in value.items()
        }
    if isinstance(value, list):
        return [redact_json(item, roots=normalized_roots) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_json(item, roots=normalized_roots) for item in value)
    if isinstance(value, str):
        return redact_text(value, roots=normalized_roots)
    return value


def safe_error(error: BaseException | str, *, roots: Iterable[str | Path] = ()) -> str:
    message = " ".join(str(error).split())
    if isinstance(error, BaseException):
        name = type(error).__name__
        message = f"{name}: {message}" if message else name
    return redact_text(message, roots=roots)

from __future__ import annotations

import copy
import re
import tomllib
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

_KEY_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*$")
_SECRET_KEYS = frozenset(
    {
        "api_key",
        "auth_token",
        "password",
        "secret",
    }
)
_SECRET_SUFFIXES = (
    "_api_key",
    "_auth_token",
    "_password",
    "_secret",
)


class ConfigError(ValueError):
    """Raised when experiment configuration cannot be resolved safely."""


def load_config(
    profiles: Sequence[str | Path],
    *,
    overrides: Iterable[str] = (),
) -> dict[str, Any]:
    resolved: dict[str, Any] = {}
    for profile in profiles:
        path = Path(profile)
        if not path.is_file() or path.is_symlink():
            raise ConfigError(f"configuration profile is not a regular file: {path}")
        try:
            payload = tomllib.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, tomllib.TOMLDecodeError) as error:
            raise ConfigError(f"cannot load configuration profile {path}: {error}") from error
        _deep_merge(resolved, payload)

    for override in overrides:
        keys, value = _parse_override(override)
        _set_nested(resolved, keys, value)

    ensure_no_secrets(resolved)
    return resolved


def ensure_no_secrets(value: Any, *, path: tuple[str, ...] = ()) -> None:
    """Reject credentials embedded in a serializable configuration tree."""

    if isinstance(value, Mapping):
        for key, nested in value.items():
            normalized = str(key).lower()
            current_path = (*path, str(key))
            if is_secret_key(normalized):
                dotted = ".".join(current_path)
                raise ConfigError(f"secret configuration value is not allowed: {dotted}")
            ensure_no_secrets(nested, path=current_path)
    elif isinstance(value, (list, tuple)):
        for index, nested in enumerate(value):
            ensure_no_secrets(nested, path=(*path, str(index)))


def _deep_merge(target: dict[str, Any], source: dict[str, Any]) -> None:
    for key, value in source.items():
        current = target.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            _deep_merge(current, value)
        else:
            target[key] = copy.deepcopy(value)


def _parse_override(override: str) -> tuple[tuple[str, ...], Any]:
    if not override or "=" not in override:
        raise ConfigError(f"invalid configuration override: {override!r}")
    dotted_key, raw_value = override.split("=", 1)
    keys = tuple(dotted_key.split("."))
    if (
        not raw_value.strip()
        or not keys
        or any(not key or _KEY_PATTERN.fullmatch(key) is None for key in keys)
    ):
        raise ConfigError(f"invalid configuration override: {override!r}")
    try:
        value = tomllib.loads(f"value = {raw_value}\n")["value"]
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(f"invalid configuration override: {override!r}") from error
    return keys, value


def _set_nested(target: dict[str, Any], keys: tuple[str, ...], value: Any) -> None:
    current = target
    for key in keys[:-1]:
        nested = current.setdefault(key, {})
        if not isinstance(nested, dict):
            dotted = ".".join(keys)
            raise ConfigError(f"configuration override crosses a scalar value: {dotted}")
        current = nested
    current[keys[-1]] = value


def is_secret_key(key: str) -> bool:
    """Return whether a configuration key denotes credential material."""

    return key in _SECRET_KEYS or key.endswith(_SECRET_SUFFIXES)

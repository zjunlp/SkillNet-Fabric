"""Shared canonical Skill identity validation for SkillsBench experiments."""

from __future__ import annotations

from typing import Any

_PREFIX = "skill:"
_LOWERCASE_HEX = frozenset("0123456789abcdef")
_SUFFIX_LENGTH = 16


def validate_canonical_id(value: Any, label: str = "canonical ID") -> str:
    """Return an exact canonical Skill ID or raise ``ValueError``.

    Names are preserved byte-for-byte at the Python string level: no Unicode
    normalization, length limit, or truncation is applied.
    """

    if not isinstance(value, str):
        raise ValueError(f"{label} must be a canonical Skill ID string")
    if not value.startswith(_PREFIX):
        raise ValueError(f"{label} must be a canonical Skill ID")

    name, separator, suffix = value[len(_PREFIX) :].rpartition("-")
    if not separator or not name:
        raise ValueError(f"{label} must be a canonical Skill ID")
    if any(character in {"/", "\\", "\x00"} or character.isspace() for character in name):
        raise ValueError(f"{label} must be a canonical Skill ID")
    if len(suffix) != _SUFFIX_LENGTH or any(
        character not in _LOWERCASE_HEX for character in suffix
    ):
        raise ValueError(f"{label} must be a canonical Skill ID")
    try:
        value.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{label} must be a canonical Skill ID") from exc
    return value


def canonical_runtime_folder(value: Any, label: str = "canonical ID") -> str:
    """Return the complete safe runtime folder name for a canonical Skill ID."""

    return validate_canonical_id(value, label=label)[len(_PREFIX) :]


__all__ = ["canonical_runtime_folder", "validate_canonical_id"]

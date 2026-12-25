from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from skillfabric_experiments.core.values import (
    require_integer,
    require_number,
    require_text,
    resolve_path,
)

_MISSING = object()


class ConfigView:
    """Typed, path-aware access to one resolved configuration object."""

    def __init__(
        self,
        values: Mapping[str, Any],
        *,
        location: tuple[str, ...] = (),
    ) -> None:
        if not isinstance(values, Mapping):
            raise ValueError(f"{_label(location)} must be an object")
        self._values = values
        self._location = location

    def section(self, name: str) -> ConfigView:
        value = self._required(name)
        location = (*self._location, name)
        if not isinstance(value, Mapping):
            raise ValueError(f"{_label(location)} must be an object")
        return ConfigView(value, location=location)

    def sections(self, name: str) -> tuple[ConfigView, ...]:
        value = self._required(name)
        location = (*self._location, name)
        if not isinstance(value, list) or not value:
            raise ValueError(f"{_label(location)} must be a non-empty array")
        sections: list[ConfigView] = []
        for index, item in enumerate(value):
            item_location = (*location, str(index))
            if not isinstance(item, Mapping):
                raise ValueError(f"{_label(item_location)} must be an object")
            sections.append(ConfigView(item, location=item_location))
        return tuple(sections)

    def text(self, name: str, *, default: str | object = _MISSING) -> str:
        value = self._value(name, default)
        return require_text(value, self._field(name))

    def integer(
        self,
        name: str,
        *,
        minimum: int | None = None,
        maximum: int | None = None,
        default: int | object = _MISSING,
    ) -> int:
        value = self._value(name, default)
        return require_integer(
            value,
            self._field(name),
            minimum=minimum,
            maximum=maximum,
        )

    def number(
        self,
        name: str,
        *,
        minimum: float | None = None,
        maximum: float | None = None,
        default: float | object = _MISSING,
    ) -> float:
        value = self._value(name, default)
        return require_number(
            value,
            self._field(name),
            minimum=minimum,
            maximum=maximum,
        )

    def boolean(self, name: str, *, default: bool | object = _MISSING) -> bool:
        value = self._value(name, default)
        if not isinstance(value, bool):
            raise ValueError(f"{self._field(name)} must be a boolean")
        return value

    def text_list(self, name: str) -> tuple[str, ...]:
        return self._list(
            name,
            lambda value: require_text(value, self._field(name)),
        )

    def integer_list(
        self,
        name: str,
        *,
        minimum: int | None = None,
        maximum: int | None = None,
    ) -> tuple[int, ...]:
        return self._list(
            name,
            lambda value: require_integer(
                value,
                self._field(name),
                minimum=minimum,
                maximum=maximum,
            ),
        )

    def path(
        self,
        name: str,
        *,
        base: str | Path | None = None,
        must_exist: bool = False,
    ) -> Path:
        return resolve_path(
            self._required(name),
            self._field(name),
            base=base,
            must_exist=must_exist,
        )

    def optional_path(
        self,
        name: str,
        *,
        base: str | Path | None = None,
        must_exist: bool = False,
    ) -> Path | None:
        if name not in self._values or self._values[name] is None:
            return None
        return resolve_path(
            self._values[name],
            self._field(name),
            base=base,
            must_exist=must_exist,
        )

    def _list(self, name: str, item_parser: Any) -> tuple[Any, ...]:
        value = self._required(name)
        if not isinstance(value, list) or not value:
            raise ValueError(f"{self._field(name)} must be a non-empty array")
        parsed = tuple(item_parser(item) for item in value)
        if len(set(parsed)) != len(parsed):
            raise ValueError(f"{self._field(name)} must not contain duplicates")
        return parsed

    def _required(self, name: str) -> Any:
        if name not in self._values:
            raise ValueError(f"{self._field(name)} is required")
        return self._values[name]

    def _value(self, name: str, default: Any) -> Any:
        if name in self._values:
            return self._values[name]
        if default is _MISSING:
            raise ValueError(f"{self._field(name)} is required")
        return default

    def _field(self, name: str) -> str:
        return _label((*self._location, name))


def _label(location: tuple[str, ...]) -> str:
    return ".".join(location) if location else "configuration"

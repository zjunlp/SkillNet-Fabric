from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any, TextIO

from skillfabric_experiments.core.profiles import ProfileLoader
from skillfabric_experiments.core.redaction import redact_json, safe_error


class CliUsageError(ValueError):
    """Raised for command-line usage errors rendered by the process boundary."""


class JsonArgumentParser(argparse.ArgumentParser):
    """Argument parser that delegates failures to the JSON process boundary."""

    def error(self, message: str) -> None:
        raise CliUsageError(message)


def add_profile_arguments(
    parser: argparse.ArgumentParser,
    *,
    defaults: tuple[str, ...] = (),
) -> None:
    parser.add_argument(
        "--profile",
        dest="profile_layers",
        action="append",
        default=list(defaults),
        metavar="NAME",
        help="add one TOML profile layer; may be repeated",
    )
    parser.add_argument(
        "--set",
        dest="config_overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override one dotted configuration value using TOML syntax",
    )


def resolve_profile_arguments(
    namespace: argparse.Namespace,
    loader: ProfileLoader,
) -> dict[str, Any]:
    names = getattr(namespace, "profile_layers", None)
    overrides = getattr(namespace, "config_overrides", None)
    if (
        not isinstance(names, list)
        or not all(isinstance(name, str) for name in names)
        or not isinstance(overrides, list)
        or not all(isinstance(value, str) for value in overrides)
    ):
        raise ValueError("profile arguments are not initialized")
    return loader.load(*names, overrides=tuple(overrides))


def jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: jsonable(getattr(value, field.name)) for field in fields(value)}
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return jsonable(to_dict())
    raise ValueError(f"value of type {type(value).__name__} is not JSON serializable")


def write_json(stream: TextIO, payload: Any) -> None:
    stream.write(
        json.dumps(
            jsonable(payload),
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
    )
    stream.write("\n")


def write_error(
    stream: TextIO,
    error: BaseException,
    *,
    kind: str,
    command: str | None,
    roots: tuple[str | Path, ...] = (),
) -> None:
    payload = redact_json(
        {
            "schema_version": 1,
            "ok": False,
            "command": command,
            "error": {
                "kind": kind,
                "class": type(error).__name__,
                "message": safe_error(error, roots=roots),
            },
        },
        roots=roots,
    )
    write_json(stream, payload)

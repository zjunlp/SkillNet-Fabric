from __future__ import annotations

import io
import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from skillfabric_experiments.core.cli import (
    CliUsageError,
    JsonArgumentParser,
    add_profile_arguments,
    jsonable,
    resolve_profile_arguments,
    write_error,
    write_json,
)
from skillfabric_experiments.core.profiles import ProfileLoader


@dataclass(frozen=True)
class _Record:
    value: int

    def to_dict(self) -> dict[str, int]:
        return {"value": self.value}


def test_jsonable_handles_shared_result_shapes() -> None:
    assert jsonable({"record": _Record(3), "items": (1, 2)}) == {
        "record": {"value": 3},
        "items": [1, 2],
    }


def test_jsonable_handles_dataclasses_and_paths(tmp_path: Path) -> None:
    @dataclass(frozen=True)
    class Settings:
        model: str
        workspace: Path

    assert jsonable(Settings("gpt-current", tmp_path / "run")) == {
        "model": "gpt-current",
        "workspace": str(tmp_path / "run"),
    }


def test_jsonable_rejects_unsupported_values() -> None:
    with pytest.raises(ValueError, match="not JSON serializable"):
        jsonable(object())


def test_write_json_emits_one_deterministic_strict_line() -> None:
    stream = io.StringIO()

    write_json(stream, {"b": 2, "a": "技能"})

    assert stream.getvalue() == '{"a":"技能","b":2}\n'


def test_json_argument_parser_raises_instead_of_exiting() -> None:
    parser = JsonArgumentParser(prog="experiment")
    parser.add_argument("--required", required=True)

    with pytest.raises(CliUsageError, match="required"):
        parser.parse_args([])


def test_write_error_is_traceback_free_and_redacted() -> None:
    stream = io.StringIO()

    write_error(
        stream,
        RuntimeError("OPENAI_API_KEY=secret at /workspace/private"),
        kind="failure",
        command="run",
        roots=("/workspace",),
    )

    payload = json.loads(stream.getvalue())
    assert payload["ok"] is False
    assert payload["command"] == "run"
    assert payload["error"]["class"] == "RuntimeError"
    assert "secret" not in payload["error"]["message"]
    assert "/workspace" not in payload["error"]["message"]


def test_profile_arguments_resolve_defaults_and_typed_overrides(
    tmp_path: Path,
) -> None:
    (tmp_path / "defaults.toml").write_text(
        "schema_version = 1\n",
        encoding="utf-8",
    )
    (tmp_path / "base.toml").write_text(
        "[run]\nparallel = 8\n",
        encoding="utf-8",
    )
    parser = JsonArgumentParser()
    add_profile_arguments(parser, defaults=("base",))
    namespace = parser.parse_args(["--set", "run.parallel=3"])

    profile = resolve_profile_arguments(namespace, ProfileLoader(tmp_path))

    assert profile["schema_version"] == 1
    assert profile["run"]["parallel"] == 3


def test_profile_arguments_allow_explicit_layering(tmp_path: Path) -> None:
    (tmp_path / "defaults.toml").write_text(
        "schema_version = 1\n",
        encoding="utf-8",
    )
    (tmp_path / "base.toml").write_text(
        "[run]\nparallel = 8\n",
        encoding="utf-8",
    )
    (tmp_path / "condition.toml").write_text(
        "[run]\nparallel = 4\n",
        encoding="utf-8",
    )
    parser = JsonArgumentParser()
    add_profile_arguments(parser)
    namespace = parser.parse_args(["--profile", "base", "--profile", "condition"])

    profile = resolve_profile_arguments(namespace, ProfileLoader(tmp_path))

    assert profile["run"]["parallel"] == 4

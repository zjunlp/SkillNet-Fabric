from __future__ import annotations

import math
from pathlib import Path

import pytest

from skillfabric_experiments.core.values import (
    require_integer,
    require_number,
    require_safe_component,
    require_text,
    resolve_path,
)


def test_require_text_normalizes_surrounding_whitespace() -> None:
    assert require_text("  paper-run  ", "run_id") == "paper-run"


@pytest.mark.parametrize("value", ("", "   ", 1, None))
def test_require_text_rejects_empty_or_nontext(value: object) -> None:
    with pytest.raises(ValueError, match="run_id"):
        require_text(value, "run_id")


@pytest.mark.parametrize("value", ("run-01", "gpt-5.6-terra", "tier_1"))
def test_require_safe_component_accepts_run_path_values(value: str) -> None:
    assert require_safe_component(value, "run id") == value


@pytest.mark.parametrize("value", ("", ".hidden", "bad/name", "ends-"))
def test_require_safe_component_rejects_unsafe_values(value: str) -> None:
    with pytest.raises(ValueError, match="run id"):
        require_safe_component(value, "run id")


def test_require_integer_enforces_bounds_and_rejects_bool() -> None:
    assert require_integer(3, "attempts", minimum=1, maximum=5) == 3

    for value in (True, 0, 6, 1.5):
        with pytest.raises(ValueError, match="attempts"):
            require_integer(value, "attempts", minimum=1, maximum=5)


def test_require_number_accepts_int_or_float_and_requires_finite() -> None:
    assert require_number(3, "timeout", minimum=0) == 3.0
    assert require_number(0.5, "timeout", minimum=0) == 0.5

    for value in (True, -1, math.inf, -math.inf, math.nan, "1"):
        with pytest.raises(ValueError, match="timeout"):
            require_number(value, "timeout", minimum=0)


def test_resolve_path_anchors_relative_values_to_explicit_base(tmp_path: Path) -> None:
    resolved = resolve_path("Data/tasks", "tasks", base=tmp_path)

    assert resolved == (tmp_path / "Data" / "tasks").resolve()


def test_resolve_path_validates_current_file_kind_and_symlinks(tmp_path: Path) -> None:
    file_path = tmp_path / "tasks.jsonl"
    file_path.write_text("{}\n", encoding="utf-8")
    assert resolve_path(file_path, "tasks", must_exist=True, kind="file") == file_path.resolve()

    linked = tmp_path / "linked.jsonl"
    linked.symlink_to(file_path)
    with pytest.raises(ValueError, match="symlink"):
        resolve_path(linked, "tasks", must_exist=True, kind="file")


def test_resolve_path_rejects_wrong_existing_kind(tmp_path: Path) -> None:
    directory = tmp_path / "tasks"
    directory.mkdir()

    with pytest.raises(ValueError, match="file"):
        resolve_path(directory, "tasks", must_exist=True, kind="file")

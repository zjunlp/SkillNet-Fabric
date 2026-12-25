from __future__ import annotations

from pathlib import Path

import pytest

from skillfabric_experiments.core.settings import ConfigView


def _config() -> ConfigView:
    return ConfigView(
        {
            "model": {"id": "gpt-current", "effort": "medium"},
            "run": {
                "parallel": 8,
                "timeout": 30.5,
                "continue_on_error": True,
                "slots": [1, 2, 3],
                "models": ["mini", "terra"],
            },
            "paths": {"runs_root": "runs/current"},
        }
    )


def test_config_view_reads_typed_sections_and_values(tmp_path: Path) -> None:
    config = _config()

    assert config.section("model").text("id") == "gpt-current"
    assert config.section("run").integer("parallel", minimum=1) == 8
    assert config.section("run").number("timeout", minimum=0) == 30.5
    assert config.section("run").boolean("continue_on_error") is True
    assert config.section("run").integer_list("slots", minimum=1) == (1, 2, 3)
    assert config.section("run").text_list("models") == ("mini", "terra")
    assert (
        config.section("paths").path("runs_root", base=tmp_path)
        == (tmp_path / "runs" / "current").resolve()
    )


def test_config_view_reports_full_dotted_path() -> None:
    config = ConfigView({"run": {"parallel": 0}})

    with pytest.raises(ValueError, match=r"run\.parallel must be at least 1"):
        config.section("run").integer("parallel", minimum=1)


def test_config_view_rejects_missing_or_wrong_section() -> None:
    config = ConfigView({"run": 4})

    with pytest.raises(ValueError, match="run must be an object"):
        config.section("run")
    with pytest.raises(ValueError, match="model is required"):
        config.section("model")


def test_config_view_rejects_boolean_as_integer() -> None:
    config = ConfigView({"run": {"parallel": True}})

    with pytest.raises(ValueError, match="must be an integer"):
        config.section("run").integer("parallel")


def test_config_view_rejects_duplicate_list_values() -> None:
    config = ConfigView({"run": {"slots": [1, 1]}})

    with pytest.raises(ValueError, match="must not contain duplicates"):
        config.section("run").integer_list("slots")


def test_optional_values_use_explicit_default() -> None:
    config = ConfigView({"run": {}}).section("run")

    assert config.integer("parallel", default=1) == 1
    assert config.text("label", default="current") == "current"
    assert config.optional_path("workspace", base="/tmp") is None


def test_optional_path_resolves_when_present(tmp_path: Path) -> None:
    config = ConfigView({"paths": {"workspace": "runs/current"}})

    assert (
        config.section("paths").optional_path(
            "workspace",
            base=tmp_path,
        )
        == (tmp_path / "runs/current").resolve()
    )


def test_config_view_reads_arrays_of_objects_with_indexed_errors() -> None:
    config = ConfigView(
        {
            "run": {
                "executors": [
                    {"model": "mini", "reasoning_effort": "medium"},
                    {"model": "", "reasoning_effort": "xhigh"},
                ]
            }
        }
    )
    executors = config.section("run").sections("executors")

    assert executors[0].text("model") == "mini"
    with pytest.raises(ValueError, match=r"run\.executors\.1\.model"):
        executors[1].text("model")

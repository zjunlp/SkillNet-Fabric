from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from skillfabric_experiments.skillrouter.config import RunConfig, _default_codex_bin


def test_codex_cli_uses_packaged_binary_without_a_global_install(monkeypatch, tmp_path):
    runtime = pytest.importorskip("codex_cli_bin")
    monkeypatch.delenv("CODEX_BIN", raising=False)
    monkeypatch.setenv("PATH", "")
    assert _default_codex_bin() == runtime.bundled_codex_path()
    custom = tmp_path / "custom-codex"
    monkeypatch.setenv("CODEX_BIN", str(custom))
    assert _default_codex_bin() == custom


def _config(tmp_path: Path, **overrides: object) -> RunConfig:
    values: dict[str, object] = {
        "budget": 10,
        "repetition": 4,
        "graph_workspace": tmp_path / "graph" / ".." / "graph",
        "env_file": tmp_path / "config" / ".." / "runtime.env",
        "runs_root": tmp_path / "runs" / ".." / "runs",
        "codex_bin": tmp_path / "runtime" / "codex",
        "data_root": tmp_path / "data",
        "identity_root": tmp_path / "identities",
    }
    values.update(overrides)
    return RunConfig(**values)  # type: ignore[arg-type]


def test_run_config_accepts_explicit_runtime_and_routing_settings(tmp_path: Path) -> None:
    config = _config(
        tmp_path,
        budget=17,
        repetition=42,
        model="custom-model",
        reasoning_effort="high",
        parallel=3,
        timeout_seconds=900,
        max_attempts=4,
        retry_delay_seconds=0,
        seed_limit=20,
        expanded_limit=250,
        max_depth=4,
    )

    assert config.run_id == "run-42"
    assert config.run_root == (
        (tmp_path / "runs").resolve() / "custom-model" / "skillfabric" / "B17" / "run-42"
    )
    assert config.to_manifest()["routing"] == {
        "seed_limit": 20,
        "expanded_limit": 250,
        "max_depth": 4,
    }
    with pytest.raises(FrozenInstanceError):
        config.parallel = 1  # type: ignore[misc]


def test_paths_are_normalized_without_requiring_them_to_exist(tmp_path: Path) -> None:
    config = _config(tmp_path)

    assert config.graph_workspace == (tmp_path / "graph").resolve()
    assert config.env_file == (tmp_path / "runtime.env").resolve()
    assert config.runs_root == (tmp_path / "runs").resolve()
    assert config.codex_bin == (tmp_path / "runtime" / "codex").resolve()


def test_skillsvote_requires_no_graph_and_uses_its_own_run_path(tmp_path: Path) -> None:
    config = _config(
        tmp_path,
        method="skillsvote",
        graph_workspace=None,
        condition="calibration",
    )

    assert config.run_root == (
        (tmp_path / "runs").resolve()
        / "gpt-5.6-terra"
        / "skillsvote"
        / "B10"
        / "calibration"
        / "run-04"
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("budget", 0),
        ("repetition", 0),
        ("parallel", 0),
        ("timeout_seconds", -1),
        ("max_attempts", 0),
        ("retry_delay_seconds", -1),
        ("seed_limit", 0),
        ("expanded_limit", 0),
        ("max_depth", -1),
    ],
)
def test_numeric_settings_keep_general_invariants(
    tmp_path: Path,
    field: str,
    value: object,
) -> None:
    with pytest.raises(ValueError, match=field):
        _config(tmp_path, **{field: value})


def test_expanded_limit_cannot_be_smaller_than_seed_limit(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="expanded_limit"):
        _config(tmp_path, seed_limit=9, expanded_limit=8)


@pytest.mark.parametrize("value", ["../escape", "a/b", ".", "..", "white space"])
def test_path_components_are_safe(tmp_path: Path, value: str) -> None:
    with pytest.raises(ValueError):
        _config(tmp_path, model=value)

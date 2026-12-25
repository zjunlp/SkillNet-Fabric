from __future__ import annotations

from pathlib import Path

import pytest

from skillfabric_experiments.core.profiles import ProfileError, ProfileLoader


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def test_profile_loader_includes_defaults_and_named_profiles(tmp_path: Path) -> None:
    _write(tmp_path / "defaults.toml", "[run]\nparallel = 1\nattempts = 2\n")
    _write(tmp_path / "skillrouter" / "main.toml", "[run]\nparallel = 32\n")

    loaded = ProfileLoader(tmp_path).load("skillrouter/main")

    assert loaded == {"run": {"parallel": 32, "attempts": 2}}


def test_profile_loader_applies_cli_overrides_last(tmp_path: Path) -> None:
    _write(tmp_path / "defaults.toml", "[run]\nparallel = 1\n")
    _write(tmp_path / "paper.toml", "[run]\nparallel = 32\n")

    loaded = ProfileLoader(tmp_path).load("paper", overrides=("run.parallel=4",))

    assert loaded["run"]["parallel"] == 4


def test_profile_loader_can_skip_defaults_for_standalone_validation(
    tmp_path: Path,
) -> None:
    _write(tmp_path / "defaults.toml", "[project]\nlatest = true\n")
    _write(tmp_path / "paper.toml", "[run]\nparallel = 32\n")

    loaded = ProfileLoader(tmp_path).load("paper", include_defaults=False)

    assert loaded == {"run": {"parallel": 32}}


@pytest.mark.parametrize("name", ("../outside", "/absolute", "", ".", "paper.toml/extra"))
def test_profile_loader_rejects_unsafe_names(tmp_path: Path, name: str) -> None:
    _write(tmp_path / "defaults.toml", "[project]\nlatest = true\n")

    with pytest.raises(ProfileError, match="profile"):
        ProfileLoader(tmp_path).load(name)


def test_profile_loader_rejects_symlinked_profile(tmp_path: Path) -> None:
    _write(tmp_path / "defaults.toml", "[project]\nlatest = true\n")
    outside = tmp_path / "outside.toml"
    _write(outside, "[run]\nparallel = 99\n")
    linked = tmp_path / "linked.toml"
    linked.symlink_to(outside)

    with pytest.raises(ProfileError, match="symlink"):
        ProfileLoader(tmp_path).load("linked")

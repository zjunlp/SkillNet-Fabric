from __future__ import annotations

from pathlib import Path
from types import MappingProxyType

import pytest

from skillfabric_experiments.core.config import ConfigError, ensure_no_secrets, load_config


def _write(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    return path


def test_load_config_deep_merges_profiles_in_order(tmp_path: Path) -> None:
    defaults = _write(
        tmp_path / "defaults.toml",
        """
[run]
parallel = 8
attempts = 2

[routing]
seed_limit = 100
expanded_limit = 1000
""",
    )
    paper = _write(
        tmp_path / "paper.toml",
        """
[run]
parallel = 32

[routing]
expanded_limit = 5000
""",
    )

    resolved = load_config([defaults, paper])

    assert resolved == {
        "run": {"parallel": 32, "attempts": 2},
        "routing": {"seed_limit": 100, "expanded_limit": 5000},
    }


def test_load_config_applies_typed_dotted_overrides(tmp_path: Path) -> None:
    profile = _write(
        tmp_path / "profile.toml",
        """
[run]
parallel = 8
enabled = false
models = ["gpt-a"]
""",
    )

    resolved = load_config(
        [profile],
        overrides=(
            "run.parallel=24",
            "run.enabled=true",
            'run.models=["gpt-a", "gpt-b"]',
            'run.label="paper"',
        ),
    )

    assert resolved["run"] == {
        "parallel": 24,
        "enabled": True,
        "models": ["gpt-a", "gpt-b"],
        "label": "paper",
    }


@pytest.mark.parametrize(
    "override",
    (
        "",
        "missing-equals",
        "=1",
        "run..parallel=1",
        "run.parallel=",
        "run.parallel=not-valid-toml",
    ),
)
def test_load_config_rejects_malformed_overrides(tmp_path: Path, override: str) -> None:
    profile = _write(tmp_path / "profile.toml", "[run]\nparallel = 8\n")

    with pytest.raises(ConfigError, match="override"):
        load_config([profile], overrides=(override,))


@pytest.mark.parametrize(
    "secret_key",
    (
        "api_key",
        "openai_api_key",
        "auth_token",
        "database_password",
        "service_secret",
    ),
)
def test_load_config_rejects_secret_values(
    tmp_path: Path,
    secret_key: str,
) -> None:
    profile = _write(
        tmp_path / "profile.toml",
        f'[provider]\n{secret_key} = "must-not-be-checked-in"\n',
    )

    with pytest.raises(ConfigError, match="secret"):
        load_config([profile])


def test_load_config_allows_nonsecret_token_limits(tmp_path: Path) -> None:
    profile = _write(
        tmp_path / "profile.toml",
        "[routing]\nmax_prompt_tokens = 48000\n",
    )

    assert load_config([profile])["routing"]["max_prompt_tokens"] == 48_000


def test_secret_validation_supports_read_only_mappings() -> None:
    config = MappingProxyType({"provider": MappingProxyType({"api_key": "secret"})})

    with pytest.raises(ConfigError, match="secret"):
        ensure_no_secrets(config)

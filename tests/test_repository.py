from __future__ import annotations

import re
from pathlib import Path

import pytest

from skillfabric.runtime.llm import read_env_file

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]


def test_product_and_reproduction_dependencies_stay_in_sync() -> None:
    product = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    experiments = tomllib.loads((ROOT / "experiments/pyproject.toml").read_text())["project"]
    assert f"{product['name']}=={product['version']}" in experiments["dependencies"]


def test_all_extra_installs_both_backends() -> None:
    extras = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"][
        "optional-dependencies"
    ]
    assert set(extras["all"]) == set(extras["claude"]) | set(extras["codex"])


def test_example_environment_leaves_credentials_blank() -> None:
    values = read_env_file(ROOT / ".env.example")
    assert values["OPENAI_API_KEY"] == values["EMBEDDING_API_KEY"] == ""
    assert {
        "OPENAI_BASE_URL",
        "EMBEDDING_BASE_URL",
        "EMBEDDING_MODEL",
        "EMBEDDING_DIMENSION",
    } <= values.keys()


@pytest.mark.parametrize("name", ["README.md", "experiments/README.md"])
def test_readme_paths_are_portable(name: str) -> None:
    path = ROOT / name
    text = path.read_text(encoding="utf-8")
    assert not re.search(r"/(?:Users|mnt|home)/", text)
    for link in re.findall(r"\]\(([^)]+)\)", text):
        target = link.partition("#")[0]
        if target and not target.startswith(("http://", "https://")):
            assert (path.parent / target).exists(), link

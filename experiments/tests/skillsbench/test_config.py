from __future__ import annotations

import pytest

from skillfabric_experiments.skillsbench.config import CONDITION_SPECS, condition_spec


@pytest.mark.parametrize(
    ("condition", "requires_graph", "requires_packages", "skill_mode"),
    (
        ("without_skills", False, False, "no-skill"),
        ("golden_skills", False, True, "with-skill"),
        ("skillrouter", False, True, "with-skill"),
        ("skillsvote", False, True, "with-skill"),
        ("skillfabric", True, True, "with-skill"),
    ),
)
def test_condition_contracts_capture_only_structural_capabilities(
    condition: str,
    requires_graph: bool,
    requires_packages: bool,
    skill_mode: str,
) -> None:
    spec = condition_spec(condition)

    assert spec.requires_graph is requires_graph
    assert spec.requires_package_store is requires_packages
    assert spec.skill_mode == skill_mode


def test_unknown_condition_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown SkillsBench condition"):
        condition_spec("unknown")


def test_condition_mapping_is_read_only() -> None:
    with pytest.raises(TypeError):
        CONDITION_SPECS["other"] = condition_spec("skillfabric")  # type: ignore[index]

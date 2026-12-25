from __future__ import annotations

import hashlib

import pytest

from skillfabric_experiments.skillsbench.prompts import build_final_prompt


def test_builds_official_equivalent_name_only_nudge_and_preserves_prompt() -> None:
    execution_prompt = "Perform the task exactly.\n\nDo not alter this tail.\n"

    artifact = build_final_prompt(
        execution_prompt,
        ["zeta-2222222222222222", "alpha-1111111111111111"],
    )

    expected_nudge = (
        "Skills available at ~/.agents/skills: alpha-1111111111111111, "
        "zeta-2222222222222222. Read them before starting.\n\n"
    )
    assert artifact.nudge == expected_nudge
    assert artifact.prompt == expected_nudge + execution_prompt
    assert artifact.execution_prompt == execution_prompt
    assert artifact.runtime_names == (
        "alpha-1111111111111111",
        "zeta-2222222222222222",
    )
    assert artifact.sha256 == "sha256:" + hashlib.sha256(artifact.prompt.encode()).hexdigest()


def test_prepends_the_same_nudge_only_once() -> None:
    first = build_final_prompt("task body", ["alpha-1111111111111111"])

    second = build_final_prompt(first.prompt, ["alpha-1111111111111111"])

    assert second.prompt == first.prompt
    assert second.sha256 == first.sha256


def test_no_runtime_skills_leaves_product_prompt_unchanged() -> None:
    artifact = build_final_prompt("task body\n", [])

    assert artifact.prompt == "task body\n"
    assert artifact.nudge == ""


@pytest.mark.parametrize(
    "names",
    [
        ["duplicate", "duplicate"],
        ["../escape"],
        ["nested/name"],
        [""],
    ],
)
def test_rejects_names_that_are_not_actual_runtime_directories(names: list[str]) -> None:
    with pytest.raises(ValueError, match="runtime skill"):
        build_final_prompt("task", names)

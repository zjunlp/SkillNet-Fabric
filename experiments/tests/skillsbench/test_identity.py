from __future__ import annotations

import pytest

from skillfabric_experiments.skillsbench.identity import (
    canonical_runtime_folder,
    validate_canonical_id,
)


@pytest.mark.parametrize(
    "canonical_id",
    [
        "skill:plain-name-0123456789abcdef",
        f"skill:{'long-name-' * 10}-0123456789abcdef",
        "skill:数据-分析—v2-0123456789abcdef",
        "skill:cafe\u0301-0123456789abcdef",
        "skill:punctuation.!@#$%^&*()[]{};,'?|-0123456789abcdef",
        "skill:trailing-hyphen--0123456789abcdef",
    ],
)
def test_validate_canonical_id_accepts_exact_canonical_form(canonical_id: str) -> None:
    assert validate_canonical_id(canonical_id) == canonical_id


@pytest.mark.parametrize(
    "canonical_id",
    [
        "skill:nested/name-0123456789abcdef",
        "skill:nested\\name-0123456789abcdef",
        "skill:null\x00name-0123456789abcdef",
        "skill:space name-0123456789abcdef",
        "skill:tab\tname-0123456789abcdef",
        "skill:line\nname-0123456789abcdef",
        "skill:no-break\u00a0space-0123456789abcdef",
        "skill:em\u2003space-0123456789abcdef",
        "skill:line\u2028separator-0123456789abcdef",
        "skill:-0123456789abcdef",
        "Skill:name-0123456789abcdef",
        "SKILL:name-0123456789abcdef",
        "name-0123456789abcdef",
        "skill:name-0123456789abcde",
        "skill:name-0123456789abcdef0",
        "skill:name-0123456789abcdeg",
        "skill:name-0123456789abcdeF",
        "skill:name-0123456789abcdef-extra",
        "skill:name",
    ],
)
def test_validate_canonical_id_rejects_noncanonical_values(canonical_id: str) -> None:
    with pytest.raises(ValueError, match="canonical Skill ID"):
        validate_canonical_id(canonical_id, label="test value")


@pytest.mark.parametrize("surrogate", ["\ud800", "\udfff"], ids=["high", "low"])
def test_validate_canonical_id_rejects_unpaired_surrogates(surrogate: str) -> None:
    canonical_id = f"skill:{surrogate}-0123456789abcdef"

    with pytest.raises(ValueError, match="canonical Skill ID"):
        validate_canonical_id(canonical_id, label="test value")


@pytest.mark.parametrize("value", [None, b"skill:name-0123456789abcdef", 7])
def test_validate_canonical_id_rejects_non_strings(value: object) -> None:
    with pytest.raises(ValueError, match="test value"):
        validate_canonical_id(value, label="test value")  # type: ignore[arg-type]


def test_canonical_runtime_folder_preserves_complete_unicode_name_and_suffix() -> None:
    canonical_id = "skill:工具--测试-0123456789abcdef"

    assert canonical_runtime_folder(canonical_id) == "工具--测试-0123456789abcdef"


def test_canonical_runtime_folder_validates_before_deriving_folder() -> None:
    with pytest.raises(ValueError, match="runtime package canonical ID"):
        canonical_runtime_folder(
            "skill:unsafe/name-0123456789abcdef",
            label="runtime package canonical ID",
        )

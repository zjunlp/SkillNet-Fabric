from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from skillfabric_experiments.paths import ARTIFACTS_ROOT, CONFIG_ROOT
from skillfabric_experiments.skillsbench.skillrouter_selection import load_skillrouter_selection


def _ids(prefix: str) -> list[str]:
    return [f"skill:{prefix}-{index:02d}-{index:016x}" for index in range(10)]


def _write_mapping(path: Path, payload: object) -> str:
    selection = {
        "schema_version": 1,
        "method_id": "skillrouter",
        "selection_mode": "fixed",
        "tasks": payload,
    }
    content = json.dumps(selection, sort_keys=True).encode("utf-8")
    path.write_bytes(content)
    return "sha256:" + hashlib.sha256(content).hexdigest()


def test_loads_fixed_top_ten_and_records_file_identity(tmp_path: Path) -> None:
    path = tmp_path / "selection.json"
    payload = {"task-a": _ids("a"), "task-b": _ids("b")}
    expected_sha256 = _write_mapping(path, payload)

    selection = load_skillrouter_selection(
        path,
        expected_task_ids=("task-a", "task-b"),
        candidate_ids={*payload["task-a"], *payload["task-b"]},
    )

    assert selection.task_to_canonical_ids == {
        task_id: tuple(canonical_ids) for task_id, canonical_ids in payload.items()
    }
    assert selection.metadata == {
        "query_source": "task.md",
        "selection": "recorded-skillrouter-top-10",
        "selection_source": "selection.json",
        "selection_sha256": expected_sha256,
    }


@pytest.mark.parametrize(
    "selection",
    [
        {"schema_version": 1, "method_id": "skillrouter", "tasks": {}},
        {
            "schema_version": 1,
            "method_id": "skillsvote",
            "selection_mode": "fixed",
            "tasks": {},
        },
        {
            "schema_version": 1,
            "method_id": "skillrouter",
            "selection_mode": "reranked",
            "tasks": {},
        },
        {
            "schema_version": True,
            "method_id": "skillrouter",
            "selection_mode": "fixed",
            "tasks": {},
        },
    ],
)
def test_rejects_invalid_selection_envelope(
    tmp_path: Path,
    selection: dict[str, object],
) -> None:
    path = tmp_path / "selection.json"
    path.write_text(json.dumps(selection), encoding="utf-8")

    with pytest.raises(ValueError, match="selection"):
        load_skillrouter_selection(
            path,
            expected_task_ids=("task-a",),
            candidate_ids=set(_ids("a")),
        )


@pytest.mark.parametrize(
    ("payload", "task_ids", "candidate_ids", "match"),
    [
        ({"task-a": _ids("a")}, ("task-a", "task-b"), set(_ids("a")), "task roster"),
        (
            {"task-a": _ids("a")[:9]},
            ("task-a",),
            set(_ids("a")),
            "exactly 10",
        ),
        (
            {"task-a": [*_ids("a")[:9], _ids("a")[0]]},
            ("task-a",),
            set(_ids("a")),
            "duplicate",
        ),
        (
            {"task-a": _ids("a")},
            ("task-a",),
            set(_ids("a")[:9]),
            "candidate corpus",
        ),
    ],
)
def test_rejects_invalid_fixed_selection(
    tmp_path: Path,
    payload: dict[str, list[str]],
    task_ids: tuple[str, ...],
    candidate_ids: set[str],
    match: str,
) -> None:
    path = tmp_path / "selection.json"
    _write_mapping(path, payload)

    with pytest.raises(ValueError, match=match):
        load_skillrouter_selection(
            path,
            expected_task_ids=task_ids,
            candidate_ids=candidate_ids,
        )


@pytest.mark.skipif(
    not (ARTIFACTS_ROOT / "data/skillsbench/bench/registry.json").is_file(),
    reason="requires downloaded paper artifacts",
)
def test_formal_selection_closes_against_the_current_skillsbench_corpus() -> None:
    from skillfabric_experiments.skillsbench.benchmark import (
        DEFAULT_RELEASE_ROOT,
        validate_benchmark_release,
    )
    from skillfabric_experiments.skillsbench.corpus import load_corpus_manifest, release_corpus

    benchmark = validate_benchmark_release(DEFAULT_RELEASE_ROOT)
    corpus = load_corpus_manifest(release_corpus(ARTIFACTS_ROOT))

    selection = load_skillrouter_selection(
        CONFIG_ROOT / "skillsbench/selections/skillrouter/selection.json",
        expected_task_ids=benchmark.task_ids,
        candidate_ids=corpus.nodes,
    )

    assert len(selection.task_to_canonical_ids) == 87
    assert len({item for ids in selection.task_to_canonical_ids.values() for item in ids}) == 769
    assert selection.sha256 == (
        "sha256:be2cfd2e3f00a7c233456dbc68bdcbb2048df5a8f8768023b9708f1734c2fafb"
    )

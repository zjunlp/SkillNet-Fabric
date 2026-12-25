from __future__ import annotations

import gzip
import json
import re
from pathlib import Path

import pytest

import skillfabric_experiments.skillrouter.data as data_module
from skillfabric_experiments.skillrouter.config import DATA_ROOT
from skillfabric_experiments.skillrouter.data import (
    canonical_json_sha256,
    iter_hard_skills,
    load_benchmark,
    load_scoring_labels,
    load_tasks,
    validate_data,
)
from skillfabric_experiments.skillrouter.models import BenchmarkTask

_FIXTURE_SCORED_TASK_IDS_SHA256 = "d55d8114141e52c49b465b82699a90850e27676a5e8262e53de6525bd7cb3244"
_HAS_PUBLISHED_DATA = (DATA_ROOT / "bench" / "tasks.jsonl").is_file()


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False) + "\n", encoding="utf-8")


def _write_roster(tmp_path: Path, *task_ids: str) -> Path:
    path = tmp_path / "scored_tasks.txt"
    path.write_text("\n".join(task_ids) + "\n", encoding="utf-8")
    return path


def _write_fixture(tmp_path: Path, *, missing_gold: bool = False) -> Path:
    root = tmp_path / "SkillRouter"
    bench_root = root / "bench"
    skills_root = root / "skills"
    bench_root.mkdir(parents=True)
    skills_root.mkdir(parents=True)
    skill_ids = ["gt/a", "pool/x"] if missing_gold else ["gt/a", "gt/b", "pool/x"]
    records = [
        {
            "skill_id": skill_id,
            "name": skill_id.replace("/", "-"),
            "description": f"Description for {skill_id}",
            "body": f"# {skill_id}\n",
            "source": "gold" if skill_id.startswith("gt/") else "pool",
        }
        for skill_id in skill_ids
    ]
    if not missing_gold:
        records[1]["description"] = ["gold", "multi-value"]
    for index in range(10):
        path = skills_root / f"part-{index:05d}.jsonl.gz"
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            if index < len(records):
                handle.write(json.dumps(records[index], ensure_ascii=False) + "\n")

    task_records = [
        {
            "task_id": "single-task",
            "instruction_text": "Find one skill.",
            "skill_names": ["a"],
            "excluded": True,
        },
        {
            "task_id": "multi-task",
            "instruction_text": "Find both skills.",
            "skill_names": ["a", "b"],
            "excluded": False,
        },
        {
            "task_id": "generic-task",
            "instruction_text": "This task has generic labels only.",
            "skill_names": [],
            "excluded": False,
        },
    ]
    (bench_root / "tasks.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in task_records),
        encoding="utf-8",
    )
    _write_json(
        bench_root / "relevance.json",
        {
            "single-task": {
                "gt_skill_ids": ["gt/a"],
                "relevance": {"gt/a": 3},
                "core_gt_ids": ["gt/a"],
                "auxiliary_gt_ids": [],
                "task_type": "clean",
            },
            "multi-task": {
                "gt_skill_ids": ["gt/a", "gt/b"],
                "relevance": {"gt/a": 3, "gt/b": 3},
                "core_gt_ids": ["gt/a", "gt/b"],
                "auxiliary_gt_ids": [],
                "task_type": "mixed",
            },
            "generic-task": {
                "gt_skill_ids": ["pool/x"],
                "relevance": {"pool/x": 1},
                "core_gt_ids": [],
                "auxiliary_gt_ids": ["pool/x"],
                "task_type": "generic_only",
            },
        },
    )
    return root


def test_load_benchmark_returns_route_only_tasks_and_independent_labels(
    tmp_path: Path,
) -> None:
    root = _write_fixture(tmp_path)

    tasks, labels = load_benchmark(root)

    assert tasks == (
        BenchmarkTask(task_id="multi-task", instruction_text="Find both skills."),
        BenchmarkTask(task_id="single-task", instruction_text="Find one skill."),
    )
    route_payloads = tuple(task.to_dict() for task in tasks)
    assert all(
        set(payload) == {"schema_version", "task_id", "instruction_text"}
        for payload in route_payloads
    )
    serialized_tasks = json.dumps(route_payloads, sort_keys=True)
    assert "gold" not in serialized_tasks
    assert "relevance" not in serialized_tasks
    assert "task_type" not in serialized_tasks
    assert labels.task_ids == ("multi-task", "single-task")
    assert labels.for_task("multi-task").core_gt_ids == ("gt/a", "gt/b")
    assert load_tasks(root) == (
        BenchmarkTask(
            task_id="generic-task",
            instruction_text="This task has generic labels only.",
        ),
        *tasks,
    )
    assert load_scoring_labels(root).task_ids == (
        "generic-task",
        "multi-task",
        "single-task",
    )
    with pytest.raises(KeyError, match="unknown scoring task"):
        labels.for_task("generic-task")


def test_load_tasks_does_not_read_relevance(tmp_path: Path) -> None:
    root = _write_fixture(tmp_path)
    (root / "bench" / "relevance.json").unlink()

    tasks = load_tasks(root)

    assert tuple(task.task_id for task in tasks) == (
        "generic-task",
        "multi-task",
        "single-task",
    )


def test_load_scored_tasks_uses_a_configured_label_free_roster(tmp_path: Path) -> None:
    root = _write_fixture(tmp_path)
    roster = _write_roster(tmp_path, "multi-task", "single-task")
    (root / "bench" / "relevance.json").unlink()
    expected = (
        BenchmarkTask(task_id="multi-task", instruction_text="Find both skills."),
        BenchmarkTask(task_id="single-task", instruction_text="Find one skill."),
    )

    tasks = data_module.load_scored_tasks(
        root,
        scored_tasks_path=roster,
    )

    assert tasks == expected


def test_load_scored_tasks_rejects_missing_configured_task(tmp_path: Path) -> None:
    root = _write_fixture(tmp_path)
    roster = _write_roster(tmp_path, "multi-task", "single-task")
    path = root / "bench" / "tasks.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    lines = [line for line in lines if '"task_id": "multi-task"' not in line]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="configured route task"):
        data_module.load_scored_tasks(
            root,
            scored_tasks_path=roster,
        )


def test_load_scored_tasks_uses_current_task_content(tmp_path: Path) -> None:
    root = _write_fixture(tmp_path)
    roster = _write_roster(tmp_path, "multi-task", "single-task")
    path = root / "bench" / "tasks.jsonl"
    path.write_text(
        path.read_text(encoding="utf-8").replace(
            "Find both skills.",
            "Rewritten instruction.",
        ),
        encoding="utf-8",
    )

    tasks = data_module.load_scored_tasks(root, scored_tasks_path=roster)

    assert tasks[0].instruction_text == "Rewritten instruction."


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("", "must not be empty"),
        ("multi-task\nmulti-task\n", "duplicate"),
        ("single-task\nmulti-task\n", "deterministic task order"),
        ("multi-task\n\nsingle-task\n", "non-empty, trimmed"),
    ],
)
def test_task_roster_must_be_nonempty_unique_and_sorted(
    tmp_path: Path,
    content: str,
    message: str,
) -> None:
    roster = tmp_path / "scored_tasks.txt"
    roster.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        data_module.load_task_roster(roster)


def test_load_tasks_rejects_nested_duplicate_json_keys(tmp_path: Path) -> None:
    root = tmp_path / "SkillRouter"
    (root / "bench").mkdir(parents=True)
    path = root / "bench" / "tasks.jsonl"
    path.write_text(
        '{"task_id":"task-1","instruction_text":"Route.",'
        '"metadata":{"source":"first","source":"second"}}\n',
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match=r"duplicate JSON key.*source.*tasks\.jsonl:1",
    ) as exc_info:
        load_tasks(root)
    assert exc_info.value.__cause__ is not None


def test_load_scoring_labels_does_not_read_tasks(tmp_path: Path) -> None:
    root = _write_fixture(tmp_path)
    (root / "bench" / "tasks.jsonl").unlink()

    labels = load_scoring_labels(root)

    assert labels.task_ids == ("generic-task", "multi-task", "single-task")


def test_load_scoring_labels_validates_expected_task_ids(tmp_path: Path) -> None:
    root = _write_fixture(tmp_path)

    with pytest.raises(ValueError, match="expected task IDs"):
        load_scoring_labels(root, expected_task_ids={"single-task"})


def test_load_scoring_labels_can_select_an_expected_subset(tmp_path: Path) -> None:
    root = _write_fixture(tmp_path)

    labels = load_scoring_labels(
        root,
        expected_task_ids={"multi-task", "single-task"},
        select_expected=True,
    )

    assert labels.task_ids == ("multi-task", "single-task")


def test_gold_subsets_must_partition_every_gt_skill_id(tmp_path: Path) -> None:
    root = _write_fixture(tmp_path)
    path = root / "bench" / "relevance.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["multi-task"]["core_gt_ids"] = ["gt/a"]
    _write_json(path, payload)

    with pytest.raises(ValueError, match="gold partition"):
        load_scoring_labels(root)


def test_load_scoring_labels_rejects_nested_duplicate_json_keys(
    tmp_path: Path,
) -> None:
    root = _write_fixture(tmp_path)
    path = root / "bench" / "relevance.json"
    text = path.read_text(encoding="utf-8")
    duplicate = '"relevance": {"gt/a": 3, "gt/a": 2}'
    text = text.replace('"relevance": {"gt/a": 3}', duplicate, 1)
    assert duplicate in text
    path.write_text(text, encoding="utf-8")

    with pytest.raises(ValueError, match=r"duplicate JSON key.*gt/a.*relevance\.json"):
        load_scoring_labels(root)


def test_iter_hard_skills_requires_the_canonical_ten_shards(tmp_path: Path) -> None:
    root = _write_fixture(tmp_path)

    records = tuple(iter_hard_skills(root))
    assert tuple(record.skill_id for record in records) == (
        "gt/a",
        "gt/b",
        "pool/x",
    )
    assert records[1].description == ("gold", "multi-value")
    (root / "skills" / "part-00009.jsonl.gz").unlink()
    with pytest.raises(ValueError, match="10 canonical gzip shards"):
        tuple(iter_hard_skills(root))


def test_iter_hard_skills_rejects_duplicate_json_keys(tmp_path: Path) -> None:
    root = _write_fixture(tmp_path)
    path = root / "skills" / "part-00000.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(
            '{"skill_id":"gt/a","name":"first","name":"second",'
            '"description":"Description","body":"# body","source":"gold"}\n'
        )

    with pytest.raises(ValueError, match=r"duplicate JSON key.*name.*part-00000"):
        tuple(iter_hard_skills(root))


def test_iter_hard_skills_wraps_truncated_gzip_as_value_error(tmp_path: Path) -> None:
    root = _write_fixture(tmp_path)
    path = root / "skills" / "part-00000.jsonl.gz"
    path.write_bytes(path.read_bytes()[:-8])

    with pytest.raises(ValueError, match=re.escape(f"cannot read Hard shard: {path}")):
        tuple(iter_hard_skills(root))


def test_validate_data_reports_internal_counts_and_deterministic_digests(
    tmp_path: Path,
) -> None:
    root = _write_fixture(tmp_path)

    first = validate_data(root)
    second = validate_data(root)

    assert first == second
    assert first.to_dict()["hard_records"] == 3
    assert first.all_core_gold_in_hard_pool is True
    assert re.fullmatch(r"[0-9a-f]{64}", first.hard_skills_sha256)
    assert re.fullmatch(r"[0-9a-f]{64}", first.tasks_sha256)
    assert re.fullmatch(r"[0-9a-f]{64}", first.scoring_labels_sha256)
    assert first.scored_task_ids_sha256 == _FIXTURE_SCORED_TASK_IDS_SHA256
    assert re.fullmatch(r"[0-9a-f]{64}", first.snapshot_sha256)
    assert first.snapshot_sha256 == canonical_json_sha256(first.digest_payload())


def test_validate_data_uses_current_scoring_roster(
    tmp_path: Path,
) -> None:
    root = _write_fixture(tmp_path)
    path = root / "bench" / "relevance.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["single-task"].update(
        core_gt_ids=[],
        auxiliary_gt_ids=["gt/a"],
        task_type="generic_only",
    )
    payload["generic-task"].update(
        core_gt_ids=["pool/x"],
        auxiliary_gt_ids=[],
        task_type="clean",
    )
    _write_json(path, payload)

    report = validate_data(root)

    assert report.scored_tasks == 2
    assert report.scored_task_ids_sha256 == canonical_json_sha256(["generic-task", "multi-task"])


def test_validate_data_uses_current_task_content(tmp_path: Path) -> None:
    root = _write_fixture(tmp_path)
    path = root / "bench" / "tasks.jsonl"
    path.write_text(
        path.read_text(encoding="utf-8").replace("Find both skills.", "Rewritten."),
        encoding="utf-8",
    )

    report = validate_data(root)

    assert report.tasks_sha256 == canonical_json_sha256(
        [
            {"task_id": "multi-task", "instruction_text": "Rewritten."},
            {"task_id": "single-task", "instruction_text": "Find one skill."},
        ]
    )


def test_validate_data_fails_when_core_gold_is_outside_the_hard_pool(
    tmp_path: Path,
) -> None:
    root = _write_fixture(tmp_path, missing_gold=True)

    with pytest.raises(ValueError, match=r"gold.*hard pool"):
        validate_data(root)


def test_canonical_json_digest_is_key_order_independent() -> None:
    assert canonical_json_sha256({"b": [2, 1], "a": 1}) == canonical_json_sha256(
        {"a": 1, "b": [2, 1]}
    )


@pytest.mark.skipif(not _HAS_PUBLISHED_DATA, reason="requires downloaded paper artifacts")
def test_real_snapshot_matches_current_paper_data() -> None:
    report = validate_data(DATA_ROOT)

    assert report.hard_records == 79_141
    assert report.unique_skill_ids == 79_141
    assert report.metadata_tasks == 87
    assert report.scored_tasks == 75
    assert report.single_skill_tasks == 24
    assert report.multi_skill_tasks == 51
    assert report.generic_only_tasks == 12
    assert report.max_core_gold == 7
    assert report.scored_task_ids_sha256 == (
        "3d8c3c6096f3f12fe2f57378d5ad7bd8995b06b8ef2ca046d0c2296d3f881529"
    )
    assert report.scoring_labels_sha256 == (
        "f5a79c20168415332c62cf78517cda88b09ab2e9e6fc1ef586926dc688d15997"
    )
    assert report.tasks_sha256 == (
        "21b366eabaf56b201fce00f520c631dc6cbbd3322b7291d5d7f7c09221867a1c"
    )
    assert report.all_core_gold_in_hard_pool is True


@pytest.mark.skipif(not _HAS_PUBLISHED_DATA, reason="requires downloaded paper artifacts")
def test_load_scored_tasks_matches_the_paper_profile_roster() -> None:
    tasks = data_module.load_scored_tasks(DATA_ROOT)

    assert len(tasks) == 75
    assert canonical_json_sha256([task.task_id for task in tasks]) == (
        "3d8c3c6096f3f12fe2f57378d5ad7bd8995b06b8ef2ca046d0c2296d3f881529"
    )
    assert (
        canonical_json_sha256(
            [{"task_id": task.task_id, "instruction_text": task.instruction_text} for task in tasks]
        )
        == "21b366eabaf56b201fce00f520c631dc6cbbd3322b7291d5d7f7c09221867a1c"
    )


@pytest.mark.skipif(not _HAS_PUBLISHED_DATA, reason="requires downloaded paper artifacts")
def test_validate_route_data_is_label_free_and_reports_configured_task_content(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_read_text = Path.read_text

    def guarded_read_text(path: Path, *args: object, **kwargs: object) -> str:
        if path.name == "relevance.json":
            raise AssertionError("route validation must not read relevance.json")
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", guarded_read_text)

    report = data_module.validate_route_data(DATA_ROOT)

    assert report.metadata_tasks == 87
    assert report.scored_tasks == 75
    assert report.scored_task_ids_sha256 == (
        "3d8c3c6096f3f12fe2f57378d5ad7bd8995b06b8ef2ca046d0c2296d3f881529"
    )
    assert report.tasks_sha256 == (
        "21b366eabaf56b201fce00f520c631dc6cbbd3322b7291d5d7f7c09221867a1c"
    )

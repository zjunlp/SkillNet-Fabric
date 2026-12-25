from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import skillfabric_experiments.skillsbench.benchmark as benchmark
from skillfabric_experiments.paths import DATA_ROOT
from skillfabric_experiments.skillsbench.benchmark import (
    difficulty_groups,
    load_benchmark_tasks,
    load_registry_release,
    parse_task_markdown,
    task_directory_digest,
    validate_benchmark_release,
)


def _manual_digest(root: Path) -> str:
    digest = hashlib.sha256()
    files = sorted(path for path in root.rglob("*") if path.is_file() and not path.is_symlink())
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\x00")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return f"sha256:{digest.hexdigest()}"


def _write_task(root: Path, task_id: str, difficulty: str, body: str) -> dict[str, str]:
    task_root = root / "tasks" / task_id
    (task_root / "environment").mkdir(parents=True)
    (task_root / "environment" / "input.txt").write_text(task_id, encoding="utf-8")
    (task_root / "task.md").write_text(
        "---\n"
        "schema_version: '1.3'\n"
        "metadata:\n"
        f"  difficulty: {difficulty}\n"
        "  category: test\n"
        "agent:\n"
        "  timeout_sec: 10\n"
        "---\n\n"
        f"{body}\n",
        encoding="utf-8",
    )
    return {
        "name": task_id,
        "git_url": "https://github.com/benchflow-ai/skillsbench.git",
        "git_commit_id": benchmark.TASK_SNAPSHOT_COMMIT,
        "path": f"tasks/{task_id}",
        "digest": _manual_digest(task_root),
    }


def _write_release(root: Path, task_records: list[dict[str, str]]) -> None:
    (root / "registry.json").write_text(
        json.dumps(
            [
                {
                    "name": "skillsbench",
                    "version": "1.1",
                    "description": "fixture",
                    "git_tag": "v1.1",
                    "bench_version": ">=0.6.3,<0.7",
                    "tasks": task_records,
                    "notes": "fixture",
                }
            ]
        ),
        encoding="utf-8",
    )


def _semantic_roster_sha256(task_records: list[dict[str, str]]) -> str:
    roster = [
        {"task_id": record["name"], "digest": record["digest"]}
        for record in sorted(task_records, key=lambda record: record["name"])
    ]
    encoded = json.dumps(roster, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def _fixture_release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "SkillsBench"
    records = [
        _write_task(root, "task-a", "easy", "Do task A."),
        _write_task(root, "task-b", "hard", "Do task B."),
    ]
    (root / "tasks-extra" / "archived-task").mkdir(parents=True)
    (root / "tasks-extra" / "archived-task" / "task.md").write_text(
        "This task is excluded.", encoding="utf-8"
    )
    _write_release(root, records)
    monkeypatch.setattr(benchmark, "TASK_COUNT", 2)
    monkeypatch.setattr(
        benchmark,
        "EXPECTED_REGISTRY_SHA256",
        "sha256:" + hashlib.sha256((root / "registry.json").read_bytes()).hexdigest(),
        raising=False,
    )
    monkeypatch.setattr(
        benchmark,
        "EXPECTED_ROSTER_SHA256",
        _semantic_roster_sha256(records),
        raising=False,
    )
    return root


def test_parse_task_markdown_returns_yaml_and_body_only_query(tmp_path: Path) -> None:
    task_md = tmp_path / "task.md"
    task_md.write_text(
        "---\nmetadata:\n  difficulty: medium\n  tags: [one, two]\n---\n\n"
        "Solve the **current** task.\n\n- Preserve this Markdown.\n",
        encoding="utf-8",
    )

    parsed = parse_task_markdown(task_md)

    assert parsed.frontmatter["metadata"]["difficulty"] == "medium"
    assert parsed.body == "Solve the **current** task.\n\n- Preserve this Markdown."
    assert parsed.route_query == parsed.body
    assert "difficulty" not in parsed.route_query
    assert "---" not in parsed.route_query


@pytest.mark.parametrize(
    "contents",
    [
        "No frontmatter here.\n",
        "---\nmetadata: [not, a, mapping]\n---\nBody\n",
        "---\nmetadata:\n  difficulty: easy\nBody without closing delimiter\n",
    ],
)
def test_parse_task_markdown_rejects_invalid_frontmatter(tmp_path: Path, contents: str) -> None:
    task_md = tmp_path / "task.md"
    task_md.write_text(contents, encoding="utf-8")

    with pytest.raises(ValueError, match="frontmatter"):
        parse_task_markdown(task_md)


def test_task_digest_matches_benchflow_0_6_3_algorithm(tmp_path: Path) -> None:
    task_root = tmp_path / "task"
    (task_root / "nested").mkdir(parents=True)
    (task_root / "z.txt").write_bytes(b"last")
    (task_root / "nested" / "a.bin").write_bytes(b"first\x00")
    (task_root / "ignored-link").symlink_to(task_root / "z.txt")

    assert task_directory_digest(task_root) == _manual_digest(task_root)


def test_fixture_release_loads_only_registry_tasks_and_groups_difficulty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _fixture_release(tmp_path, monkeypatch)

    release = load_registry_release(root / "registry.json")
    tasks = load_benchmark_tasks(root, release=release)
    groups = difficulty_groups(tasks)

    assert release.commit == benchmark.TASK_SNAPSHOT_COMMIT
    assert release.task_ids == ("task-a", "task-b")
    assert [task.task_id for task in tasks] == ["task-a", "task-b"]
    assert groups == {"easy": ("task-a",), "medium": (), "hard": ("task-b",)}
    assert all("difficulty" not in task.route_query for task in tasks)
    assert "archived-task" not in {task.task_id for task in tasks}


def test_release_validation_rejects_task_digest_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _fixture_release(tmp_path, monkeypatch)
    (root / "tasks" / "task-a" / "environment" / "input.txt").write_text(
        "tampered", encoding="utf-8"
    )

    with pytest.raises(ValueError, match=r"digest mismatch.*task-a"):
        validate_benchmark_release(root)


def test_release_validation_rejects_coordinated_task_and_registry_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _fixture_release(tmp_path, monkeypatch)
    task_root = root / "tasks" / "task-a"
    (task_root / "environment" / "input.txt").write_text("tampered", encoding="utf-8")
    registry = json.loads((root / "registry.json").read_text(encoding="utf-8"))
    registry[0]["tasks"][0]["digest"] = _manual_digest(task_root)
    (root / "registry.json").write_text(json.dumps(registry), encoding="utf-8")

    with pytest.raises(ValueError, match=r"registry sha256|roster sha256"):
        validate_benchmark_release(root)


def test_canonical_v1_1_release_uses_downloaded_artifact_root() -> None:
    assert benchmark.DEFAULT_RELEASE_ROOT == DATA_ROOT / "skillsbench" / "bench"


@pytest.mark.skipif(
    not benchmark.DEFAULT_REGISTRY_PATH.is_file(),
    reason="requires downloaded paper artifacts",
)
def test_canonical_v1_1_release_matches_registry_and_difficulty_groups() -> None:

    validation = validate_benchmark_release(benchmark.DEFAULT_RELEASE_ROOT)

    assert validation.release.dataset_id == "skillsbench@1.1"
    assert validation.release.commit == "55bfe693f2a19f6b2f29aca3f54fe98b9d994668"
    assert validation.task_count == 87
    assert {difficulty: len(ids) for difficulty, ids in validation.difficulty_groups.items()} == {
        "easy": 6,
        "medium": 53,
        "hard": 28,
    }
    assert validation.excluded_task_ids == ()
    assert validation.release.registry_sha256 == (
        "sha256:ade4beaad3092cdbe9870f54e6a3e222e71f53be3527ec539ae002e1d6e5f6dc"
    )

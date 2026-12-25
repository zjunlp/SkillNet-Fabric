from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import pytest

import skillfabric_experiments.skillsbench.aggregate as aggregate_module
from skillfabric_experiments.skillsbench.aggregate import (
    aggregate_run,
    publish_terminal_result_manifest,
)

TASKS = [
    {"task_id": "task-easy", "difficulty": "easy", "digest": "sha256:" + "1" * 64},
    {"task_id": "task-medium", "difficulty": "medium", "digest": "sha256:" + "1" * 64},
    {"task_id": "task-hard", "difficulty": "hard", "digest": "sha256:" + "1" * 64},
]
FORMAL_TASKS = [
    *TASKS,
    *[
        {
            "task_id": f"task-formal-{index:03d}",
            "difficulty": ("easy", "medium", "hard")[index % 3],
            "digest": "sha256:" + "1" * 64,
        }
        for index in range(84)
    ],
]


def _write_run_manifest(
    root: Path,
    tasks: list[dict[str, str]] | None = None,
) -> None:
    tasks = FORMAL_TASKS if tasks is None else tasks
    path = root / "run_manifest.json"
    if path.exists():
        return
    path.write_text(
        json.dumps(
            {
                "schema_version": 3,
                "created_at": "2027-01-01T00:00:00+00:00",
                "identity": {
                    "run_id": "formal-run",
                    "method_id": "skillfabric",
                    "condition": {
                        "condition_id": "skillfabric",
                        "selection_mode": "routed",
                        "requires_corpus": True,
                        "requires_package_store": True,
                        "requires_graph": True,
                        "uses_planner": True,
                        "skill_mode": "with-skill",
                    },
                    "model": "gpt-5.4-mini",
                    "reasoning_effort": "medium",
                    "candidate_corpus_sha256": "sha256:" + "3" * 64,
                    "method_metadata": {},
                    "graph_build_id": "graph-build",
                    "graph_workspace": str(root / "graph-workspace"),
                    "embedding": {"model_id": "openai/bge-m3", "dimension": 1024},
                    "benchmark_roster_sha256": "sha256:" + "4" * 64,
                    "trials": [1, 2, 3],
                    "max_selected_skills": 10,
                    "routing": {"seed_limit": 100, "expanded_limit": 1000, "max_depth": 2},
                    "parallelism": {"route": 8, "execute": 8, "server_rpm": 200},
                },
                "lineage": {"parent_run_id": None},
                "tasks": [
                    {
                        "task_id": task["task_id"],
                        "digest": task["digest"],
                        "difficulty": task["difficulty"],
                    }
                    for task in sorted(tasks, key=lambda item: str(item["task_id"]))
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )


def _write_canonical_result(
    root: Path,
    slot: int,
    task_id: str,
    *,
    status: str = "completed",
    reward: float | None = 1.0,
    error: str | None = None,
    verifier_error: str | None = None,
) -> Path:
    _write_run_manifest(root)
    path = root / f"trial-{slot:02d}" / task_id / "result.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "key": {"task_id": task_id, "trial": slot, "method_id": "skillfabric"},
                "model": "gpt-5.4-mini",
                "reasoning_effort": "medium",
                "task_digest": "sha256:" + "1" * 64,
                "prompt_sha256": "sha256:" + "2" * 64,
                "graph_build_id": "graph-build",
                "status": status,
                "reward": reward,
                "error": error,
                "verifier_error": verifier_error,
                "selected_canonical_ids": [],
                "attempts": [
                    {
                        "attempt": 1,
                        "status": "completed" if status == "completed" else "failed",
                        "artifact_paths": ["benchflow/job/rollout/result.json"],
                        "usage": {
                            "input_tokens": 10,
                            "output_tokens": 2,
                            "cache_read_input_tokens": 0,
                            "cache_write_input_tokens": 0,
                            "total_tokens": 12,
                            "attempts": 1,
                            "cost_usd": None,
                        },
                        "error": None if status == "completed" else (error or "failed"),
                    }
                ],
                "artifact_paths": ["benchflow/job/rollout/result.json"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def _write_result(
    root: Path,
    slot: int,
    task_id: str,
    *,
    status: str = "completed",
    reward: object = 1.0,
    error: object = None,
    verifier_error: object = None,
) -> Path:
    path = root / str(slot) / task_id / "result.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "task_id": task_id,
                "trial_slot": slot,
                "status": status,
                "rewards": {"reward": reward},
                "error": error,
                "verifier_error": verifier_error,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def _complete_roster(root: Path) -> None:
    rewards = {
        "task-easy": (0.2, 0.4, 0.6),
        "task-medium": (0.1, 0.3, 0.5),
        "task-hard": (0.0, 0.25, 1.0),
    }
    for slot in (1, 2, 3):
        for task_id, values in rewards.items():
            _write_result(root, slot, task_id, reward=values[slot - 1])


def _complete_formal_roster(root: Path, *, publish: bool = True) -> None:
    for slot in (1, 2, 3):
        for task in FORMAL_TASKS:
            _write_canonical_result(root, slot, task["task_id"])
    if publish:
        _write_terminal_result_manifest(root)


def _stub_formal_bootstrap(monkeypatch: pytest.MonkeyPatch) -> None:
    def bootstrap(scores: list[float], samples: int, _rng: object) -> tuple[float, float]:
        assert samples == 10_000
        return min(scores), max(scores)

    monkeypatch.setattr(aggregate_module, "_bootstrap_ci", bootstrap)


def _write_terminal_result_manifest(
    root: Path,
    tasks: list[dict[str, str]] | None = None,
) -> None:
    selection = root / "selection_manifest.json"
    closure = root / "package_closure.json"
    selection.write_text('{"fixture": "selection"}\n', encoding="utf-8")
    closure.write_text('{"fixture": "closure"}\n', encoding="utf-8")
    (root / "closure_report.json").write_text('{"fixture": "closure-report"}\n')
    (root / "summary.json").write_text('{"fixture": "summary"}\n')
    publish_terminal_result_manifest(root, FORMAL_TASKS if tasks is None else tasks)


def _rewrite_terminal_manifest(root: Path, payload: object, *, canonical: bool = True) -> None:
    encoded = (
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        if canonical
        else json.dumps(payload)
    )
    (root / "terminal_results.json").write_text(encoded, encoding="utf-8")


def test_aggregates_continuous_rewards_by_task_then_equal_macro(tmp_path: Path) -> None:
    _complete_roster(tmp_path)

    report = aggregate_run(tmp_path, TASKS, bootstrap_samples=10_000, seed=2027)

    tasks = {item["task_id"]: item for item in report["tasks"]}
    assert tasks["task-easy"]["trial_scores"] == [0.2, 0.4, 0.6]
    assert tasks["task-easy"]["mean"] == pytest.approx(0.4)
    assert tasks["task-medium"]["mean"] == pytest.approx(0.3)
    assert tasks["task-hard"]["mean"] == pytest.approx(1.25 / 3)
    assert report["aggregates"]["Overall"]["mean"] == pytest.approx((0.4 + 0.3 + (1.25 / 3)) / 3)
    assert report["aggregates"]["Easy"]["mean"] == pytest.approx(0.4)
    assert report["aggregates"]["Medium"]["mean"] == pytest.approx(0.3)
    assert report["aggregates"]["Hard"]["mean"] == pytest.approx(1.25 / 3)
    assert report["bootstrap"] == {
        "confidence_level": 0.95,
        "resamples": 10_000,
        "seed": 2027,
        "unit": "task",
    }
    assert json.loads((tmp_path / "aggregate.json").read_text()) == report


def test_bootstrap_is_deterministic_and_keeps_trials_as_one_task_score(tmp_path: Path) -> None:
    _complete_roster(tmp_path)

    first = aggregate_run(tmp_path, TASKS, bootstrap_samples=10_000, seed=2027)
    second = aggregate_run(tmp_path, TASKS, bootstrap_samples=10_000, seed=2027)

    assert first == second
    for difficulty in ("Easy", "Medium", "Hard"):
        aggregate = first["aggregates"][difficulty]
        assert aggregate["ci95"] == [aggregate["mean"], aggregate["mean"]]


def test_formal_layout_ignores_nested_benchflow_result_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _complete_formal_roster(tmp_path, publish=False)
    nested = tmp_path / "trial-01" / "task-easy" / "benchflow" / "rollout" / "result.json"
    nested.parent.mkdir(parents=True)
    nested.write_text('{"native": true}\n', encoding="utf-8")
    _write_terminal_result_manifest(tmp_path)
    _stub_formal_bootstrap(monkeypatch)

    report = aggregate_run(tmp_path, FORMAL_TASKS)

    assert report["terminal_result_count"] == 261


def test_terminal_manifest_accepts_run_provenance(tmp_path: Path) -> None:
    _complete_formal_roster(tmp_path, publish=False)
    manifest = tmp_path / "run_manifest.json"
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["provenance"] = {
        "git_commit": "a" * 40,
        "software_version": "0.2.0",
    }
    manifest.write_text(json.dumps(payload) + "\n", encoding="utf-8")

    _write_terminal_result_manifest(tmp_path)

    assert (tmp_path / "terminal_results.json").is_file()


def test_terminal_manifest_records_safe_verifier_output_symlink(tmp_path: Path) -> None:
    _complete_formal_roster(tmp_path, publish=False)
    target = (
        tmp_path
        / "trial-01"
        / "task-easy"
        / "benchflow"
        / "jobs"
        / "task-easy-job"
        / "task-easy__run-1"
        / "verifier"
        / "outputs"
        / "part_meshes"
        / "cabin.obj"
    )
    link = (
        tmp_path
        / "trial-01"
        / "task-easy"
        / "benchflow"
        / "jobs"
        / "task-easy-job"
        / "task-easy__run-1"
        / "verifier"
        / "outputs"
        / "links"
        / "cabin.obj"
    )
    target.parent.mkdir(parents=True)
    target.write_bytes(b"mesh\n")
    link.parent.mkdir(parents=True)
    link.symlink_to("../part_meshes/cabin.obj")

    _write_terminal_result_manifest(tmp_path)

    payload = json.loads((tmp_path / "terminal_results.json").read_text(encoding="utf-8"))
    slot = next(item for item in payload["slots"] if item["root"] == "trial-01/task-easy")
    assert slot["links"] == [
        {
            "path": (
                "benchflow/jobs/task-easy-job/task-easy__run-1/verifier/outputs/links/cabin.obj"
            ),
            "target": "../part_meshes/cabin.obj",
        }
    ]


@pytest.mark.parametrize("target", ["/tmp/outside.obj", "../../../../outside.obj"])
def test_terminal_manifest_rejects_unsafe_verifier_output_symlink(
    tmp_path: Path,
    target: str,
) -> None:
    _complete_formal_roster(tmp_path, publish=False)
    link = (
        tmp_path
        / "trial-01"
        / "task-easy"
        / "benchflow"
        / "jobs"
        / "task-easy-job"
        / "task-easy__run-1"
        / "verifier"
        / "outputs"
        / "links"
        / "cabin.obj"
    )
    link.parent.mkdir(parents=True)
    link.symlink_to(target)

    with pytest.raises(ValueError, match="symlink"):
        _write_terminal_result_manifest(tmp_path)


def test_terminal_manifest_v2_remains_verifiable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _complete_formal_roster(tmp_path, publish=False)
    _write_terminal_result_manifest(tmp_path)
    payload = json.loads((tmp_path / "terminal_results.json").read_text(encoding="utf-8"))
    payload["schema_version"] = 2
    for slot in payload["slots"]:
        slot.pop("link_count")
        slot.pop("links")
    _rewrite_terminal_manifest(tmp_path, payload)

    _stub_formal_bootstrap(monkeypatch)
    report = aggregate_run(tmp_path, FORMAL_TASKS)

    assert report["terminal_result_count"] == 261


def test_formal_layout_requires_terminal_result_manifest(tmp_path: Path) -> None:
    _complete_formal_roster(tmp_path)
    (tmp_path / "terminal_results.json").unlink()

    with pytest.raises(ValueError, match="terminal result manifest"):
        aggregate_run(tmp_path, FORMAL_TASKS, bootstrap_samples=20)


def test_formal_layout_rejects_public_result_reward_drift(tmp_path: Path) -> None:
    _complete_formal_roster(tmp_path)
    result_path = tmp_path / "trial-01" / "task-easy" / "result.json"
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    payload["reward"] = 0.25
    result_path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="terminal result manifest"):
        aggregate_run(tmp_path, FORMAL_TASKS, bootstrap_samples=20)


def test_formal_layout_rejects_native_evidence_drift(tmp_path: Path) -> None:
    _complete_formal_roster(tmp_path, publish=False)
    native = tmp_path / "trial-01" / "task-easy" / "benchflow" / "native" / "config.json"
    native.parent.mkdir(parents=True)
    native.write_text('{"native": "original"}\n', encoding="utf-8")
    _write_terminal_result_manifest(tmp_path)
    native.write_text('{"native": "tampered"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="terminal result manifest"):
        aggregate_run(tmp_path, FORMAL_TASKS, bootstrap_samples=20)


def test_formal_aggregation_parses_only_the_manifest_bytes_bound_by_the_closure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _complete_formal_roster(tmp_path)
    original_read_text = Path.read_text

    def forbid_manifest_path_read(self: Path, *args, **kwargs):
        if self.name == "run_manifest.json":
            raise AssertionError("formal identity must use closure-bound manifest bytes")
        return original_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", forbid_manifest_path_read)
    _stub_formal_bootstrap(monkeypatch)

    report = aggregate_run(tmp_path, FORMAL_TASKS)

    assert report["run_identity"]["run_id"] == "formal-run"
    assert report["run_identity"]["graph_workspace"] == str(tmp_path / "graph-workspace")
    assert report["run_identity"]["embedding"] == {
        "model_id": "openai/bge-m3",
        "dimension": 1024,
    }


def test_terminal_result_manifest_v3_records_complete_slot_and_run_evidence(
    tmp_path: Path,
) -> None:
    _complete_formal_roster(tmp_path, publish=False)
    native = tmp_path / "trial-01" / "task-easy" / "benchflow" / "native.json"
    native.parent.mkdir(parents=True)
    native.write_text('{"native": true}\n', encoding="utf-8")
    _write_terminal_result_manifest(tmp_path)

    payload = json.loads((tmp_path / "terminal_results.json").read_text())

    assert payload["schema_version"] == 3
    assert payload["slot_count"] == 261
    assert [item["path"] for item in payload["run_evidence"]["files"]] == sorted(
        [
            "closure_report.json",
            "summary.json",
        ]
    )
    first = payload["slots"][0]
    assert first["task_id"] == "task-easy"
    assert first["trial"] == 1
    assert first["root"] == "trial-01/task-easy"
    assert {item["path"] for item in first["files"]} >= {
        "result.json",
        "benchflow/native.json",
    }
    assert first["link_count"] == 0
    assert first["links"] == []


def test_slot_capture_rechecks_trial_roster_after_scanning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _complete_formal_roster(tmp_path, publish=False)
    original_scan = aggregate_module._scan_slot_tree
    injected = False

    def inject_extra_task_after_first_slot(directory_fd: int, *, allow_links: bool):
        nonlocal injected
        result = original_scan(directory_fd, allow_links=allow_links)
        if not injected:
            injected = True
            (tmp_path / "trial-01" / "unexpected-task").mkdir()
        return result

    monkeypatch.setattr(
        aggregate_module,
        "_scan_slot_tree",
        inject_extra_task_after_first_slot,
    )

    with pytest.raises(ValueError, match="terminal result manifest"):
        _write_terminal_result_manifest(tmp_path)


@pytest.mark.parametrize("mutation", ["add", "replace"])
def test_slot_capture_rechecks_recursive_directory_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutation: str,
) -> None:
    _complete_formal_roster(tmp_path, publish=False)
    evidence_root = tmp_path / "trial-01" / "task-easy" / "evidence"
    evidence_root.mkdir()
    evidence = evidence_root / "watched.txt"
    evidence.write_text("original\n", encoding="utf-8")
    original_read = aggregate_module._read_regular_at
    injected = False

    def mutate_after_read(parent_fd: int, name: str, *, label: str):
        nonlocal injected
        encoded = original_read(parent_fd, name, label=label)
        if name == "watched.txt" and not injected:
            injected = True
            if mutation == "add":
                (evidence_root / "late.txt").write_text("late\n", encoding="utf-8")
            else:
                evidence.unlink()
                evidence.write_text("replacement\n", encoding="utf-8")
        return encoded

    monkeypatch.setattr(aggregate_module, "_read_regular_at", mutate_after_read)

    with pytest.raises(ValueError, match="terminal result manifest"):
        _write_terminal_result_manifest(tmp_path)


def test_regular_file_read_rejects_in_place_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evidence = tmp_path / "evidence.bin"
    evidence.write_bytes(b"a" * (2 * 1024 * 1024))
    original_read = aggregate_module.os.read
    mutated = False

    def mutate_during_read(descriptor: int, size: int):
        nonlocal mutated
        chunk = original_read(descriptor, size)
        if chunk and not mutated:
            mutated = True
            evidence.write_bytes(b"changed-size\n")
        return chunk

    monkeypatch.setattr(aggregate_module.os, "read", mutate_during_read)
    parent_fd = aggregate_module._open_directory(tmp_path, label="test root")
    try:
        with pytest.raises(ValueError, match="terminal result manifest"):
            aggregate_module._read_regular_at(
                parent_fd,
                evidence.name,
                label="test evidence",
            )
    finally:
        os.close(parent_fd)


def test_immutable_manifest_rejects_hidden_symlink(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _complete_formal_roster(tmp_path)
    manifest = tmp_path / "terminal_results.json"
    external = tmp_path.parent / f"{tmp_path.name}-external-terminal.json"
    external.write_bytes(manifest.read_bytes())
    manifest.unlink()
    manifest.symlink_to(external)
    original_is_symlink = Path.is_symlink

    def hide_terminal_symlink(self: Path) -> bool:
        if self == manifest:
            return False
        return original_is_symlink(self)

    monkeypatch.setattr(Path, "is_symlink", hide_terminal_symlink)

    with pytest.raises(ValueError, match="terminal result manifest"):
        publish_terminal_result_manifest(tmp_path, FORMAL_TASKS)


def test_immutable_manifest_file_exists_race_rejects_hidden_symlink(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _complete_formal_roster(tmp_path)
    manifest = tmp_path / "terminal_results.json"
    external = tmp_path.parent / f"{tmp_path.name}-racing-terminal.json"
    external.write_bytes(manifest.read_bytes())
    manifest.unlink()
    original_is_symlink = Path.is_symlink

    def hide_terminal_symlink(self: Path) -> bool:
        if self == manifest:
            return False
        return original_is_symlink(self)

    def publish_racing_symlink(*_args, **_kwargs):
        manifest.symlink_to(external)
        raise FileExistsError

    monkeypatch.setattr(Path, "is_symlink", hide_terminal_symlink)
    monkeypatch.setattr(aggregate_module.os, "link", publish_racing_symlink)

    with pytest.raises(ValueError, match="terminal result manifest"):
        publish_terminal_result_manifest(tmp_path, FORMAL_TASKS)


@pytest.mark.parametrize("mutation", ["delete", "add"])
def test_formal_layout_rejects_changed_slot_evidence(tmp_path: Path, mutation: str) -> None:
    _complete_formal_roster(tmp_path, publish=False)
    evidence = tmp_path / "trial-01" / "task-easy" / "benchflow" / "native.json"
    evidence.parent.mkdir(parents=True)
    evidence.write_text('{"native": true}\n', encoding="utf-8")
    _write_terminal_result_manifest(tmp_path)
    if mutation == "delete":
        evidence.unlink()
    else:
        (evidence.parent / "extra.json").write_text('{"extra": true}\n')

    with pytest.raises(ValueError, match="terminal result manifest"):
        aggregate_run(tmp_path, FORMAL_TASKS, bootstrap_samples=20)


@pytest.mark.parametrize("kind", ["symlink", "fifo"])
def test_formal_layout_rejects_indirect_or_special_slot_evidence(
    tmp_path: Path,
    kind: str,
) -> None:
    _complete_formal_roster(tmp_path)
    evidence = tmp_path / "trial-01" / "task-easy" / "unsafe"
    if kind == "symlink":
        evidence.symlink_to("result.json")
    else:
        os.mkfifo(evidence)

    with pytest.raises(ValueError, match="terminal result manifest"):
        aggregate_run(tmp_path, FORMAL_TASKS, bootstrap_samples=20)


@pytest.mark.parametrize(
    "relative",
    ["closure_report.json", "summary.json"],
)
def test_formal_layout_rejects_run_evidence_drift(tmp_path: Path, relative: str) -> None:
    _complete_formal_roster(tmp_path)
    (tmp_path / relative).write_text('{"tampered": true}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="terminal result manifest"):
        aggregate_run(tmp_path, FORMAL_TASKS, bootstrap_samples=20)


def test_terminal_manifest_freezes_task_preparation_reuse_manifest(
    tmp_path: Path,
) -> None:
    _complete_formal_roster(tmp_path, publish=False)
    preparations = tmp_path / "preparations"
    for task in FORMAL_TASKS:
        task_root = preparations / task["task_id"]
        task_root.mkdir(parents=True)
        (task_root / "prepared.json").write_text(
            '{"fixture": "prepared"}\n',
            encoding="utf-8",
        )
    reuse_manifest = preparations / "_reuse_manifest.json"
    reuse_manifest.write_text(
        '{"schema_version": 1}\n',
        encoding="utf-8",
    )

    _write_terminal_result_manifest(tmp_path)

    terminal = json.loads((tmp_path / "terminal_results.json").read_text())
    evidence = {item["path"]: item["sha256"] for item in terminal["run_evidence"]["files"]}
    assert evidence["preparations/_reuse_manifest.json"] == (
        "sha256:" + hashlib.sha256(reuse_manifest.read_bytes()).hexdigest()
    )

    reuse_manifest.write_text(
        '{"schema_version": 2}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="terminal result manifest"):
        aggregate_run(tmp_path, FORMAL_TASKS)


def test_optional_missing_package_report_is_frozen_as_run_evidence(tmp_path: Path) -> None:
    _complete_formal_roster(tmp_path, publish=False)
    missing = tmp_path / "missing_packages.json"
    missing.write_text('{"fixture": "missing"}\n', encoding="utf-8")
    _write_terminal_result_manifest(tmp_path)
    payload = json.loads((tmp_path / "terminal_results.json").read_text())

    assert "missing_packages.json" in {item["path"] for item in payload["run_evidence"]["files"]}

    missing.write_text('{"fixture": "tampered"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="terminal result manifest"):
        aggregate_run(tmp_path, FORMAL_TASKS, bootstrap_samples=20)


def test_root_lock_contents_are_excluded_but_indirect_lock_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _complete_formal_roster(tmp_path, publish=False)
    lock = tmp_path / "trial-01" / "task-easy" / ".execute.lock"
    lock.write_text("before\n", encoding="utf-8")
    _write_terminal_result_manifest(tmp_path)
    lock.write_text("after\n", encoding="utf-8")
    _stub_formal_bootstrap(monkeypatch)

    aggregate_run(tmp_path, FORMAL_TASKS)

    lock.unlink()
    lock.symlink_to("result.json")
    with pytest.raises(ValueError, match="terminal result manifest"):
        aggregate_run(tmp_path, FORMAL_TASKS, bootstrap_samples=20)


@pytest.mark.parametrize("field", ["schema", "path", "count", "canonical"])
def test_terminal_result_manifest_rejects_invalid_v2_encoding(
    tmp_path: Path,
    field: str,
) -> None:
    _complete_formal_roster(tmp_path)
    payload = json.loads((tmp_path / "terminal_results.json").read_text())
    canonical = True
    if field == "schema":
        payload["schema_version"] = 1
    elif field == "path":
        payload["slots"][0]["files"][0]["path"] = "../escape"
    elif field == "count":
        payload["slots"][0]["file_count"] += 1
    else:
        canonical = False
    _rewrite_terminal_manifest(tmp_path, payload, canonical=canonical)

    with pytest.raises(ValueError, match="terminal result manifest"):
        aggregate_run(tmp_path, FORMAL_TASKS, bootstrap_samples=20)


def test_formal_layout_requires_all_87_tasks(tmp_path: Path) -> None:
    for slot in (1, 2, 3):
        for task in TASKS:
            _write_canonical_result(tmp_path, slot, str(task["task_id"]))

    with pytest.raises(ValueError, match="87 tasks"):
        aggregate_run(tmp_path, TASKS, bootstrap_samples=20)


def test_run_manifest_always_selects_formal_layout(tmp_path: Path) -> None:
    _complete_roster(tmp_path)
    _write_run_manifest(tmp_path)

    with pytest.raises(ValueError, match="87 tasks"):
        aggregate_run(tmp_path, TASKS, bootstrap_samples=20)


def test_formal_layout_never_falls_back_to_legacy_trial_aliases(tmp_path: Path) -> None:
    _complete_formal_roster(tmp_path)
    result_path = tmp_path / "trial-02" / "task-easy" / "result.json"
    result_path.unlink()
    _write_result(tmp_path, 2, "task-easy", reward=1.0)

    with pytest.raises(ValueError, match="missing terminal result"):
        aggregate_run(tmp_path, FORMAL_TASKS)


def test_formal_layout_requires_canonical_trial_record(tmp_path: Path) -> None:
    _complete_roster(tmp_path)
    for slot in (1, 2, 3):
        (tmp_path / str(slot)).rename(tmp_path / f"trial-{slot:02d}")

    with pytest.raises(ValueError, match="run_manifest"):
        aggregate_run(tmp_path, TASKS)


def test_formal_layout_rejects_direct_legacy_duplicate(tmp_path: Path) -> None:
    _complete_formal_roster(tmp_path)
    _write_result(tmp_path, 1, "task-easy", reward=1.0)

    with pytest.raises(ValueError, match="unexpected terminal result"):
        aggregate_run(tmp_path, FORMAL_TASKS)


def test_formal_layout_rejects_extra_result_symlink_alias(tmp_path: Path) -> None:
    _complete_formal_roster(tmp_path)
    alias = tmp_path / "trial-04" / "task-easy" / "result.json"
    alias.parent.mkdir(parents=True)
    alias.symlink_to(tmp_path / "trial-01" / "task-easy" / "result.json")

    with pytest.raises(ValueError, match="unexpected terminal result"):
        aggregate_run(tmp_path, FORMAL_TASKS)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("model", "gpt-5.6-terra"),
        ("reasoning_effort", "xhigh"),
        ("graph_build_id", "other-build"),
        ("task_digest", "sha256:" + "9" * 64),
    ],
)
def test_formal_layout_rejects_result_identity_mismatch(
    tmp_path: Path,
    field: str,
    value: str,
) -> None:
    _complete_formal_roster(tmp_path)
    path = tmp_path / "trial-01" / "task-easy" / "result.json"
    payload = json.loads(path.read_text())
    payload[field] = value
    path.write_text(json.dumps(payload) + "\n")
    (tmp_path / "terminal_results.json").unlink()
    publish_terminal_result_manifest(tmp_path, FORMAL_TASKS)

    with pytest.raises(ValueError, match="run manifest"):
        aggregate_run(tmp_path, FORMAL_TASKS)


def test_formal_completed_result_requires_execution_attempt(tmp_path: Path) -> None:
    _complete_formal_roster(tmp_path)
    path = tmp_path / "trial-01" / "task-easy" / "result.json"
    payload = json.loads(path.read_text())
    payload["attempts"] = []
    path.write_text(json.dumps(payload) + "\n")
    (tmp_path / "terminal_results.json").unlink()
    publish_terminal_result_manifest(tmp_path, FORMAL_TASKS)

    with pytest.raises(ValueError, match="execution attempt"):
        aggregate_run(tmp_path, FORMAL_TASKS)


@pytest.mark.parametrize("missing", [(1, "task-easy"), (3, "task-hard")])
def test_rejects_missing_terminal_slot(tmp_path: Path, missing: tuple[int, str]) -> None:
    _complete_roster(tmp_path)
    (tmp_path / str(missing[0]) / missing[1] / "result.json").unlink()

    with pytest.raises(ValueError, match="missing terminal result"):
        aggregate_run(tmp_path, TASKS)


def test_rejects_corrupt_or_extra_terminal_slots(tmp_path: Path) -> None:
    _complete_roster(tmp_path)
    (tmp_path / "2" / "task-easy" / "result.json").write_text("not json\n", encoding="utf-8")

    with pytest.raises(ValueError, match="invalid terminal result"):
        aggregate_run(tmp_path, TASKS)

    _write_result(tmp_path, 2, "task-easy", reward=0.4)
    _write_result(tmp_path, 4, "task-easy", reward=0.4)
    with pytest.raises(ValueError, match="unexpected terminal result"):
        aggregate_run(tmp_path, TASKS)


@pytest.mark.parametrize("status", ["awaiting", "awaiting_materialization", "running"])
def test_rejects_awaiting_nonterminal_states(tmp_path: Path, status: str) -> None:
    _complete_roster(tmp_path)
    _write_result(tmp_path, 1, "task-easy", status=status, reward=None)

    with pytest.raises(ValueError, match="not terminal"):
        aggregate_run(tmp_path, TASKS)


@pytest.mark.parametrize(
    ("reward", "error", "verifier_error"),
    [
        (math.nan, None, None),
        (math.inf, None, None),
        (-0.1, None, None),
        (1.1, None, None),
        ("1.0", None, None),
        (1.0, "execution failed", None),
        (1.0, None, "verifier failed"),
    ],
)
def test_completed_requires_clean_errors_and_finite_unit_reward(
    tmp_path: Path,
    reward: object,
    error: object,
    verifier_error: object,
) -> None:
    _complete_roster(tmp_path)
    _write_result(
        tmp_path,
        1,
        "task-easy",
        reward=reward,
        error=error,
        verifier_error=verifier_error,
    )

    with pytest.raises(ValueError, match="completed terminal result"):
        aggregate_run(tmp_path, TASKS)


@pytest.mark.parametrize(
    "status",
    [
        "route_failed",
        "package_resolution_failed",
        "planning_failed",
        "execution_failed",
        "verifier_failed",
    ],
)
def test_explicit_terminal_failures_score_zero(tmp_path: Path, status: str) -> None:
    _complete_roster(tmp_path)
    _write_result(
        tmp_path,
        1,
        "task-easy",
        status=status,
        reward=0.99,
        error="failure detail",
    )

    report = aggregate_run(tmp_path, TASKS, bootstrap_samples=20)

    task = next(item for item in report["tasks"] if item["task_id"] == "task-easy")
    assert task["trial_scores"] == [0.0, 0.4, 0.6]
    assert task["mean"] == pytest.approx(1.0 / 3)

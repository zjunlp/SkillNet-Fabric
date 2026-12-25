from __future__ import annotations

import stat
from pathlib import Path

import pytest

from skillfabric_experiments.agentskillos.runtime import ExecutionRuntime


def test_runtime_contains_only_workspace_and_project_skills() -> None:
    runtime = ExecutionRuntime.create("example/task")

    try:
        assert runtime.workspace == runtime.root / "workspace"
        assert runtime.skills_dir == runtime.root / ".claude" / "skills"
        assert runtime.workspace.is_dir()
        assert runtime.skills_dir.is_dir()
        assert not (runtime.root / ".env").exists()
    finally:
        root = runtime.root
        runtime.cleanup()

    assert not root.exists()


def test_runtime_publishes_only_workspace(tmp_path: Path) -> None:
    runtime = ExecutionRuntime.create("example")
    destination = tmp_path / "run" / "workspace"

    try:
        skill_dir = runtime.skills_dir / "demo"
        skill_dir.mkdir()
        (skill_dir / "runtime-only.txt").write_text("private\n", encoding="utf-8")
        (runtime.workspace / "answer.txt").write_text("done\n", encoding="utf-8")

        runtime.publish_workspace(destination)

        assert (destination / "answer.txt").read_text(encoding="utf-8") == "done\n"
        assert not (destination / ".claude").exists()
        assert not (destination / ".env").exists()
        assert not (destination / "runtime-only.txt").exists()
    finally:
        runtime.cleanup()


def test_runtime_installs_private_env_outside_published_workspace(tmp_path: Path) -> None:
    source = tmp_path / "experiment.env"
    source.write_text("SERVICE_TOKEN=test-secret\n", encoding="utf-8")
    runtime = ExecutionRuntime.create("example")
    destination = tmp_path / "run" / "workspace"

    try:
        installed = runtime.install_env_file(source)
        (runtime.workspace / "answer.txt").write_text("done\n", encoding="utf-8")

        assert installed == runtime.root / ".env"
        assert installed.read_text(encoding="utf-8") == "SERVICE_TOKEN=test-secret\n"
        assert stat.S_IMODE(installed.stat().st_mode) == 0o600

        runtime.publish_workspace(destination)

        assert (destination / "answer.txt").is_file()
        assert not (destination / ".env").exists()
    finally:
        root = runtime.root
        runtime.cleanup()

    assert not root.exists()


def test_runtime_publish_failure_preserves_existing_destination(tmp_path: Path) -> None:
    runtime = ExecutionRuntime.create("example")
    destination = tmp_path / "run" / "workspace"
    destination.mkdir(parents=True)
    marker = destination / "preserve.txt"
    marker.write_text("existing\n", encoding="utf-8")
    (runtime.workspace / "answer.txt").write_text("new\n", encoding="utf-8")

    try:
        with pytest.raises(FileExistsError, match="destination already exists"):
            runtime.publish_workspace(destination)
    finally:
        runtime.cleanup()

    assert marker.read_text(encoding="utf-8") == "existing\n"
    assert sorted(path.name for path in destination.parent.iterdir()) == ["workspace"]

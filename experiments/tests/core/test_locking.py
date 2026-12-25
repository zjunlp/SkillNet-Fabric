from __future__ import annotations

from pathlib import Path

import pytest

from skillfabric_experiments.core.locking import FileLock, LockUnavailableError


def test_file_lock_is_exclusive_and_reusable(tmp_path: Path) -> None:
    path = tmp_path / "run.lock"

    with (
        FileLock(path),
        pytest.raises(LockUnavailableError, match="already held"),
        FileLock(path),
    ):
        pass

    with FileLock(path):
        assert path.is_file()


def test_file_lock_rejects_symlink_target(tmp_path: Path) -> None:
    target = tmp_path / "target"
    target.write_text("", encoding="utf-8")
    link = tmp_path / "run.lock"
    link.symlink_to(target)

    with pytest.raises(ValueError, match="symlink"), FileLock(link):
        pass


def test_file_lock_rejects_symlink_parent(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    linked = tmp_path / "linked"
    linked.symlink_to(real, target_is_directory=True)

    with pytest.raises(ValueError, match="symlink"), FileLock(linked / "run.lock"):
        pass

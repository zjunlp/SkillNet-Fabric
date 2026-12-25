from __future__ import annotations

import os
from fcntl import LOCK_EX, LOCK_NB, LOCK_UN, flock
from pathlib import Path
from types import TracebackType

from skillfabric_experiments.core.values import reject_symlink_components


class LockUnavailableError(RuntimeError):
    """Raised when another process owns an experiment workspace lock."""


class FileLock:
    """Non-blocking advisory lock backed by one no-follow regular file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._descriptor = -1

    def __enter__(self) -> FileLock:
        if self._descriptor >= 0:
            raise RuntimeError("file lock is already open")
        reject_symlink_components(self.path, "lock")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        reject_symlink_components(self.path, "lock")
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_CLOEXEC", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0)
        try:
            descriptor = os.open(self.path, flags, 0o644)
        except OSError as error:
            raise ValueError(
                f"lock path must be a regular file without symlinks: {self.path}"
            ) from error
        try:
            flock(descriptor, LOCK_EX | LOCK_NB)
        except BlockingIOError as error:
            os.close(descriptor)
            raise LockUnavailableError(f"experiment lock is already held: {self.path}") from error
        self._descriptor = descriptor
        return self

    def __exit__(
        self,
        _error_type: type[BaseException] | None,
        _error: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        descriptor = self._descriptor
        if descriptor < 0:
            return
        self._descriptor = -1
        try:
            flock(descriptor, LOCK_UN)
        finally:
            os.close(descriptor)

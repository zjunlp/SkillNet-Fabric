"""Validated publication of optimized graphs into formal AgentSkillOS tiers."""

from __future__ import annotations

import ctypes
import os
import shutil
import stat
import tempfile
from pathlib import Path
from typing import Any

from skillfabric_experiments.agentskillos.config import (
    TIER_SKILL_DIRECTORIES,
    validate_graph_workspace,
)
from skillfabric_experiments.paths import OUTPUT_ROOT

FORMAL_GRAPH_ROOT = OUTPUT_ROOT / "graphs"

_AT_FDCWD = -100
_RENAME_EXCHANGE = 2


def formal_graph_workspace(tier: str) -> Path:
    """Return the only publishable workspace for one AgentSkillOS pool."""

    if tier not in TIER_SKILL_DIRECTORIES:
        raise ValueError(f"unsupported tier: {tier}")
    graph_id = {"seeds": "G_A53", "500": "G_A500", "1k": "G_A1K"}[tier]
    return FORMAL_GRAPH_ROOT / graph_id


def publish_graph_workspace(
    tier: str,
    source: str | Path,
    *,
    destination: str | Path | None = None,
) -> dict[str, Any]:
    """Validate, stage, and atomically publish one optimized AgentSkillOS graph."""

    target = Path(destination) if destination is not None else formal_graph_workspace(tier)
    source_path = Path(source).expanduser().absolute()
    target = target.expanduser().absolute()
    if source_path.is_symlink():
        raise ValueError("graph publication source may not be a symlink")
    if not source_path.is_dir():
        raise FileNotFoundError(f"graph publication source does not exist: {source_path}")
    _reject_symlink_path(source_path, label="graph publication source")
    if target.is_symlink():
        raise ValueError("formal graph workspace may not be a symlink")
    if target.exists() and not target.is_dir():
        raise ValueError("formal graph workspace must be a directory")
    source_resolved = source_path.resolve()
    target_resolved = target.resolve()
    if (
        source_resolved == target_resolved
        or source_resolved.is_relative_to(target_resolved)
        or target_resolved.is_relative_to(source_resolved)
    ):
        raise ValueError("graph publication source and destination must not overlap")
    _reject_runtime_only_content(source_path)

    source_validation = validate_graph_workspace(tier, source_path)
    _reject_symlink_path(target.parent, label="formal graph workspace")
    target.parent.mkdir(parents=True, exist_ok=True)
    _reject_symlink_path(target.parent, label="formal graph workspace")

    staging_root = Path(tempfile.mkdtemp(prefix=f".{target.name}.staging-", dir=target.parent))
    staged = staging_root / "workspace"
    preserve_staging = False
    replaced = target.exists()
    try:
        shutil.copytree(source_path, staged, symlinks=True, copy_function=shutil.copy2)
        staged_validation = validate_graph_workspace(tier, staged)
        if staged_validation != source_validation:
            raise ValueError("staged AgentSkillOS graph identity differs from its source")

        if replaced:
            _exchange_directories(staged, target)
        else:
            staged.replace(target)
        try:
            published_validation = validate_graph_workspace(tier, target)
            if published_validation != source_validation:
                raise ValueError("published AgentSkillOS graph identity differs from its source")
        except BaseException:
            try:
                if replaced:
                    _exchange_directories(staged, target)
                else:
                    target.replace(staged)
            except BaseException as rollback_error:
                preserve_staging = True
                raise RuntimeError(
                    f"graph publication validation and rollback both failed; "
                    f"recovery workspace: {staging_root}"
                ) from rollback_error
            raise
    finally:
        if not preserve_staging:
            _remove_tree(staging_root)

    _remove_tree(source_path)
    graph = source_validation["graph"]
    return {
        "tier": tier,
        "build_id": source_validation["build_id"],
        "workspace": str(target.resolve()),
        "graph": graph,
        "replaced": replaced,
    }


def finalize_graph_build_layout(
    tier: str,
    workspace: str | Path | None = None,
) -> dict[str, str]:
    """Persist the sanitized build log and remove empty successful-build staging."""

    target = Path(workspace) if workspace is not None else formal_graph_workspace(tier)
    target = target.expanduser().absolute()
    validate_graph_workspace(tier, target)

    work_root = target.with_name(f"{target.name}.work")
    candidate_root = target.with_name(f"{target.name}.candidate")
    build_log = target.with_name(f"{target.name}.log")
    pending_log = work_root / "build.log"

    _validate_staging_for_cleanup(work_root, allowed_files={Path("build.log")})
    _validate_staging_for_cleanup(candidate_root, allowed_files=set())
    if build_log.is_symlink() or (build_log.exists() and not build_log.is_file()):
        raise ValueError(f"formal build log must be a regular file: {build_log}")

    if pending_log.is_symlink():
        raise ValueError("working build log may not be a symlink")
    if pending_log.is_file():
        os.replace(pending_log, build_log)
    elif not build_log.is_file():
        raise FileNotFoundError(f"working build log does not exist: {pending_log}")

    _remove_tree(work_root)
    _remove_tree(candidate_root)
    return {
        "tier": tier,
        "workspace": str(target.resolve()),
        "build_log": str(build_log.resolve()),
    }


def _exchange_directories(left: Path, right: Path) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    renameat2 = getattr(libc, "renameat2", None)
    if renameat2 is None:
        raise RuntimeError("atomic directory exchange is unavailable on this platform")
    renameat2.argtypes = (
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    )
    renameat2.restype = ctypes.c_int
    result = renameat2(
        _AT_FDCWD,
        os.fsencode(left),
        _AT_FDCWD,
        os.fsencode(right),
        _RENAME_EXCHANGE,
    )
    if result != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), f"{left} <-> {right}")


def _reject_symlink_path(path: Path, *, label: str) -> None:
    candidate = path.absolute()
    while not candidate.exists() and not candidate.is_symlink():
        parent = candidate.parent
        if parent == candidate:
            raise ValueError(f"{label} has no existing filesystem ancestor")
        candidate = parent
    for component in (candidate, *candidate.parents):
        if component.is_symlink():
            raise ValueError(f"{label} may not traverse symlink: {component}")


def _reject_runtime_only_content(root: Path) -> None:
    for name in (".env", ".claude"):
        path = root / name
        if path.exists() or path.is_symlink():
            raise ValueError(f"graph publication source contains runtime-only content: {name}")
    runs = root / "runs"
    if runs.is_symlink() or (runs.exists() and (not runs.is_dir() or any(runs.iterdir()))):
        raise ValueError("graph publication source contains runtime-only content: runs")


def _validate_staging_for_cleanup(root: Path, *, allowed_files: set[Path]) -> None:
    if not root.exists() and not root.is_symlink():
        return
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"build staging root must be a non-symlink directory: {root}")
    _reject_symlink_path(root, label="build staging root")
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if path.is_symlink():
            raise ValueError(f"build staging contains recovery state: {relative}")
        if path.is_dir():
            continue
        if not path.is_file() or relative not in allowed_files:
            raise ValueError(f"build staging contains recovery state: {relative}")


def _remove_tree(root: Path) -> None:
    if not root.exists() and not root.is_symlink():
        return

    for path in (root, *root.rglob("*")):
        if path.is_symlink():
            continue
        mode = path.stat().st_mode | stat.S_IWUSR
        if path.is_dir():
            mode |= stat.S_IXUSR
        path.chmod(mode)

    def make_writable(function: Any, path: str, _error: Any) -> None:
        target = Path(path)
        target.parent.chmod(target.parent.stat().st_mode | stat.S_IWUSR | stat.S_IXUSR)
        target.chmod(target.stat().st_mode | stat.S_IWUSR | stat.S_IXUSR)
        function(path)

    shutil.rmtree(root, onerror=make_writable)


__all__ = [
    "finalize_graph_build_layout",
    "formal_graph_workspace",
    "publish_graph_workspace",
]

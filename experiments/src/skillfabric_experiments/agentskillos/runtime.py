"""Isolated lifecycle for one AgentSkillOS executor attempt."""

from __future__ import annotations

import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class ExecutionRuntime:
    """Keep runtime-only configuration separate from publishable task artifacts."""

    root: Path
    workspace: Path
    skills_dir: Path

    @classmethod
    def create(cls, task_id: str) -> ExecutionRuntime:
        safe_id = re.sub(r"[^A-Za-z0-9._-]+", "-", task_id).strip("-._") or "task"
        root = Path(tempfile.mkdtemp(prefix=f"agentskillos-{safe_id[:32]}-"))
        workspace = root / "workspace"
        skills_dir = root / ".claude" / "skills"
        try:
            workspace.mkdir()
            skills_dir.mkdir(parents=True)
        except BaseException:
            shutil.rmtree(root, ignore_errors=True)
            raise
        return cls(
            root=root,
            workspace=workspace,
            skills_dir=skills_dir,
        )

    def install_env_file(self, source: str | Path) -> Path:
        """Install private runtime configuration outside publishable artifacts."""

        source_path = Path(source).expanduser().resolve()
        if not source_path.is_file():
            raise FileNotFoundError(f"runtime env file does not exist: {source_path}")
        target = self.root / ".env"
        if target.exists():
            raise FileExistsError(f"runtime env file already exists: {target}")
        try:
            shutil.copyfile(source_path, target)
            target.chmod(0o600)
        except BaseException:
            target.unlink(missing_ok=True)
            raise
        return target

    def publish_workspace(self, destination: str | Path) -> None:
        """Copy the output workspace to same-filesystem staging, then publish atomically."""

        target = Path(destination).expanduser().absolute()
        if target.exists():
            raise FileExistsError(f"workspace destination already exists: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        staging_root = Path(tempfile.mkdtemp(prefix=f".{target.name}.staging-", dir=target.parent))
        staged_workspace = staging_root / target.name
        try:
            shutil.copytree(self.workspace, staged_workspace)
            staged_workspace.replace(target)
        finally:
            shutil.rmtree(staging_root, ignore_errors=True)

    def cleanup(self) -> None:
        """Remove the entire temporary runtime, including installed Skills."""

        shutil.rmtree(self.root, ignore_errors=True)

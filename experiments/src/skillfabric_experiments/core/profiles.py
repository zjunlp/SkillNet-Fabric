from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from skillfabric_experiments.core.config import ConfigError, load_config


class ProfileError(ValueError):
    """Raised when a named experiment profile is unsafe or missing."""


@dataclass(frozen=True, slots=True)
class ProfileLoader:
    root: Path

    def __post_init__(self) -> None:
        root = Path(self.root).expanduser()
        if root.is_symlink():
            raise ProfileError(f"profile root may not be a symlink: {root}")
        if not root.is_dir():
            raise ProfileError(f"profile root is not a directory: {root}")
        object.__setattr__(self, "root", root.resolve())

    def load(
        self,
        *names: str,
        overrides: tuple[str, ...] = (),
        include_defaults: bool = True,
    ) -> dict[str, Any]:
        paths = [self.root / "defaults.toml"] if include_defaults else []
        paths.extend(self._resolve_name(name) for name in names)
        try:
            return load_config(paths, overrides=overrides)
        except ConfigError as error:
            raise ProfileError(str(error)) from error

    def _resolve_name(self, name: str) -> Path:
        if not isinstance(name, str) or not name or "\\" in name:
            raise ProfileError(f"invalid experiment profile name: {name!r}")
        relative = PurePosixPath(name)
        if (
            relative.is_absolute()
            or not relative.parts
            or any(part in {"", ".", ".."} for part in relative.parts)
            or any(part.endswith(".toml") for part in relative.parts[:-1])
        ):
            raise ProfileError(f"invalid experiment profile name: {name!r}")
        if relative.suffix and relative.suffix != ".toml":
            raise ProfileError(f"experiment profile must use .toml: {name!r}")
        if relative.suffix != ".toml":
            relative = relative.with_suffix(".toml")

        path = self.root
        for part in relative.parts:
            path /= part
            if path.is_symlink():
                raise ProfileError(f"experiment profile may not be a symlink: {path}")
        if not path.is_file():
            raise ProfileError(f"experiment profile does not exist: {name!r}")
        return path

"""Reproducible experiments for SkillFabric."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("skillfabric-experiments")
except PackageNotFoundError:  # pragma: no cover - source tree without installation metadata.
    __version__ = "0.2.0"

__all__ = ["__version__"]

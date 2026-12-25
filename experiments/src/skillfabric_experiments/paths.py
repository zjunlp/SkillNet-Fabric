"""Canonical repository paths for experiments and downloaded artifacts."""

from pathlib import Path

# Profiles use paths relative to the parent of configs/. In a wheel this
# directory belongs to the package, so user data lives under the caller's cwd.
_PACKAGE = Path(__file__).resolve().parent
_BUNDLED = (_PACKAGE / "configs").is_dir()
EXPERIMENT_ROOT = _PACKAGE if _BUNDLED else _PACKAGE.parents[1]
REPOSITORY_ROOT = Path.cwd() if _BUNDLED else EXPERIMENT_ROOT.parent
CONFIG_ROOT = EXPERIMENT_ROOT / "configs"
ARTIFACTS_ROOT = REPOSITORY_ROOT / "experiments/hf-skillnet-fabric"
DATA_ROOT = ARTIFACTS_ROOT / "data"
OUTPUT_ROOT = REPOSITORY_ROOT / "experiments/outputs"
DEFAULT_ENV_FILE = REPOSITORY_ROOT / ".env"

__all__ = [
    "ARTIFACTS_ROOT",
    "CONFIG_ROOT",
    "DATA_ROOT",
    "DEFAULT_ENV_FILE",
    "EXPERIMENT_ROOT",
    "OUTPUT_ROOT",
    "REPOSITORY_ROOT",
]

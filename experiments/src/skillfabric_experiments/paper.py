"""The five published experiments and their shared release layout."""

from pathlib import Path

from skillfabric_experiments.core.profiles import ProfileLoader
from skillfabric_experiments.paths import CONFIG_ROOT

PROFILES = ProfileLoader(CONFIG_ROOT)
EXPERIMENTS = {
    "skillrouter": "skillrouter/main",
    "skillsbench": "skillsbench/main",
    "agentskillos": "agentskillos/main",
    "ablation": "agentskillos/ablation",
    "localization": "skillrouter/localization",
}
POOLS = ("seeds", "500", "1k")
BENCH_METHODS = ("skillfabric", "without_skills", "golden_skills", "skillrouter", "skillsvote")


def executors(benchmark: str) -> list[dict]:
    return PROFILES.load(f"{benchmark}/base")["run"]["executors"]


def bench_path(root: Path, method: str, model: str) -> Path:
    base = root if method == "skillfabric" else root / "baselines"
    return base / method / model


def scope_path(root: Path, model: str, condition: str) -> Path:
    scope = "full" if condition == "FULL" else f"L{int(condition[1:])}"
    return root / "results" / model / scope

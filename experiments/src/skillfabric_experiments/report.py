"""Recompute paper metrics from terminal records, independently of saved aggregates."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from skillfabric_experiments.core.artifacts import atomic_write_json, read_json_object
from skillfabric_experiments.paper import EXPERIMENTS


def read(path: Path) -> dict:
    return read_json_object(path, label=str(path))


def verify_selection(path: Path, selected: list[str] | tuple[str, ...]) -> None:
    """Match ordered IDs in a route or Explorer package to its terminal record."""
    compare([{"skill_id": skill} for skill in selected], read(path)["selected_skills"], str(path))


def compare(actual: Any, expected: Any, path: str) -> None:
    """Compare every computed field, allowing additional provenance in saved reports."""
    if isinstance(actual, dict) and isinstance(expected, dict):
        for key, value in actual.items():
            if key not in expected:
                raise ValueError(f"Missing field {path}.{key}")
            compare(value, expected[key], f"{path}.{key}")
        return
    if isinstance(actual, list) and isinstance(expected, list) and len(actual) == len(expected):
        for index, value in enumerate(actual):
            compare(value, expected[index], f"{path}[{index}]")
        return
    if type(actual) in (int, float) and type(expected) in (int, float):
        if math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-10):
            return
    elif type(actual) is type(expected) and actual == expected:
        return
    raise ValueError(f"{path}: computed {str(actual)[:150]}, recorded {str(expected)[:150]}")


@dataclass
class Report:
    artifacts: Path
    runs: Path
    verify: bool = False
    publish: bool = False
    checked: list[str] = field(default_factory=list)

    def summary(self, path: Path, values: dict) -> None:
        name = path.relative_to(self.runs).as_posix()
        if self.publish:
            if path.resolve().is_relative_to(self.artifacts.resolve()):
                raise ValueError(f"Refusing to write into the release: {name}")
            atomic_write_json(path, values)
        if self.verify:
            compare(values, read(path), name)
            self.checked.append(name)

    def compute(self, selected: list[str]) -> dict:
        from skillfabric_experiments.agentskillos.report import ablation, agentskillos
        from skillfabric_experiments.skillrouter.report import (
            localization,
            routing_inputs,
            skillrouter,
        )
        from skillfabric_experiments.skillsbench.report import skillsbench

        result = {}
        inputs = None
        for name in selected:
            root = self.runs / EXPERIMENTS[name]
            if name in ("skillrouter", "localization"):
                if inputs is None:
                    inputs = routing_inputs(self.artifacts)
                compute = skillrouter if name == "skillrouter" else localization
                result[name] = compute(self, root, *inputs)
            else:
                result[name] = {
                    "skillsbench": skillsbench,
                    "agentskillos": agentskillos,
                    "ablation": ablation,
                }[name](self, root)
        return result

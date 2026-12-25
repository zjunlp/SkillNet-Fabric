"""Standard-library resource preflight and stage telemetry."""

from __future__ import annotations

import json
import math
import os
import resource
import shutil
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from skillfabric_experiments.core.artifacts import atomic_write_jsonl, iter_jsonl

GIB = 1024**3
FORMAL_MIN_LOGICAL_CPUS = 64
FORMAL_MIN_AVAILABLE_MEMORY_BYTES = 96 * GIB
FORMAL_MIN_DISK_FREE_BYTES = 100 * GIB
FORMAL_MIN_OPEN_FILES = 32_768
DEFAULT_STAGE_MIN_AVAILABLE_MEMORY_BYTES = 16 * GIB


class ResourcePreflightError(RuntimeError):
    """The host cannot safely enter a formal or memory-heavy build stage."""


def sample_resources(workspace: str | Path) -> dict[str, int | float | str]:
    root = _existing_ancestor(Path(workspace))
    memory = _proc_kib_values(Path("/proc/meminfo"), ("MemAvailable",))
    process = _proc_kib_values(Path("/proc/self/status"), ("VmRSS", "VmHWM"))
    soft_limit, _hard_limit = resource.getrlimit(resource.RLIMIT_NOFILE)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    if soft_limit == resource.RLIM_INFINITY:
        soft_limit = 2**63 - 1
    return {
        "timestamp": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "logical_cpus": os.cpu_count() or 0,
        "mem_available_bytes": memory["MemAvailable"] * 1024,
        "process_rss_bytes": process["VmRSS"] * 1024,
        "process_hwm_bytes": process["VmHWM"] * 1024,
        "process_user_cpu_seconds": round(usage.ru_utime, 6),
        "process_system_cpu_seconds": round(usage.ru_stime, 6),
        "disk_free_bytes": shutil.disk_usage(root).free,
        "open_file_soft_limit": int(soft_limit),
    }


def validate_formal_server_profile(
    workspace: str | Path,
    *,
    sample: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    measured = dict(sample_resources(workspace) if sample is None else sample)
    requirements = {
        "logical_cpus": FORMAL_MIN_LOGICAL_CPUS,
        "mem_available_bytes": FORMAL_MIN_AVAILABLE_MEMORY_BYTES,
        "disk_free_bytes": FORMAL_MIN_DISK_FREE_BYTES,
        "open_file_soft_limit": FORMAL_MIN_OPEN_FILES,
    }
    failures: list[str] = []
    for field, minimum in requirements.items():
        value = measured.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            failures.append(f"{field}={value!r} requires >= {minimum}")
    if failures:
        raise ResourcePreflightError(
            "formal server resource preflight failed: " + "; ".join(failures)
        )
    return {
        "schema_version": 1,
        "ok": True,
        "requirements": requirements,
        "sample": measured,
    }


class ResourceUsageRecorder:
    """Append one bounded resource snapshot at each stage boundary."""

    def __init__(
        self,
        path: str | Path,
        *,
        workspace: str | Path,
        attempt: int,
        minimum_stage_memory_bytes: int = DEFAULT_STAGE_MIN_AVAILABLE_MEMORY_BYTES,
        sampler: Callable[[str | Path], dict[str, int | float | str]] = sample_resources,
        enforce_memory_floor: bool = True,
    ) -> None:
        if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 1:
            raise ValueError("resource usage attempt must be a positive integer")
        if (
            isinstance(minimum_stage_memory_bytes, bool)
            or not isinstance(minimum_stage_memory_bytes, int)
            or minimum_stage_memory_bytes < 1
        ):
            raise ValueError("minimum stage memory must be a positive integer")
        self.path = Path(path)
        self.workspace = Path(workspace)
        self.attempt = attempt
        self.minimum_stage_memory_bytes = minimum_stage_memory_bytes
        self.sampler = sampler
        self.enforce_memory_floor = enforce_memory_floor

    def stage_start(self, stage: str) -> dict[str, Any]:
        sample = self._sample(stage=stage, event="start")
        available = sample["mem_available_bytes"]
        if self.enforce_memory_floor and available < self.minimum_stage_memory_bytes:
            sample["event"] = "rejected"
            self._append(sample)
            raise ResourcePreflightError(
                f"stage {stage} rejected: mem_available_bytes={available} requires >= "
                f"{self.minimum_stage_memory_bytes}"
            )
        self._append(sample)
        return sample

    def stage_end(self, stage: str, *, wall_time_seconds: float) -> dict[str, Any]:
        if (
            isinstance(wall_time_seconds, bool)
            or not isinstance(wall_time_seconds, (int, float))
            or not math.isfinite(wall_time_seconds)
            or wall_time_seconds < 0
        ):
            raise ValueError("stage wall time must be a finite non-negative number")
        sample = self._sample(stage=stage, event="end")
        sample["wall_time_seconds"] = round(float(wall_time_seconds), 6)
        self._append(sample)
        return sample

    def _sample(self, *, stage: str, event: str) -> dict[str, Any]:
        if not isinstance(stage, str) or not stage:
            raise ValueError("resource stage must be a non-empty string")
        return {
            "schema_version": 1,
            "attempt": self.attempt,
            "stage": stage,
            "event": event,
            **self.sampler(self.workspace),
        }

    def _append(self, payload: dict[str, Any]) -> None:
        json.dumps(payload, allow_nan=False)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        rows = (
            list(iter_jsonl(self.path, label="resource usage"))
            if self.path.exists() or self.path.is_symlink()
            else []
        )
        rows.append(payload)
        atomic_write_jsonl(self.path, rows)


def _proc_kib_values(path: Path, fields: tuple[str, ...]) -> dict[str, int]:
    values: dict[str, int] = {}
    try:
        with path.open("r", encoding="ascii") as stream:
            for line in stream:
                name, separator, remainder = line.partition(":")
                if not separator or name not in fields:
                    continue
                parts = remainder.split()
                if len(parts) < 1 or not parts[0].isdigit():
                    raise ResourcePreflightError(f"invalid resource field {name} in {path}")
                values[name] = int(parts[0])
    except OSError as exc:
        raise ResourcePreflightError(f"cannot read resource data from {path}: {exc}") from exc
    missing = set(fields) - set(values)
    if missing:
        raise ResourcePreflightError(
            f"resource data {path} is missing fields: {', '.join(sorted(missing))}"
        )
    return values


def _existing_ancestor(path: Path) -> Path:
    candidate = path.absolute()
    while not candidate.exists():
        parent = candidate.parent
        if parent == candidate:
            raise ResourcePreflightError(f"workspace has no existing ancestor: {path}")
        candidate = parent
    if candidate.is_symlink():
        raise ResourcePreflightError(f"workspace ancestor may not be a symlink: {candidate}")
    return candidate


__all__ = [
    "DEFAULT_STAGE_MIN_AVAILABLE_MEMORY_BYTES",
    "GIB",
    "ResourcePreflightError",
    "ResourceUsageRecorder",
    "sample_resources",
    "validate_formal_server_profile",
]

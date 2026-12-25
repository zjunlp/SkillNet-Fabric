from __future__ import annotations

import json
from pathlib import Path

import pytest

from skillfabric_experiments.graph_build.large_scale.resources import (
    GIB,
    ResourcePreflightError,
    ResourceUsageRecorder,
    validate_formal_server_profile,
)


def _sample(**updates: int) -> dict[str, int | float | str]:
    sample: dict[str, int | float | str] = {
        "timestamp": "2026-07-19T00:00:00Z",
        "logical_cpus": 64,
        "mem_available_bytes": 100 * GIB,
        "process_rss_bytes": 2 * GIB,
        "process_hwm_bytes": 3 * GIB,
        "process_user_cpu_seconds": 1.25,
        "process_system_cpu_seconds": 0.5,
        "disk_free_bytes": 120 * GIB,
        "open_file_soft_limit": 65_535,
    }
    sample.update(updates)
    return sample


def test_formal_resource_preflight_accepts_locked_server_profile(tmp_path: Path) -> None:
    report = validate_formal_server_profile(tmp_path, sample=_sample())

    assert report["ok"] is True
    assert report["requirements"] == {
        "logical_cpus": 64,
        "mem_available_bytes": 96 * GIB,
        "disk_free_bytes": 100 * GIB,
        "open_file_soft_limit": 32_768,
    }


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("logical_cpus", 63),
        ("mem_available_bytes", (96 * GIB) - 1),
        ("disk_free_bytes", (100 * GIB) - 1),
        ("open_file_soft_limit", 32_767),
    ],
)
def test_formal_resource_preflight_fails_closed_per_requirement(
    tmp_path: Path,
    field: str,
    value: int,
) -> None:
    with pytest.raises(ResourcePreflightError, match=field):
        validate_formal_server_profile(tmp_path, sample=_sample(**{field: value}))


def test_resource_recorder_appends_stage_samples_and_enforces_memory_floor(
    tmp_path: Path,
) -> None:
    samples = iter([_sample(), _sample(mem_available_bytes=(16 * GIB) - 1)])
    recorder = ResourceUsageRecorder(
        tmp_path / "resource_usage.jsonl",
        workspace=tmp_path,
        attempt=2,
        minimum_stage_memory_bytes=16 * GIB,
        sampler=lambda _workspace: next(samples),
    )

    recorder.stage_start("contracts")
    with pytest.raises(ResourcePreflightError, match=r"indexes.*mem_available_bytes"):
        recorder.stage_start("indexes")

    rows = [
        json.loads(line)
        for line in (tmp_path / "resource_usage.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [(row["attempt"], row["stage"], row["event"]) for row in rows] == [
        (2, "contracts", "start"),
        (2, "indexes", "rejected"),
    ]


def test_resource_recorder_rejects_partial_existing_log_without_overwriting_it(
    tmp_path: Path,
) -> None:
    path = tmp_path / "resource_usage.jsonl"
    path.write_text('{"partial":', encoding="utf-8")
    recorder = ResourceUsageRecorder(
        path,
        workspace=tmp_path,
        attempt=2,
        sampler=lambda _workspace: _sample(),
    )

    with pytest.raises(ValueError, match="resource usage"):
        recorder.stage_start("contracts")

    assert path.read_text(encoding="utf-8") == '{"partial":'


def test_resource_recorder_rejects_nonfinite_telemetry(tmp_path: Path) -> None:
    recorder = ResourceUsageRecorder(
        tmp_path / "resource_usage.jsonl",
        workspace=tmp_path,
        attempt=1,
        sampler=lambda _workspace: _sample(),
    )

    with pytest.raises(ValueError, match="finite"):
        recorder.stage_end("contracts", wall_time_seconds=float("nan"))

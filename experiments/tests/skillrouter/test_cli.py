from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from skillfabric_experiments.skillrouter.capabilities import PreflightReport
from skillfabric_experiments.skillrouter.cli import default_dependencies, main
from skillfabric_experiments.skillrouter.models import (
    CapabilityBlocker,
    CapabilityReport,
    MethodMetadata,
)


def _output(capsys: pytest.CaptureFixture[str]) -> tuple[Any, Any]:
    captured = capsys.readouterr()
    return (
        json.loads(captured.out) if captured.out else None,
        json.loads(captured.err) if captured.err else None,
    )


class _Method:
    def __init__(self, config: Any) -> None:
        self.config = config

    def metadata(self) -> MethodMetadata:
        return MethodMetadata(
            method=self.config.method,
            model=self.config.model,
            reasoning_effort=self.config.reasoning_effort,
            details={"requires_graph": self.config.method == "skillfabric"},
        )

    def preflight(self, context: Any) -> CapabilityReport:
        return context.preflight_report.capability


def _report(*, ready: bool) -> PreflightReport:
    capability = (
        CapabilityReport(capable=True)
        if ready
        else CapabilityReport(
            capable=False,
            blockers=(
                CapabilityBlocker(
                    code="graph-missing",
                    message="Graph is not ready.",
                ),
            ),
        )
    )
    return PreflightReport(
        data_report={"scored_tasks": 75},
        identity_report={"source_identities": 79_141},
        graph_report={"build_id": "current"} if ready else None,
        capability=capability,
    )


def test_validate_data_prints_one_json_document(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen: list[Path] = []

    def validate_data(path: Path) -> SimpleNamespace:
        seen.append(path)
        return SimpleNamespace(to_dict=lambda: {"hard_records": 79_141})

    code = main(
        ["validate-data", "--data-root", str(tmp_path / "data")],
        dependencies=replace(default_dependencies(), validate_data=validate_data),
    )

    stdout, stderr = _output(capsys)
    assert code == 0
    assert stderr is None
    assert stdout["report"] == {"hard_records": 79_141}
    assert seen == [tmp_path / "data"]


@pytest.mark.parametrize(("ready", "expected_code"), [(True, 0), (False, 2)])
def test_preflight_resolves_profiles_and_returns_readiness(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    ready: bool,
    expected_code: int,
) -> None:
    seen: list[Any] = []

    def preflight(config: Any, **_kwargs: Any) -> PreflightReport:
        seen.append(config)
        return _report(ready=ready)

    dependencies = replace(
        default_dependencies(),
        preflight=preflight,
        create_method=lambda _name, config: _Method(config),
    )
    code = main(
        [
            "preflight",
            "--profile",
            "skillrouter/main",
            "--set",
            'model.id="custom-router"',
            "--set",
            "run.parallel=3",
            "--budget",
            "17",
            "--repetition",
            "4",
            "--graph-workspace",
            str(tmp_path / "graph"),
        ],
        dependencies=dependencies,
    )

    stdout, stderr = _output(capsys)
    assert code == expected_code
    assert stderr is None
    assert stdout["ready"] is ready
    assert seen[0].budget == 17
    assert seen[0].repetition == 4
    assert seen[0].model == "custom-router"
    assert seen[0].parallel == 3


def test_run_uses_profile_paths_and_current_task_loader(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen: dict[str, Any] = {}

    def run_experiment(config: Any, **injected: Any) -> SimpleNamespace:
        seen["config"] = config
        seen["injected"] = injected
        results = tuple(SimpleNamespace(status="completed_nonempty") for _ in range(75))
        return SimpleNamespace(
            results=results,
            executed_count=75,
            resumed_count=0,
        )

    dependencies = replace(
        default_dependencies(),
        run_experiment=run_experiment,
    )
    code = main(
        [
            "run",
            "--profile",
            "skillrouter/main",
            "--set",
            f'dataset.root="{tmp_path / "data"}"',
            "--budget",
            "5",
            "--repetition",
            "1",
            "--graph-workspace",
            str(tmp_path / "graph"),
        ],
        dependencies=dependencies,
    )

    stdout, stderr = _output(capsys)
    assert code == 0
    assert stderr is None
    assert stdout["terminal_count"] == 75
    assert seen["config"].data_root == (tmp_path / "data").resolve()
    assert callable(seen["injected"]["tasks_loader"])


@pytest.mark.parametrize(
    ("profile", "expected_blocks"),
    (
        ("skillrouter/main", ((5, 2), (5, 3), (5, 4), (10, 2), (10, 3), (10, 4))),
        (
            "skillrouter/skillsvote",
            ((5, 1), (5, 2), (5, 3), (10, 1), (10, 2), (10, 3)),
        ),
    ),
)
def test_reproduce_dry_run_uses_the_profile_matrix(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    profile: str,
    expected_blocks: tuple[tuple[int, int], ...],
) -> None:
    def fail(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("dry-run called an execution dependency")

    dependencies = replace(
        default_dependencies(),
        run_experiment=fail,
        score_run=fail,
        aggregate_runs=fail,
    )
    arguments = [
        "reproduce",
        "--profile",
        profile,
        "--dry-run",
    ]
    if profile == "skillrouter/main":
        arguments.extend(["--graph-workspace", str(tmp_path / "graph")])

    code = main(arguments, dependencies=dependencies)

    stdout, stderr = _output(capsys)
    assert code == 0
    assert stderr is None
    assert [(row["budget"], row["repetition"]) for row in stdout["runs"]] == list(expected_blocks)
    assert all(row["model"] == "gpt-5.6-terra" for row in stdout["runs"])
    assert stdout["dry_run"] is True


def test_reproduce_dry_run_filters_and_overrides_configuration(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(
        [
            "reproduce",
            "--profile",
            "skillrouter/main",
            "--graph-workspace",
            str(tmp_path / "graph"),
            "--budget",
            "10",
            "--repetition",
            "2",
            "--set",
            'model.id="custom-router"',
            "--set",
            "run.parallel=3",
            "--dry-run",
        ]
    )

    stdout, stderr = _output(capsys)
    assert code == 0
    assert stderr is None
    assert len(stdout["runs"]) == 1
    assert stdout["runs"][0]["budget"] == 10
    assert stdout["runs"][0]["model"] == "custom-router"
    assert stdout["runs"][0]["parallel"] == 3


def test_reproduce_rejects_one_custom_run_id_for_multiple_repetitions(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(
        [
            "reproduce",
            "--profile",
            "skillrouter/skillsvote",
            "--run-id",
            "paper-rerun",
            "--dry-run",
        ]
    )

    stdout, stderr = _output(capsys)
    assert code == 2
    assert stdout is None
    assert stderr["error"]["message"] == (
        "ValueError: --run-id requires selecting exactly one repetition"
    )


def test_usage_error_is_structured_json(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["run"])

    stdout, stderr = _output(capsys)
    assert code == 2
    assert stdout is None
    assert stderr["error"]["kind"] == "usage"

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from skillfabric_experiments import batch
from skillfabric_experiments.cli import build_parser, main
from skillfabric_experiments.core.artifacts import atomic_write_json
from skillfabric_experiments.core.locking import FileLock
from skillfabric_experiments.paper import EXPERIMENTS
from skillfabric_experiments.skillrouter.experiment import configurations


def test_download_uses_artifact_root(tmp_path):
    args = build_parser().parse_args(["download", "--artifact-root", str(tmp_path)])
    assert args.artifact_root == tmp_path
    assert args.revision == "main"
    assert build_parser().parse_args(["download", "--revision", "paper"]).revision == "paper"


@pytest.mark.parametrize("run_id", [".", "..", "-leading", "contains/slash"])
def test_reject_unsafe_run_ids(run_id, capsys):
    assert main(["run", "skillrouter", "--dry-run", f"--run-id={run_id}"]) == 2
    assert "safe path component" in capsys.readouterr().err


def test_six_distinct_roots_in_one_batch(tmp_path):
    b = batch.Batch(tmp_path / "release", tmp_path / "batch", tmp_path / ".env")
    runs = list(configurations(b))
    assert len({r.run_root for r in runs}) == 6
    assert {(r.budget, r.repetition) for r in runs} == {(k, i) for k in [5, 10] for i in [2, 3, 4]}
    assert all(r.identity_root == b.artifacts / "data" and r.env_file == b.env for r in runs)


@pytest.mark.parametrize("name", EXPERIMENTS)
def test_dry_run_needs_real_inputs(name, tmp_path, capsys):
    assert main(["run", name, "--dry-run", "--artifact-root", str(tmp_path / "missing")]) == 2
    assert "skillfabric-repro download" in capsys.readouterr().err


def test_read_only_boundary(tmp_path, capsys):
    args = [
        "run",
        "skillrouter",
        "--artifact-root",
        str(tmp_path),
        "--output-root",
        str(tmp_path / "out"),
    ]
    assert main(args) == 2
    assert "disjoint" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_batch_publication_lock_and_resume(tmp_path, monkeypatch, capsys):
    artifacts = tmp_path / "release"
    source = artifacts / "data/tasks.json"
    source.parent.mkdir(parents=True)
    source.write_text("[]")
    output = tmp_path / "new"
    env = tmp_path / ".env"
    env.touch()
    matrix = {"inputs": ["data"], "graphs": [], "k": 10}
    attempts = []

    def run(b, root):
        attempts.append(b.root)
        atomic_write_json(root / "task.json", {"attempt": len(attempts)})
        if len(attempts) == 1:
            raise RuntimeError("interrupted")

    monkeypatch.setattr(
        batch, "adapters", lambda: {"skillrouter": SimpleNamespace(plan=lambda _: matrix, run=run)}
    )

    def compute(self, selected):
        assert selected == ["skillrouter"]
        task = self.runs / "skillrouter/main/task.json"
        assert json.loads(task.read_text())["attempt"] == len(attempts)
        self.summary(task.with_name("aggregate.json"), {"n": 1})

    monkeypatch.setattr(batch.Report, "compute", compute)
    args = [
        "run",
        "skillrouter",
        "--artifact-root",
        str(artifacts),
        "--output-root",
        str(output),
        "--env-file",
        str(env),
        "--run-id",
        "first",
    ]
    assert main([*args, "--dry-run"]) == 0
    assert not output.exists()
    with FileLock(output / ".first.lock"):
        assert main(args) == 2
    assert main(args) == 2
    assert "interrupted" in capsys.readouterr().err
    assert not (output / "first/runs").exists()
    assert main(args) == 2
    source.write_text("{}")
    assert main([*args, "--resume"]) == 2
    assert "Batch input changed" in capsys.readouterr().err
    source.write_text("[]")
    (artifacts / "README.md").write_text("Updated release notes")
    assert main([*args, "--resume"]) == 0
    assert main([*args, "--resume"]) == 0
    assert len(attempts) == 2
    record = output / "first/batch.json"
    manifest = json.loads(record.read_text())
    assert manifest["provenance"]["software_versions"]["python"]
    assert manifest["provenance"]["source_sha256"].startswith("sha256:")
    source.write_text("{}")
    assert main([*args[:-1], "updated"]) == 0
    updated = json.loads((output / "updated/batch.json").read_text())
    assert updated["input_checksums"] != manifest["input_checksums"]
    manifest["provenance"]["source_sha256"] = "other"
    atomic_write_json(record, manifest)
    assert main([*args, "--resume"]) == 2
    assert "code or software" in capsys.readouterr().err
    matrix["k"] = 5
    assert main([*args, "--resume"]) == 2
    assert "protocol" in capsys.readouterr().err


def test_paper_analysis_matrices_share_inputs_and_isolate_outputs(tmp_path):
    from skillfabric_experiments.agentskillos.experiment import configuration
    from skillfabric_experiments.skillrouter.localization_analysis import experiment as localization

    b = batch.Batch(tmp_path / "hf", tmp_path / "paper", tmp_path / "offline.env")
    cfg = localization.settings(b)
    runs = localization.configurations(cfg)
    assert len({r.run_root for r in runs}) == 18
    assert {r.run_id for r in runs} == {"run-01"}
    assert {r.budget for r in runs} == {10}
    assert {r.condition for r in runs} == {"FULL", "K00010", "K00100", "K01000", "K05000", "K10000"}
    assert all(r.graph_workspace == b.graph("skillrouter") for r in runs)
    main = [configuration(b, tier, index) for index in (0, 1) for tier in ("seeds", "500", "1k")]
    assert [c.parallel for c in main] == [5, 8, 8, 5, 5, 5]
    assert len({c.run_root for c in main}) == 6
    ablation = configuration(b, "500", 0, ablation=True)
    assert ablation.parallel == 12 and ablation.explorer_timeout_seconds == 0
    assert set(batch.adapters()) == set(EXPERIMENTS)


def test_verify_requires_selected_benchmark_inputs(tmp_path, capsys):
    assert main(["verify", "skillsbench", "--artifact-root", str(tmp_path)]) == 2
    assert "data/skillsbench/bench/tasks" in capsys.readouterr().err


def test_verify_checks_selected_results_without_a_release_snapshot(tmp_path, monkeypatch, capsys):
    def compute(self, selected):
        assert selected == ["skillsbench"]
        self.summary(self.runs / "skillsbench/main/aggregate.json", {"score": 1})

    monkeypatch.setattr(batch.Report, "compute", compute)
    args = ["verify", "skillsbench", "--artifact-root", str(tmp_path)]
    summary = tmp_path / "runs/skillsbench/main/aggregate.json"
    atomic_write_json(summary, {"score": 1})
    (tmp_path / "README.md").write_text("Updated release notes")
    assert main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result == {"ok": True, "verified_reports": ["skillsbench/main/aggregate.json"]}
    atomic_write_json(summary, {"score": 0})
    assert main(args) == 2
    assert "aggregate.json.score" in capsys.readouterr().err


@pytest.mark.parametrize("command", ["report", "verify"])
@pytest.mark.parametrize("experiment", ["all", *EXPERIMENTS])
def test_report_output(command, experiment, tmp_path, monkeypatch, capsys):
    names = list(EXPERIMENTS) if experiment == "all" else [experiment]
    metrics = {name: {"score": 0.5} for name in names}
    runs = tmp_path / "runs"

    def compute(self, selected):
        assert selected == names
        assert self.runs == runs
        assert self.verify == (command == "verify")
        return metrics

    monkeypatch.setattr(batch.Report, "compute", compute)
    args = [] if experiment == "all" else [experiment]
    assert main([command, *args, "--runs-root", str(runs)]) == 0
    expected = {"results": metrics} if command == "report" else {"verified_reports": []}
    assert json.loads(capsys.readouterr().out) == {"ok": True, **expected}

from __future__ import annotations

import stat
from pathlib import Path

import pytest

from skillfabric_experiments.agentskillos import graph_publication


def _workspace(root: Path, content: str) -> Path:
    root.mkdir(parents=True)
    (root / "artifact.txt").write_text(content, encoding="utf-8")
    return root


def _accept_workspace(tier: str, workspace: str | Path) -> dict[str, object]:
    root = Path(workspace)
    content = (root / "artifact.txt").read_text(encoding="utf-8")
    return {
        "skills": {"seeds": 53, "500": 500, "1k": 1000}[tier],
        "build_id": content.strip(),
        "graph": {"build_id": content.strip()},
    }


def _make_read_only(root: Path) -> None:
    for path in root.rglob("*"):
        if path.is_dir():
            path.chmod(stat.S_IRUSR | stat.S_IXUSR)
        else:
            path.chmod(stat.S_IRUSR)


@pytest.mark.parametrize("tier", ["seeds", "500", "1k"])
def test_formal_graph_workspace_uses_agentskillos_graph_root(tier: str) -> None:
    path = graph_publication.formal_graph_workspace(tier)

    graph_id = {"seeds": "G_A53", "500": "G_A500", "1k": "G_A1K"}[tier]
    assert path == graph_publication.FORMAL_GRAPH_ROOT / graph_id


def test_publish_graph_workspace_publishes_validated_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _workspace(tmp_path / "source", "new")
    destination = tmp_path / "formal" / "build"
    monkeypatch.setattr(graph_publication, "validate_graph_workspace", _accept_workspace)

    result = graph_publication.publish_graph_workspace(
        "seeds",
        source,
        destination=destination,
    )

    assert (destination / "artifact.txt").read_text(encoding="utf-8") == "new"
    assert not source.exists()
    assert result == {
        "tier": "seeds",
        "build_id": "new",
        "workspace": str(destination.resolve()),
        "graph": {"build_id": "new"},
        "replaced": False,
    }
    assert sorted(destination.parent.iterdir()) == [destination]


def test_publish_graph_workspace_atomically_replaces_existing_graph(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _workspace(tmp_path / "source", "new")
    destination = _workspace(tmp_path / "formal" / "build", "old")
    cache = destination / "cache"
    cache.mkdir()
    (cache / "entry.json").write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(graph_publication, "validate_graph_workspace", _accept_workspace)
    _make_read_only(destination)

    result = graph_publication.publish_graph_workspace(
        "500",
        source,
        destination=destination,
    )

    assert (destination / "artifact.txt").read_text(encoding="utf-8") == "new"
    assert result["replaced"] is True
    assert sorted(destination.parent.iterdir()) == [destination]


def test_publish_graph_workspace_preserves_existing_graph_when_source_is_invalid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _workspace(tmp_path / "source", "invalid")
    destination = _workspace(tmp_path / "formal" / "build", "old")

    def reject_source(tier: str, workspace: str | Path) -> dict[str, object]:
        if Path(workspace).resolve() == source.resolve():
            raise ValueError("invalid candidate graph")
        return _accept_workspace(tier, workspace)

    monkeypatch.setattr(graph_publication, "validate_graph_workspace", reject_source)

    with pytest.raises(ValueError, match="invalid candidate graph"):
        graph_publication.publish_graph_workspace(
            "1k",
            source,
            destination=destination,
        )

    assert (destination / "artifact.txt").read_text(encoding="utf-8") == "old"
    assert sorted(destination.parent.iterdir()) == [destination]


def test_publish_graph_workspace_rolls_back_failed_final_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _workspace(tmp_path / "source", "new")
    destination = _workspace(tmp_path / "formal" / "build", "old")

    def reject_published_candidate(tier: str, workspace: str | Path) -> dict[str, object]:
        root = Path(workspace)
        if root == destination and (root / "artifact.txt").read_text() == "new":
            raise ValueError("final validation failed")
        return _accept_workspace(tier, workspace)

    monkeypatch.setattr(
        graph_publication,
        "validate_graph_workspace",
        reject_published_candidate,
    )

    with pytest.raises(ValueError, match="final validation failed"):
        graph_publication.publish_graph_workspace(
            "seeds",
            source,
            destination=destination,
        )

    assert (destination / "artifact.txt").read_text(encoding="utf-8") == "old"
    assert (source / "artifact.txt").read_text(encoding="utf-8") == "new"
    assert sorted(destination.parent.iterdir()) == [destination]


def test_publish_graph_workspace_rejects_symlink_source(tmp_path: Path) -> None:
    real_source = _workspace(tmp_path / "source", "new")
    source = tmp_path / "linked-source"
    source.symlink_to(real_source, target_is_directory=True)

    with pytest.raises(ValueError, match=r"source.*symlink"):
        graph_publication.publish_graph_workspace(
            "seeds",
            source,
            destination=tmp_path / "formal" / "build",
        )


def test_publish_graph_workspace_rejects_symlink_in_source_path(tmp_path: Path) -> None:
    real_parent = tmp_path / "real"
    _workspace(real_parent / "source", "new")
    linked_parent = tmp_path / "linked"
    linked_parent.symlink_to(real_parent, target_is_directory=True)

    with pytest.raises(ValueError, match=r"source.*traverse symlink"):
        graph_publication.publish_graph_workspace(
            "seeds",
            linked_parent / "source",
            destination=tmp_path / "formal" / "build",
        )


def test_publish_graph_workspace_rejects_source_inside_destination(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    destination = tmp_path / "formal" / "build"
    source = _workspace(destination / "candidate", "new")
    monkeypatch.setattr(graph_publication, "validate_graph_workspace", _accept_workspace)

    with pytest.raises(ValueError, match="must not overlap"):
        graph_publication.publish_graph_workspace(
            "seeds",
            source,
            destination=destination,
        )

    assert (source / "artifact.txt").read_text(encoding="utf-8") == "new"


@pytest.mark.parametrize("relative", [".env", ".claude/skills/demo", "runs/trace"])
def test_publish_graph_workspace_rejects_runtime_only_source_content(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    relative: str,
) -> None:
    source = _workspace(tmp_path / "source", "new")
    runtime_path = source / relative
    runtime_path.parent.mkdir(parents=True, exist_ok=True)
    runtime_path.write_text("private\n", encoding="utf-8")
    monkeypatch.setattr(graph_publication, "validate_graph_workspace", _accept_workspace)

    with pytest.raises(ValueError, match="runtime-only"):
        graph_publication.publish_graph_workspace(
            "seeds",
            source,
            destination=tmp_path / "formal" / "build",
        )


def test_finalize_graph_build_layout_moves_log_and_removes_empty_staging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = _workspace(tmp_path / "formal" / "build", "seeds")
    work_root = workspace.with_name("build.work")
    candidate_root = workspace.with_name("build.candidate")
    (work_root / "G_SR").mkdir(parents=True)
    (work_root / "build.log").write_text("sanitized build log\n", encoding="utf-8")
    (candidate_root / "G_SR").mkdir(parents=True)
    monkeypatch.setattr(graph_publication, "validate_graph_workspace", _accept_workspace)

    result = graph_publication.finalize_graph_build_layout("seeds", workspace)

    log_path = workspace.with_name("build.log")
    assert log_path.read_text(encoding="utf-8") == "sanitized build log\n"
    assert not work_root.exists()
    assert not candidate_root.exists()
    assert (workspace / "artifact.txt").read_text(encoding="utf-8") == "seeds"
    assert result == {
        "tier": "seeds",
        "workspace": str(workspace.resolve()),
        "build_log": str(log_path.resolve()),
    }


@pytest.mark.parametrize("staging_name", ["build.work", "build.candidate"])
def test_finalize_graph_build_layout_preserves_recovery_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    staging_name: str,
) -> None:
    workspace = _workspace(tmp_path / "formal" / "build", "seeds")
    work_root = workspace.with_name("build.work")
    candidate_root = workspace.with_name("build.candidate")
    work_root.mkdir()
    (work_root / "build.log").write_text("sanitized build log\n", encoding="utf-8")
    candidate_root.mkdir()
    recovery_file = workspace.with_name(staging_name) / "G_SR" / "seeds" / "status.json"
    recovery_file.parent.mkdir(parents=True)
    recovery_file.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(graph_publication, "validate_graph_workspace", _accept_workspace)

    with pytest.raises(ValueError, match="recovery state"):
        graph_publication.finalize_graph_build_layout("seeds", workspace)

    assert recovery_file.is_file()
    assert (work_root / "build.log").is_file()
    assert not workspace.with_name("build.log").exists()

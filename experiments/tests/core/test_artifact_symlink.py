from __future__ import annotations

from pathlib import Path

import pytest

from skillfabric_experiments.core.artifacts import atomic_write_json


def test_atomic_write_json_rejects_symlink_target(tmp_path: Path) -> None:
    external = tmp_path / "external.json"
    external.write_text('{"preserve": true}\n', encoding="utf-8")
    target = tmp_path / "result.json"
    target.symlink_to(external)

    with pytest.raises(ValueError, match="symlink"):
        atomic_write_json(target, {"replace": True})

    assert external.read_text(encoding="utf-8") == '{"preserve": true}\n'


def test_atomic_write_json_rejects_symlinked_parent(tmp_path: Path) -> None:
    external = tmp_path / "external"
    external.mkdir()
    linked_parent = tmp_path / "linked"
    linked_parent.symlink_to(external, target_is_directory=True)

    with pytest.raises(ValueError, match="symlink"):
        atomic_write_json(linked_parent / "result.json", {"replace": True})

    assert not (external / "result.json").exists()

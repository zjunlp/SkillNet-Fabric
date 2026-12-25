"""Read-only release inputs and private, writable graph snapshots."""

from __future__ import annotations

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from skillfabric_experiments.core.artifacts import atomic_write_json, tree_sha256_hex
from skillfabric_experiments.core.graph import GraphWorkspace, inspect_graph_workspace


def separate_paths(artifacts: Path, output: Path) -> None:
    if output.resolve().is_relative_to(artifacts.resolve()) or artifacts.resolve().is_relative_to(
        output.resolve()
    ):
        raise ValueError("Artifact and output directories must be disjoint")


def graph_inputs(root: Path) -> dict[str, Path]:
    """Graph data shared across runs, excluding worker state and outputs."""
    return {part: root / part for part in ("graph", "wiki", "reports")}


def prepare_graph(source: GraphWorkspace, target: Path, expected: str) -> None:
    """Keep the private graph consistent with this batch's input."""
    separate_paths(source.root, target)

    def verify_copy(root: Path) -> None:
        inspect_graph_workspace(
            root, expected_graph=source.graph, expected_build_id=source.build_id
        )
        if tree_sha256_hex(graph_inputs(root)) != expected:
            raise ValueError(f"Graph copy differs from batch input: {root}")

    if target.exists():
        verify_copy(target)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as stage:
        root = Path(stage) / target.name
        for part, path in graph_inputs(source.root).items():
            shutil.copytree(path, root / part, symlinks=True)
        atomic_write_json(
            root / "status.json",
            {
                "state": "ready",
                "stage": "complete",
                "build_id": source.build_id,
            },
        )
        atomic_write_json(
            root / "build_request.json",
            {
                "graph": source.graph,
                "build_id": source.build_id,
            },
        )
        verify_copy(root)
        root.replace(target)

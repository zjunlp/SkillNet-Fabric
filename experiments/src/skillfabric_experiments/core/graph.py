from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from skillfabric_experiments.core.artifacts import strict_json_loads

_REQUIRED_FILES = (
    "reports/build_summary.json",
    "graph/graph.json",
    "graph/registry.jsonl",
    "graph/contracts.jsonl",
    "graph/bm25.sqlite",
    "graph/embeddings.json",
    "graph/embeddings.npy",
    "wiki/index.md",
)
_REQUIRED_DIRECTORIES = (
    "graph",
    "reports",
    "wiki",
    "wiki/skills",
    "wiki/skills/cards",
    "wiki/skills/sources",
)


RELEASE_GRAPHS = {
    "skillrouter-hard@locked": ("G_SR", "gsr-full-20260721", 79141),
    "skillsbench@1.1": ("G_SB", "gsb-full-20260725-r2", 79154),
    "agentskillos-seeds@locked": ("G_A53", "seeds", 53),
    "agentskillos-500@locked": ("G_A500", "500", 500),
    "agentskillos-1k@locked": ("G_A1K", "1k", 1000),
}


class GraphWorkspaceError(ValueError):
    """Raised when a graph workspace is not usable by current experiments."""


@dataclass(frozen=True, slots=True)
class GraphWorkspace:
    root: Path
    build_id: str
    graph: str
    skill_count: int
    edge_count: int
    embedding_model: str
    embedding_dimension: int

    def to_manifest(self) -> dict[str, Any]:
        return {
            "build_id": self.build_id,
            "graph": self.graph,
            "skill_count": self.skill_count,
            "edge_count": self.edge_count,
            "embedding": {
                "model": self.embedding_model,
                "dimension": self.embedding_dimension,
            },
        }


def inspect_graph_workspace(
    workspace: str | Path,
    *,
    expected_graph: str | None = None,
    expected_build_id: str | None = None,
) -> GraphWorkspace:
    root = _workspace_root(workspace)
    for relative in _REQUIRED_DIRECTORIES:
        _require_path(root, relative, directory=True)
    for relative in _REQUIRED_FILES:
        _require_path(root, relative, directory=False)

    summary = _read_object(root / "reports/build_summary.json")
    build_id = _require_text(summary, "build_id", label="build summary")
    if (root / "status.json").exists() or (root / "build_request.json").exists():
        status = _read_object(_require_path(root, "status.json", directory=False))
        request = _read_object(_require_path(root, "build_request.json", directory=False))
        if status.get("state") != "ready" or status.get("stage") != "complete":
            raise GraphWorkspaceError("graph workspace is not ready at the complete stage")
        if status.get("build_id") != build_id or request.get("build_id") != build_id:
            raise GraphWorkspaceError("graph workspace build_id values are inconsistent")
        graph = _require_text(request, "graph", label="build request")
    else:
        _require_path(root, "reports/artifact_manifest.json", directory=False)
        corpus = summary["corpus"]["corpus_id"]
        graph, expected_id, count = RELEASE_GRAPHS[corpus]
        if build_id != expected_id or summary["skill_count"] != count:
            raise GraphWorkspaceError(f"Unexpected graph identity at {root}")
    if expected_build_id is not None and build_id != expected_build_id:
        raise GraphWorkspaceError(f"expected build_id {expected_build_id!r}, found {build_id!r}")
    if expected_graph is not None and graph != expected_graph:
        raise GraphWorkspaceError(f"expected graph {expected_graph!r}, found {graph!r}")

    embedding = summary.get("embedding")
    if not isinstance(embedding, dict):
        raise GraphWorkspaceError("build summary embedding must be an object")
    embedding_model = _require_text(embedding, "model_id", label="build summary embedding")
    embedding_dimension = _require_count(
        embedding,
        "dimension",
        label="build summary embedding",
    )
    return GraphWorkspace(
        root=root.resolve(),
        build_id=build_id,
        graph=graph,
        skill_count=_require_count(summary, "skill_count", label="build summary"),
        edge_count=_require_count(summary, "edge_count", label="build summary"),
        embedding_model=embedding_model,
        embedding_dimension=embedding_dimension,
    )


def _workspace_root(workspace: str | Path) -> Path:
    try:
        root = Path(workspace).expanduser()
    except TypeError as error:
        raise GraphWorkspaceError("graph workspace must be a path") from error
    if root.is_symlink():
        raise GraphWorkspaceError(f"graph workspace may not be a symlink: {root}")
    if not root.exists():
        raise GraphWorkspaceError(f"required graph workspace does not exist: {root}")
    if not root.is_dir():
        raise GraphWorkspaceError(f"required graph workspace is not a directory: {root}")
    return root


def _require_path(root: Path, relative: str, *, directory: bool) -> Path:
    path = root
    for part in Path(relative).parts:
        path /= part
        if path.is_symlink():
            raise GraphWorkspaceError(f"required graph artifact may not be a symlink: {path}")
    expected = "directory" if directory else "file"
    valid = path.is_dir() if directory else path.is_file()
    if not valid:
        raise GraphWorkspaceError(f"required graph {expected} is missing: {path}")
    return path


def _read_object(path: Path) -> dict[str, Any]:
    try:
        payload = strict_json_loads(
            path.read_text(encoding="utf-8"),
            label=f"graph metadata {path}",
        )
    except (OSError, UnicodeError, ValueError) as error:
        raise GraphWorkspaceError(f"cannot read graph metadata {path}: {error}") from error
    if not isinstance(payload, dict):
        raise GraphWorkspaceError(f"graph metadata must be a JSON object: {path}")
    return payload


def _require_text(payload: dict[str, Any], key: str, *, label: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise GraphWorkspaceError(f"{label} {key} must be a non-empty string")
    return value


def _require_count(payload: dict[str, Any], key: str, *, label: str) -> int:
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise GraphWorkspaceError(f"{label} {key} must be a non-negative integer")
    return value

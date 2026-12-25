"""Build and load reusable RouterBundle snapshots for AgentSkillOS analysis."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from skillfabric.router.models import RouterBundle, RouterBundleConfig

from skillfabric_experiments.agentskillos.ablation.snapshots import (
    BundleSnapshot,
    load_bundle_snapshot,
    write_bundle_snapshot,
)
from skillfabric_experiments.agentskillos.tasks import AgentSkillOSTask
from skillfabric_experiments.core.artifacts import atomic_write_json
from skillfabric_experiments.core.fabric import build_router_bundle

_MANIFEST_FIELDS = {
    "schema_version",
    "tier",
    "graph_build_id",
    "routing",
    "task_ids",
    "bundles",
}


def build_bundles(
    config: Any,
    tasks: Iterable[AgentSkillOSTask],
    *,
    root: str | Path,
    bundle_builder: Callable[[Any, AgentSkillOSTask], RouterBundle] | None = None,
) -> dict[str, BundleSnapshot]:
    """Build missing task bundles under the current configured graph and routing limits."""

    selected = sorted(tasks, key=lambda task: task.task_id)
    if not selected:
        raise ValueError("no AgentSkillOS tasks selected for bundle construction")
    if len({task.task_id for task in selected}) != len(selected):
        raise ValueError("bundle tasks must have unique task IDs")
    validation = config.validate()
    graph = validation.get("graph")
    if not isinstance(graph, dict) or not isinstance(graph.get("build_id"), str):
        raise ValueError("graph validation did not return a build_id")
    routing = {
        "seed_limit": config.seed_limit,
        "expanded_limit": config.expanded_limit,
        "max_depth": config.max_depth,
    }
    target = Path(root).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    identity = {
        "schema_version": 1,
        "tier": config.tier,
        "graph_build_id": graph["build_id"],
        "routing": routing,
        "task_ids": [task.task_id for task in selected],
    }
    manifest_path = target / "bundle_manifest.json"
    existing = load_bundle_manifest(target) if manifest_path.is_file() else None
    if existing is not None and {key: existing[key] for key in identity} != identity:
        raise ValueError("existing bundle manifest uses a different configuration")

    builder = bundle_builder or _build_bundle
    snapshots: dict[str, BundleSnapshot] = {}
    for task in selected:
        path = target / f"{task.task_id}.json"
        if path.is_file():
            snapshot = load_bundle_snapshot(path)
            if (
                snapshot.task_id != task.task_id
                or snapshot.query != task.prompt
                or snapshot.routing != routing
            ):
                raise ValueError(f"bundle snapshot differs from configuration: {task.task_id}")
        else:
            snapshot = BundleSnapshot.create(
                task_id=task.task_id,
                query=task.prompt,
                bundle=builder(config, task),
                **routing,
            )
            write_bundle_snapshot(path, snapshot)
        snapshots[task.task_id] = snapshot

    payload = {
        **identity,
        "bundles": {task_id: snapshot.bundle_sha256 for task_id, snapshot in snapshots.items()},
    }
    if existing is not None and existing != payload:
        raise ValueError("existing bundle manifest has different bundle digests")
    if existing is None:
        atomic_write_json(manifest_path, payload)
    return snapshots


def load_bundle_manifest(root: str | Path) -> dict[str, Any]:
    path = Path(root) / "bundle_manifest.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read bundle manifest: {path}") from error
    if not isinstance(payload, dict) or set(payload) != _MANIFEST_FIELDS:
        raise ValueError("bundle manifest must use the canonical fields")
    if payload.get("schema_version") != 1:
        raise ValueError("bundle manifest schema_version must be 1")
    for key in ("tier", "graph_build_id"):
        if not isinstance(payload.get(key), str) or not payload[key]:
            raise ValueError(f"bundle manifest {key} must be non-empty")
    task_ids = payload.get("task_ids")
    bundles = payload.get("bundles")
    if (
        not isinstance(task_ids, list)
        or task_ids != sorted(task_ids)
        or len(task_ids) != len(set(task_ids))
        or not all(isinstance(item, str) and item for item in task_ids)
        or not isinstance(bundles, dict)
        or set(bundles) != set(task_ids)
    ):
        raise ValueError("bundle manifest task index is invalid")
    _validate_routing(payload.get("routing"))
    if any(not _is_sha256(value) for value in bundles.values()):
        raise ValueError("bundle manifest contains an invalid bundle digest")
    return payload


def load_bundle_snapshots(root: str | Path) -> dict[str, BundleSnapshot]:
    manifest = load_bundle_manifest(root)
    result: dict[str, BundleSnapshot] = {}
    for task_id in manifest["task_ids"]:
        snapshot = load_bundle_snapshot(Path(root) / f"{task_id}.json")
        if (
            snapshot.task_id != task_id
            or snapshot.routing != manifest["routing"]
            or snapshot.bundle_sha256 != manifest["bundles"][task_id]
        ):
            raise ValueError(f"bundle snapshot differs from manifest: {task_id}")
        result[task_id] = snapshot
    return result


def _build_bundle(config: Any, task: AgentSkillOSTask) -> RouterBundle:
    return build_router_bundle(
        RouterBundleConfig(
            workspace=config.graph_workspace,
            query=task.prompt,
            env_file=config.env_file,
            seed_limit=config.seed_limit,
            expanded_limit=config.expanded_limit,
            max_depth=config.max_depth,
        ),
        augment_similar=True,
    )


def _validate_routing(value: Any) -> None:
    if not isinstance(value, dict) or set(value) != {
        "seed_limit",
        "expanded_limit",
        "max_depth",
    }:
        raise ValueError("bundle manifest routing is invalid")
    if any(
        isinstance(item, bool)
        or not isinstance(item, int)
        or item < (0 if key == "max_depth" else 1)
        for key, item in value.items()
    ):
        raise ValueError("bundle manifest routing values are invalid")
    if value["expanded_limit"] < value["seed_limit"]:
        raise ValueError("expanded_limit must be at least seed_limit")


def _is_sha256(value: Any) -> bool:
    if isinstance(value, str) and value.startswith("sha256:"):
        value = value.removeprefix("sha256:")
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


__all__ = [
    "build_bundles",
    "load_bundle_manifest",
    "load_bundle_snapshots",
]

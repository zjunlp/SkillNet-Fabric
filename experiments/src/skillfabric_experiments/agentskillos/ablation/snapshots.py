"""Serializable RouterBundle snapshots for AgentSkillOS analysis."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from skillfabric.router.models import RouterBundle

from skillfabric_experiments.agentskillos.ablation.protocol import candidate_ids
from skillfabric_experiments.core.artifacts import atomic_write_json, canonical_json_sha256
from skillfabric_experiments.paper import PROFILES
from skillfabric_experiments.report import compare, read

_FIELDS = {
    "schema_version",
    "task_id",
    "query",
    "routing",
    "bundle_sha256",
    "candidate_ids",
    "bundle",
}


@dataclass(frozen=True, slots=True)
class BundleSnapshot:
    task_id: str
    query: str
    routing: dict[str, int]
    bundle_sha256: str
    candidate_ids: tuple[str, ...]
    bundle: RouterBundle

    @classmethod
    def create(
        cls,
        *,
        task_id: str,
        query: str,
        bundle: RouterBundle,
        seed_limit: int,
        expanded_limit: int,
        max_depth: int,
    ) -> BundleSnapshot:
        if bundle.query != query:
            raise ValueError("bundle query does not match the task query")
        return cls(
            task_id=_required_text(task_id, "task_id"),
            query=_required_text(query, "query"),
            routing=_routing(
                {
                    "seed_limit": seed_limit,
                    "expanded_limit": expanded_limit,
                    "max_depth": max_depth,
                }
            ),
            bundle_sha256=canonical_json_sha256(bundle.to_dict()),
            candidate_ids=candidate_ids(bundle),
            bundle=bundle,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "task_id": self.task_id,
            "query": self.query,
            "routing": dict(self.routing),
            "bundle_sha256": self.bundle_sha256,
            "candidate_ids": list(self.candidate_ids),
            "bundle": self.bundle.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> BundleSnapshot:
        if set(payload) != _FIELDS or payload.get("schema_version") != 1:
            raise ValueError("bundle snapshot must use the canonical v1 fields")
        raw_bundle = payload.get("bundle")
        if not isinstance(raw_bundle, dict):
            raise ValueError("bundle snapshot payload must be an object")
        bundle = RouterBundle.from_dict(raw_bundle)
        bundle_sha256 = canonical_json_sha256(bundle.to_dict())
        if payload.get("bundle_sha256") != bundle_sha256:
            raise ValueError("bundle snapshot digest does not match")
        query = _required_text(payload.get("query"), "query")
        if bundle.query != query:
            raise ValueError("bundle snapshot query does not match")
        expected_ids = candidate_ids(bundle)
        raw_ids = payload.get("candidate_ids")
        if not isinstance(raw_ids, list) or tuple(raw_ids) != expected_ids:
            raise ValueError("bundle snapshot candidate order does not match")
        return cls(
            task_id=_required_text(payload.get("task_id"), "task_id"),
            query=query,
            routing=_routing(payload.get("routing")),
            bundle_sha256=bundle_sha256,
            candidate_ids=expected_ids,
            bundle=bundle,
        )


def published_bundles(root: Path, tasks) -> dict[str, BundleSnapshot]:
    """Check the public v1 input envelope before using a bundle for any variant."""
    manifest = read(root / "manifest.json")
    profile = PROFILES.load("agentskillos/base", "agentskillos/ablation")
    routing = {
        key: profile["routing"][key] for key in ("seed_limit", "expanded_limit", "max_depth")
    }
    task_ids = sorted(t.task_id for t in tasks)
    compare(
        {
            "schema_version": 1,
            "protocol_version": "agentskillos-core-wiki-v1",
            "tier": "500",
            "routing": routing,
            "task_ids": task_ids,
        },
        manifest,
        str(root),
    )
    if (
        sorted(manifest["bundles"]) != task_ids
        or sorted(p.stem for p in (root / "bundles").glob("*.json")) != task_ids
    ):
        raise ValueError(f"Unexpected task bundles: {root}")
    identity = {
        k: manifest[k]
        for k in (
            "schema_version",
            "protocol_version",
            "routing",
            "graph_closure_sha256",
            "task_set_sha256",
            "source_sha256",
            "skill_pool",
        )
    }
    snapshots = {}
    for task in tasks:
        path = root / "bundles" / f"{task.task_id}.json"
        raw = read(path)
        compare(
            dict(
                identity,
                task_id=task.task_id,
                query=task.prompt,
                bundle_sha256=manifest["bundles"][task.task_id],
            ),
            raw,
            str(path),
        )
        payload = {k: raw[k] for k in _FIELDS}
        payload["bundle_sha256"] = "sha256:" + payload["bundle_sha256"]
        snapshots[task.task_id] = BundleSnapshot.from_dict(payload)
    return snapshots


def write_bundle_snapshot(path: str | Path, snapshot: BundleSnapshot) -> None:
    target = Path(path)
    if target.is_file():
        if load_bundle_snapshot(target) != snapshot:
            raise ValueError(f"bundle snapshot already differs: {target.name}")
        return
    atomic_write_json(target, snapshot.to_dict())


def load_bundle_snapshot(path: str | Path) -> BundleSnapshot:
    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read bundle snapshot: {source}") from error
    if not isinstance(payload, dict):
        raise ValueError("bundle snapshot must contain an object")
    return BundleSnapshot.from_dict(payload)


def _required_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value.strip()


def _routing(value: Any) -> dict[str, int]:
    fields = {"seed_limit", "expanded_limit", "max_depth"}
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError("routing must use seed_limit, expanded_limit, and max_depth")
    result: dict[str, int] = {}
    for key in sorted(value):
        item = value[key]
        minimum = 0 if key == "max_depth" else 1
        if isinstance(item, bool) or not isinstance(item, int) or item < minimum:
            raise ValueError(f"routing.{key} must be an integer at least {minimum}")
        result[key] = item
    if result["expanded_limit"] < result["seed_limit"]:
        raise ValueError("routing.expanded_limit must be at least seed_limit")
    return result


__all__ = ["BundleSnapshot", "load_bundle_snapshot", "published_bundles", "write_bundle_snapshot"]

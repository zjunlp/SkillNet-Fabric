"""Content-addressed publication and loading for prepared analysis Wikis."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from skillfabric_experiments.core.artifacts import (
    file_sha256_hex as file_sha256,
)
from skillfabric_experiments.core.artifacts import (
    tree_sha256_hex as tree_sha256,
)
from skillfabric_experiments.skillrouter.artifacts import atomic_write_json, read_regular_bytes
from skillfabric_experiments.skillrouter.data import canonical_json_sha256, strict_json_loads
from skillfabric_experiments.skillrouter.localization_analysis.protocol import (
    PAPER_ANALYSIS_PROTOCOL,
    LocalizationAnalysisProtocol,
)
from skillfabric_experiments.skillrouter.localization_analysis.ranking import (
    TaskLocalizationRanking,
    load_task_ranking,
)
from skillfabric_experiments.skillrouter.models import BenchmarkTask

_SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class PreparedWikiArtifact:
    condition: str
    task_id: str | None
    candidate_count: int
    relative_path: str
    manifest_sha256: str
    tree_sha256: str

    @classmethod
    def create(
        cls,
        *,
        store_root: str | Path,
        root: str | Path,
        condition: str,
        task_id: str | None,
        candidate_count: int,
    ) -> PreparedWikiArtifact:
        target, relative = _prepared_wiki_path(store_root, root)
        if (target / "EXPLORER.md").exists():
            raise ValueError("prepared analysis Wiki contains an embedded Explorer prompt")
        manifest_path = target / "manifest.json"
        return cls(
            condition=_condition(condition),
            task_id=_optional_task_id(task_id),
            candidate_count=_candidate_count(candidate_count),
            relative_path=relative,
            manifest_sha256=file_sha256(manifest_path),
            tree_sha256=tree_sha256(target),
        )

    @classmethod
    def from_verified_digests(
        cls,
        *,
        store_root: str | Path,
        root: str | Path,
        condition: str,
        task_id: str | None,
        candidate_count: int,
        manifest_sha256: str,
        tree_sha256: str,
    ) -> PreparedWikiArtifact:
        """Bind digests computed by the Wiki projection validator without rescanning."""

        _target, relative = _prepared_wiki_path(store_root, root)
        return cls(
            condition=_condition(condition),
            task_id=_optional_task_id(task_id),
            candidate_count=_candidate_count(candidate_count),
            relative_path=relative,
            manifest_sha256=_sha256(manifest_sha256, "Wiki manifest digest"),
            tree_sha256=_sha256(tree_sha256, "Wiki tree digest"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "condition": self.condition,
            "task_id": self.task_id,
            "candidate_count": self.candidate_count,
            "relative_path": self.relative_path,
            "manifest_sha256": self.manifest_sha256,
            "tree_sha256": self.tree_sha256,
        }

    @classmethod
    def from_dict(cls, payload: Any) -> PreparedWikiArtifact:
        if not isinstance(payload, dict) or set(payload) != {
            "condition",
            "task_id",
            "candidate_count",
            "relative_path",
            "manifest_sha256",
            "tree_sha256",
        }:
            raise ValueError("prepared Wiki reference must use the canonical fields")
        return cls(
            condition=_condition(payload["condition"]),
            task_id=_optional_task_id(payload["task_id"]),
            candidate_count=_candidate_count(payload["candidate_count"]),
            relative_path=_safe_relative(payload["relative_path"], "prepared Wiki"),
            manifest_sha256=_sha256(payload["manifest_sha256"], "Wiki manifest digest"),
            tree_sha256=_sha256(payload["tree_sha256"], "Wiki tree digest"),
        )

    def verify(self, store_root: str | Path) -> PreparedWikiArtifact:
        root = Path(store_root).expanduser().absolute() / self.relative_path
        actual = PreparedWikiArtifact.create(
            store_root=store_root,
            root=root,
            condition=self.condition,
            task_id=self.task_id,
            candidate_count=self.candidate_count,
        )
        if actual != self:
            raise ValueError("prepared Wiki digest mismatch")
        return self


@dataclass(frozen=True, slots=True)
class LocalizationStoreManifest:
    protocol_id: str
    graph_build_id: str
    graph_fingerprint: str
    task_set_sha256: str
    task_ids: tuple[str, ...]
    rankings: dict[str, dict[str, str]]
    finite_wikis: dict[str, dict[str, PreparedWikiArtifact]]
    full_pool_wiki: PreparedWikiArtifact
    store_sha256: str

    def _content_dict(self) -> dict[str, Any]:
        return {
            "schema_version": _SCHEMA_VERSION,
            "status": "ready",
            "protocol_id": self.protocol_id,
            "graph_build_id": self.graph_build_id,
            "graph_fingerprint": self.graph_fingerprint,
            "task_set_sha256": self.task_set_sha256,
            "task_ids": list(self.task_ids),
            "rankings": self.rankings,
            "finite_wikis": {
                condition: {task_id: artifact.to_dict() for task_id, artifact in rows.items()}
                for condition, rows in self.finite_wikis.items()
            },
            "full_pool_wiki": self.full_pool_wiki.to_dict(),
        }

    def to_dict(self) -> dict[str, Any]:
        return {**self._content_dict(), "store_sha256": self.store_sha256}

    def public_manifest(
        self, protocol: LocalizationAnalysisProtocol = PAPER_ANALYSIS_PROTOCOL
    ) -> dict:
        """Publish the store index with rankings relocated to inputs/candidates/."""
        content = self._content_dict()
        content["rankings"] = {
            task_id: {**ref, "relative_path": f"candidates/{task_id}.json"}
            for task_id, ref in self.rankings.items()
        }
        return {
            **content,
            "store_sha256": canonical_json_sha256(content),
            "source_store_sha256": self.store_sha256,
            **_protocol_artifact(protocol),
        }

    @classmethod
    def from_public(
        cls, payload: dict, protocol: LocalizationAnalysisProtocol = PAPER_ANALYSIS_PROTOCOL
    ) -> LocalizationStoreManifest:
        """Verify both the published index and its link to the original store."""
        store = dict(payload)
        store.pop("protocol")
        store.pop("protocol_sha256")
        store["store_sha256"] = store.pop("source_store_sha256")
        store["rankings"] = {
            task_id: {**ref, "relative_path": f"rankings/{task_id}.json"}
            for task_id, ref in store["rankings"].items()
        }
        manifest = cls.from_dict(store, protocol=protocol)
        if manifest.public_manifest(protocol) != payload:
            raise ValueError(
                "Published localization index or protocol differs from its source store"
            )
        return manifest

    @classmethod
    def from_dict(
        cls,
        payload: Any,
        *,
        protocol: LocalizationAnalysisProtocol = PAPER_ANALYSIS_PROTOCOL,
    ) -> LocalizationStoreManifest:
        fields = {
            "schema_version",
            "status",
            "protocol_id",
            "graph_build_id",
            "graph_fingerprint",
            "task_set_sha256",
            "task_ids",
            "rankings",
            "finite_wikis",
            "full_pool_wiki",
            "store_sha256",
        }
        if not isinstance(payload, dict) or set(payload) != fields:
            raise ValueError("localization store manifest must use the canonical fields")
        if payload["schema_version"] != _SCHEMA_VERSION or payload["status"] != "ready":
            raise ValueError("localization store manifest is not a ready v1 artifact")
        expected_digest = _sha256(payload["store_sha256"], "store digest")
        content = {key: value for key, value in payload.items() if key != "store_sha256"}
        if canonical_json_sha256(content) != expected_digest:
            raise ValueError("localization store manifest digest mismatch")
        task_ids = _task_ids(payload["task_ids"])
        rankings = _rankings(payload["rankings"], task_ids)
        finite = _finite_wikis(payload["finite_wikis"], task_ids, protocol)
        full = PreparedWikiArtifact.from_dict(payload["full_pool_wiki"])
        if (
            full.condition != "FULL"
            or full.task_id is not None
            or full.candidate_count != protocol.full_pool_size
        ):
            raise ValueError("full-pool Wiki reference does not match the configured protocol")
        protocol_id = _text(payload["protocol_id"], "protocol ID")
        if protocol_id != protocol.protocol_id:
            raise ValueError("localization store protocol mismatch")
        return cls(
            protocol_id=protocol_id,
            graph_build_id=_text(payload["graph_build_id"], "graph build ID"),
            graph_fingerprint=_sha256(payload["graph_fingerprint"], "graph fingerprint"),
            task_set_sha256=_sha256(payload["task_set_sha256"], "task set digest"),
            task_ids=task_ids,
            rankings=rankings,
            finite_wikis=finite,
            full_pool_wiki=full,
            store_sha256=expected_digest,
        )


@dataclass(frozen=True, slots=True)
class LocalizationStore:
    root: Path
    manifest: LocalizationStoreManifest
    protocol: LocalizationAnalysisProtocol = PAPER_ANALYSIS_PROTOCOL

    def resolve(self, task_id: str, localization_budget: int) -> PreparedWikiArtifact:
        if task_id not in self.manifest.task_ids:
            raise KeyError(f"unknown localization task: {task_id}")
        label = self.protocol.condition_label(localization_budget)
        return (
            self.manifest.full_pool_wiki
            if label == "FULL"
            else self.manifest.finite_wikis[label][task_id]
        )

    def wiki_root(self, artifact: PreparedWikiArtifact) -> Path:
        root = self.root / artifact.relative_path
        if root.is_symlink() or not root.is_dir():
            raise ValueError("prepared Wiki root must be a regular directory")
        return root


def publish_localization_store(
    root: str | Path,
    *,
    tasks: Sequence[BenchmarkTask],
    graph_build_id: str,
    graph_fingerprint: str,
    rankings: Mapping[str, TaskLocalizationRanking],
    finite_wikis: Mapping[str, Mapping[str, PreparedWikiArtifact]],
    full_pool_wiki: PreparedWikiArtifact,
    preverified_artifacts: bool = False,
    protocol: LocalizationAnalysisProtocol = PAPER_ANALYSIS_PROTOCOL,
) -> LocalizationStoreManifest:
    """Atomically publish a complete store, optionally reusing fresh Wiki verification."""

    store_root = Path(root).expanduser().absolute()
    _ensure_protocol_artifact(store_root, protocol)
    if type(preverified_artifacts) is not bool:
        raise ValueError("preverified_artifacts must be a boolean")
    task_rows = _tasks(tasks)
    task_ids = tuple(task.task_id for task in task_rows)
    if set(rankings) != set(task_ids):
        raise ValueError("localization rankings do not cover the complete task roster")
    ranking_refs: dict[str, dict[str, str]] = {}
    for task in task_rows:
        ranking = rankings[task.task_id]
        path = store_root / "rankings" / f"{task.task_id}.json"
        loaded = load_task_ranking(
            path,
            task=task,
            graph_build_id=graph_build_id,
            graph_fingerprint=graph_fingerprint,
            protocol=protocol,
        )
        if loaded != ranking:
            raise ValueError("localization ranking content differs from the published artifact")
        ranking_refs[task.task_id] = {
            "relative_path": path.relative_to(store_root).as_posix(),
            "ranking_sha256": ranking.ranking_sha256,
        }
    finite = _validated_finite_artifacts(
        store_root,
        finite_wikis,
        task_ids,
        protocol,
        verify_content=not preverified_artifacts,
    )
    full = full_pool_wiki if preverified_artifacts else full_pool_wiki.verify(store_root)
    if (
        full.condition != "FULL"
        or full.task_id is not None
        or full.candidate_count != protocol.full_pool_size
    ):
        raise ValueError("full-pool Wiki reference does not match the configured protocol")
    content = {
        "schema_version": _SCHEMA_VERSION,
        "status": "ready",
        "protocol_id": protocol.protocol_id,
        "graph_build_id": _text(graph_build_id, "graph build ID"),
        "graph_fingerprint": _sha256(graph_fingerprint, "graph fingerprint"),
        "task_set_sha256": _task_set_digest(task_rows),
        "task_ids": list(task_ids),
        "rankings": ranking_refs,
        "finite_wikis": {
            condition: {task_id: artifact.to_dict() for task_id, artifact in rows.items()}
            for condition, rows in finite.items()
        },
        "full_pool_wiki": full.to_dict(),
    }
    manifest = LocalizationStoreManifest.from_dict(
        {**content, "store_sha256": canonical_json_sha256(content)},
        protocol=protocol,
    )
    path = store_root / "manifest.json"
    if path.exists():
        existing = LocalizationStoreManifest.from_dict(
            strict_json_loads(
                read_regular_bytes(path, label="localization store manifest").decode("utf-8"),
                label=str(path),
            ),
            protocol=protocol,
        )
        if existing != manifest:
            raise ValueError("existing localization store has different content")
        return existing
    atomic_write_json(path, manifest.to_dict())
    return manifest


def load_localization_store(
    root: str | Path,
    *,
    tasks: Sequence[BenchmarkTask],
    graph_build_id: str,
    graph_fingerprint: str,
    verify_content: bool = True,
    protocol: LocalizationAnalysisProtocol = PAPER_ANALYSIS_PROTOCOL,
) -> LocalizationStore:
    if type(verify_content) is not bool:
        raise ValueError("verify_content must be a boolean")
    store_root = Path(root).expanduser().absolute()
    _validate_protocol_artifact(store_root, protocol)
    path = store_root / "manifest.json"
    manifest = LocalizationStoreManifest.from_dict(
        strict_json_loads(
            read_regular_bytes(path, label="localization store manifest").decode("utf-8"),
            label=str(path),
        ),
        protocol=protocol,
    )
    task_rows = _tasks(tasks)
    expected_ids = tuple(task.task_id for task in task_rows)
    if manifest.task_ids != expected_ids or manifest.task_set_sha256 != _task_set_digest(task_rows):
        raise ValueError("localization store task roster mismatch")
    if manifest.graph_build_id != graph_build_id or manifest.graph_fingerprint != graph_fingerprint:
        raise ValueError("localization store graph identity mismatch")
    for task in task_rows:
        ref = manifest.rankings[task.task_id]
        ranking = load_task_ranking(
            store_root / ref["relative_path"],
            task=task,
            graph_build_id=graph_build_id,
            graph_fingerprint=graph_fingerprint,
            protocol=protocol,
        )
        if ranking.ranking_sha256 != ref["ranking_sha256"]:
            raise ValueError("localization ranking digest mismatch")
    if verify_content:
        for rows in manifest.finite_wikis.values():
            for artifact in rows.values():
                artifact.verify(store_root)
        manifest.full_pool_wiki.verify(store_root)
    return LocalizationStore(root=store_root, manifest=manifest, protocol=protocol)


def _protocol_artifact(protocol: LocalizationAnalysisProtocol) -> dict:
    content = {"schema_version": 1, "protocol": protocol.artifact_dict()}
    return {**content, "protocol_sha256": canonical_json_sha256(content)}


def _validate_protocol_artifact(
    root: Path,
    protocol: LocalizationAnalysisProtocol,
) -> None:
    path = root / "protocol.json"
    payload = strict_json_loads(
        read_regular_bytes(path, label="analysis protocol").decode("utf-8"),
        label=str(path),
    )
    if payload != _protocol_artifact(protocol):
        raise ValueError("prepared analysis protocol does not match the requested configuration")


def _ensure_protocol_artifact(
    root: Path,
    protocol: LocalizationAnalysisProtocol,
) -> None:
    path = root / "protocol.json"
    if path.exists() or path.is_symlink():
        _validate_protocol_artifact(root, protocol)
        return
    atomic_write_json(path, _protocol_artifact(protocol))


def _validated_finite_artifacts(
    root: Path,
    value: Mapping[str, Mapping[str, PreparedWikiArtifact]],
    task_ids: tuple[str, ...],
    protocol: LocalizationAnalysisProtocol,
    *,
    verify_content: bool,
) -> dict[str, dict[str, PreparedWikiArtifact]]:
    expected_labels = {protocol.condition_label(budget) for budget in protocol.finite_budgets}
    if set(value) != expected_labels:
        raise ValueError("finite Wiki conditions do not match the configured protocol")
    result: dict[str, dict[str, PreparedWikiArtifact]] = {}
    for budget in protocol.finite_budgets:
        label = protocol.condition_label(budget)
        rows = value[label]
        if set(rows) != set(task_ids):
            raise ValueError("finite Wikis do not cover the complete task roster")
        result[label] = {}
        for task_id in task_ids:
            artifact = rows[task_id]
            if not isinstance(artifact, PreparedWikiArtifact):
                raise ValueError("finite Wiki reference must be a PreparedWikiArtifact")
            if verify_content:
                artifact = artifact.verify(root)
            if (
                artifact.condition != label
                or artifact.task_id != task_id
                or artifact.candidate_count > budget
            ):
                raise ValueError("finite Wiki reference does not match its condition")
            result[label][task_id] = artifact
    _validate_realized_counts(result, task_ids, protocol)
    return result


def _prepared_wiki_path(
    store_root: str | Path,
    root: str | Path,
) -> tuple[Path, str]:
    base = Path(store_root).expanduser().absolute()
    target = Path(root).expanduser().absolute()
    try:
        relative = target.relative_to(base).as_posix()
    except ValueError as exc:
        raise ValueError("prepared Wiki must be inside the localization store") from exc
    return target, _safe_relative(relative, "prepared Wiki")


def _finite_wikis(
    value: Any,
    task_ids: tuple[str, ...],
    protocol: LocalizationAnalysisProtocol,
) -> dict[str, dict[str, PreparedWikiArtifact]]:
    if not isinstance(value, dict):
        raise ValueError("finite_wikis must be an object")
    parsed: dict[str, dict[str, PreparedWikiArtifact]] = {}
    for condition, rows in value.items():
        if not isinstance(rows, dict):
            raise ValueError("finite Wiki task rows must be objects")
        parsed[condition] = {
            task_id: PreparedWikiArtifact.from_dict(payload) for task_id, payload in rows.items()
        }
    return _validated_finite_shape(parsed, task_ids, protocol)


def _validated_finite_shape(
    value: dict[str, dict[str, PreparedWikiArtifact]],
    task_ids: tuple[str, ...],
    protocol: LocalizationAnalysisProtocol,
) -> dict[str, dict[str, PreparedWikiArtifact]]:
    expected = {protocol.condition_label(budget): budget for budget in protocol.finite_budgets}
    if set(value) != set(expected):
        raise ValueError("finite Wiki conditions do not match the configured protocol")
    for label, budget in expected.items():
        if set(value[label]) != set(task_ids):
            raise ValueError("finite Wikis do not cover the complete task roster")
        for task_id, artifact in value[label].items():
            if (
                artifact.condition != label
                or artifact.task_id != task_id
                or artifact.candidate_count > budget
            ):
                raise ValueError("finite Wiki reference does not match its condition")
    _validate_realized_counts(value, task_ids, protocol)
    return value


def _validate_realized_counts(
    value: Mapping[str, Mapping[str, PreparedWikiArtifact]],
    task_ids: tuple[str, ...],
    protocol: LocalizationAnalysisProtocol,
) -> None:
    for task_id in task_ids:
        counts = tuple(
            value[protocol.condition_label(budget)][task_id].candidate_count
            for budget in protocol.finite_budgets
        )
        if counts != tuple(sorted(counts)):
            raise ValueError("finite Wiki candidate counts must be non-decreasing")


def _rankings(value: Any, task_ids: tuple[str, ...]) -> dict[str, dict[str, str]]:
    if not isinstance(value, dict) or set(value) != set(task_ids):
        raise ValueError("ranking references do not cover the complete task roster")
    result: dict[str, dict[str, str]] = {}
    for task_id, row in value.items():
        if not isinstance(row, dict) or set(row) != {"relative_path", "ranking_sha256"}:
            raise ValueError("ranking reference must use canonical fields")
        result[task_id] = {
            "relative_path": _safe_relative(row["relative_path"], "ranking"),
            "ranking_sha256": _sha256(row["ranking_sha256"], "ranking digest"),
        }
    return result


def _tasks(tasks: Sequence[BenchmarkTask]) -> tuple[BenchmarkTask, ...]:
    rows = tuple(tasks)
    if not rows or any(not isinstance(task, BenchmarkTask) for task in rows):
        raise ValueError("localization task roster must contain BenchmarkTask records")
    if tuple(task.task_id for task in rows) != tuple(sorted(task.task_id for task in rows)):
        raise ValueError("localization task roster must use deterministic task order")
    if len({task.task_id for task in rows}) != len(rows):
        raise ValueError("localization task roster contains duplicate IDs")
    return rows


def _task_set_digest(tasks: Sequence[BenchmarkTask]) -> str:
    return canonical_json_sha256([task.to_dict() for task in tasks])


def _task_ids(value: Any) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError("task_ids must be a non-empty array")
    rows = tuple(_text(item, "task ID") for item in value)
    if rows != tuple(sorted(rows)) or len(rows) != len(set(rows)):
        raise ValueError("task_ids must be sorted and unique")
    return rows


def _condition(value: Any) -> str:
    text = _text(value, "condition")
    if text != "FULL" and (not text.startswith("K") or not text[1:].isdigit() or int(text[1:]) < 1):
        raise ValueError("condition must be FULL or a positive K-prefixed budget")
    return text


def _candidate_count(value: Any) -> int:
    if type(value) is not int or value < 1:
        raise ValueError("candidate count must be a positive integer")
    return value


def _optional_task_id(value: Any) -> str | None:
    return None if value is None else _text(value, "task ID")


def _safe_relative(value: Any, label: str) -> str:
    text = _text(value, f"{label} path")
    if "\\" in text:
        raise ValueError(f"{label} path must use POSIX separators")
    path = PurePosixPath(text)
    if path.is_absolute() or ".." in path.parts or path.as_posix() != text:
        raise ValueError(f"{label} path must stay inside the store")
    return text


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{label} must be non-empty trimmed text")
    return value


def _sha256(value: Any, label: str) -> str:
    text = _text(value, label)
    if len(text) != 64 or any(character not in "0123456789abcdef" for character in text):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return text


__all__ = [
    "LocalizationStore",
    "LocalizationStoreManifest",
    "PreparedWikiArtifact",
    "load_localization_store",
    "publish_localization_store",
]

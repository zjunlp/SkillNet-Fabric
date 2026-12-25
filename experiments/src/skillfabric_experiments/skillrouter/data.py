"""Strict local loading and validation for the SkillRouter Hard snapshot."""

from __future__ import annotations

import gzip
import hashlib
import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from skillfabric_experiments.core.artifacts import canonical_json_bytes
from skillfabric_experiments.skillrouter.config import DATA_ROOT, DEFAULT_SCORED_TASKS
from skillfabric_experiments.skillrouter.models import BenchmarkTask

HARD_SHARD_COUNT = 10
_HARD_FIELDS = {"skill_id", "name", "description", "body", "source"}
_LABEL_FIELDS = {
    "gt_skill_ids",
    "relevance",
    "core_gt_ids",
    "auxiliary_gt_ids",
    "task_type",
}


@dataclass(frozen=True, slots=True)
class HardSkillRecord:
    """One canonical record streamed from the Hard pool."""

    skill_id: str
    name: str
    description: str | tuple[str, ...]
    body: str
    source: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_id": self.skill_id,
            "name": self.name,
            "description": (
                list(self.description) if isinstance(self.description, tuple) else self.description
            ),
            "body": self.body,
            "source": self.source,
        }


@dataclass(frozen=True, slots=True)
class ScoringLabel:
    """Harness-private labels for one benchmark task."""

    task_id: str
    gt_skill_ids: tuple[str, ...]
    relevance: dict[str, int]
    core_gt_ids: tuple[str, ...]
    auxiliary_gt_ids: tuple[str, ...]
    task_type: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "relevance", dict(self.relevance))

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "gt_skill_ids": list(self.gt_skill_ids),
            "relevance": dict(sorted(self.relevance.items())),
            "core_gt_ids": list(self.core_gt_ids),
            "auxiliary_gt_ids": list(self.auxiliary_gt_ids),
            "task_type": self.task_type,
        }


@dataclass(frozen=True, slots=True)
class ScoringLabels:
    """An independent, non-route-visible collection of scoring labels."""

    records: tuple[ScoringLabel, ...]

    def __post_init__(self) -> None:
        task_ids = tuple(record.task_id for record in self.records)
        if len(task_ids) != len(set(task_ids)):
            raise ValueError("scoring labels contain duplicate task IDs")
        if task_ids != tuple(sorted(task_ids)):
            raise ValueError("scoring labels must use deterministic task order")

    def __len__(self) -> int:
        return len(self.records)

    @property
    def task_ids(self) -> tuple[str, ...]:
        return tuple(record.task_id for record in self.records)

    def for_task(self, task_id: str) -> ScoringLabel:
        for record in self.records:
            if record.task_id == task_id:
                return record
        raise KeyError(f"unknown scoring task: {task_id}")

    def to_dict(self) -> dict[str, dict[str, Any]]:
        return {record.task_id: record.to_dict() for record in self.records}


@dataclass(frozen=True, slots=True)
class RouteDataValidationReport:
    """Label-free identity of the configured task roster exposed to a router."""

    metadata_tasks: int
    scored_tasks: int
    scored_task_ids_sha256: str
    tasks_sha256: str
    snapshot_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "metadata_tasks": self.metadata_tasks,
            "scored_tasks": self.scored_tasks,
            "scored_task_ids_sha256": self.scored_task_ids_sha256,
            "tasks_sha256": self.tasks_sha256,
            "snapshot_sha256": self.snapshot_sha256,
        }


@dataclass(frozen=True, slots=True)
class DataValidationReport:
    """Deterministic integrity report for one validated snapshot."""

    hard_records: int
    unique_skill_ids: int
    metadata_tasks: int
    scored_tasks: int
    single_skill_tasks: int
    multi_skill_tasks: int
    generic_only_tasks: int
    max_core_gold: int
    scored_task_ids_sha256: str
    all_gold_in_hard_pool: bool
    hard_skills_sha256: str
    tasks_sha256: str
    scoring_labels_sha256: str
    snapshot_sha256: str

    @property
    def all_core_gold_in_hard_pool(self) -> bool:
        """Alias for ``all_gold_in_hard_pool``, which covers all gold IDs."""

        return self.all_gold_in_hard_pool

    def digest_payload(self) -> dict[str, Any]:
        return {
            "hard_records": self.hard_records,
            "unique_skill_ids": self.unique_skill_ids,
            "metadata_tasks": self.metadata_tasks,
            "scored_tasks": self.scored_tasks,
            "single_skill_tasks": self.single_skill_tasks,
            "multi_skill_tasks": self.multi_skill_tasks,
            "generic_only_tasks": self.generic_only_tasks,
            "max_core_gold": self.max_core_gold,
            "scored_task_ids_sha256": self.scored_task_ids_sha256,
            "all_gold_in_hard_pool": self.all_gold_in_hard_pool,
            "hard_skills_sha256": self.hard_skills_sha256,
            "tasks_sha256": self.tasks_sha256,
            "scoring_labels_sha256": self.scoring_labels_sha256,
        }

    def to_dict(self) -> dict[str, Any]:
        return {**self.digest_payload(), "snapshot_sha256": self.snapshot_sha256}


DataReport = DataValidationReport


def load_benchmark(
    data_root: str | Path = DATA_ROOT,
) -> tuple[tuple[BenchmarkTask, ...], ScoringLabels]:
    """Load tasks and scoring labels, excluding generic-only tasks."""

    all_tasks = load_tasks(data_root)
    all_labels = load_scoring_labels(
        data_root,
        expected_task_ids=(task.task_id for task in all_tasks),
    )
    scored_ids = {
        record.task_id for record in all_labels.records if record.task_type != "generic_only"
    }
    tasks = tuple(task for task in all_tasks if task.task_id in scored_ids)
    labels = ScoringLabels(
        tuple(record for record in all_labels.records if record.task_id in scored_ids)
    )
    return tasks, labels


def load_tasks(data_root: str | Path = DATA_ROOT) -> tuple[BenchmarkTask, ...]:
    """Load route-visible fields from tasks.jsonl without reading labels."""

    tasks_path = _bench_root(data_root) / "tasks.jsonl"
    records: dict[str, BenchmarkTask] = {}
    try:
        with tasks_path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                payload = strict_json_loads(
                    line,
                    label=f"{tasks_path}:{line_number}",
                )
                if not isinstance(payload, dict):
                    raise ValueError(f"task must be a JSON object: {tasks_path}:{line_number}")
                task_id = _require_text(
                    payload.get("task_id"),
                    f"{tasks_path}:{line_number} task_id",
                )
                if task_id in records:
                    raise ValueError(f"duplicate task ID: {task_id}")
                records[task_id] = BenchmarkTask(
                    task_id=task_id,
                    instruction_text=_require_text(
                        payload.get("instruction_text"),
                        f"{tasks_path}:{line_number} instruction_text",
                    ),
                )
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"cannot read task metadata: {tasks_path}") from exc
    return tuple(records[task_id] for task_id in sorted(records))


def load_scored_tasks(
    data_root: str | Path = DATA_ROOT,
    *,
    scored_tasks_path: str | Path = DEFAULT_SCORED_TASKS,
) -> tuple[BenchmarkTask, ...]:
    """Load the configured route roster without opening scoring-label files."""

    return _select_scored_tasks(
        load_tasks(data_root),
        task_ids=load_task_roster(scored_tasks_path),
    )


def load_task_roster(path: str | Path = DEFAULT_SCORED_TASKS) -> tuple[str, ...]:
    """Load one deterministic task ID per line from a routing profile asset."""

    roster_path = Path(path).expanduser().resolve()
    try:
        lines = roster_path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"cannot read scored task roster: {roster_path}") from exc
    if not lines:
        raise ValueError("scored task roster must not be empty")
    task_ids = tuple(
        _require_text(line, f"{roster_path}:{line_number}")
        for line_number, line in enumerate(lines, start=1)
    )
    if len(task_ids) != len(set(task_ids)):
        raise ValueError("scored task roster must not contain duplicate task IDs")
    if task_ids != tuple(sorted(task_ids)):
        raise ValueError("scored task roster must use deterministic task order")
    return task_ids


def _select_scored_tasks(
    tasks: tuple[BenchmarkTask, ...],
    *,
    task_ids: Iterable[str],
) -> tuple[BenchmarkTask, ...]:
    expected_ids = _expected_task_id_set(task_ids)
    records = {task.task_id: task for task in tasks}
    missing = sorted(expected_ids - set(records))
    if missing:
        raise ValueError(
            f"configured route task IDs are missing from tasks.jsonl: {', '.join(missing[:5])}"
        )
    return tuple(records[task_id] for task_id in sorted(expected_ids))


def validate_route_data(
    data_root: str | Path = DATA_ROOT,
    *,
    scored_tasks_path: str | Path = DEFAULT_SCORED_TASKS,
) -> RouteDataValidationReport:
    """Validate only route-visible metadata for the configured task roster."""

    all_tasks = load_tasks(data_root)
    tasks = _select_scored_tasks(
        all_tasks,
        task_ids=load_task_roster(scored_tasks_path),
    )
    task_ids_sha256 = canonical_json_sha256([task.task_id for task in tasks])
    tasks_sha256 = canonical_json_sha256(_route_task_payload(tasks))
    payload = {
        "metadata_tasks": len(all_tasks),
        "scored_tasks": len(tasks),
        "scored_task_ids_sha256": task_ids_sha256,
        "tasks_sha256": tasks_sha256,
    }
    return RouteDataValidationReport(
        **payload,
        snapshot_sha256=canonical_json_sha256(payload),
    )


def load_scoring_labels(
    data_root: str | Path = DATA_ROOT,
    *,
    expected_task_ids: Iterable[str] | None = None,
    select_expected: bool = False,
) -> ScoringLabels:
    """Load relevance labels without reading task metadata."""

    if type(select_expected) is not bool:
        raise ValueError("select_expected must be a boolean")
    if select_expected and expected_task_ids is None:
        raise ValueError("select_expected requires expected task IDs")
    relevance_path = _bench_root(data_root) / "relevance.json"
    try:
        relevance_text = relevance_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"cannot read scoring labels: {relevance_path}") from exc
    relevance_payload = strict_json_loads(relevance_text, label=str(relevance_path))
    if not isinstance(relevance_payload, dict):
        raise ValueError("relevance.json must contain an object keyed by task ID")
    records = {
        _require_text(task_id, "relevance task ID"): _parse_scoring_label(task_id, payload)
        for task_id, payload in relevance_payload.items()
    }
    if expected_task_ids is not None:
        expected_ids = _expected_task_id_set(expected_task_ids)
        if select_expected:
            missing_ids = expected_ids - set(records)
            if missing_ids:
                raise ValueError("scoring labels are missing expected task IDs")
            records = {task_id: records[task_id] for task_id in expected_ids}
        elif set(records) != expected_ids:
            raise ValueError("scoring labels must contain exactly the expected task IDs")
    return ScoringLabels(tuple(records[task_id] for task_id in sorted(records)))


def iter_hard_skills(data_root: str | Path = DATA_ROOT) -> Iterator[HardSkillRecord]:
    """Stream the ten canonical Hard shards in deterministic order."""

    for path in _hard_shards(data_root):
        try:
            with gzip.open(path, "rt", encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, start=1):
                    if not line.strip():
                        continue
                    payload = strict_json_loads(
                        line,
                        label=f"{path}:{line_number}",
                    )
                    yield _parse_hard_skill(payload, path, line_number)
        except (OSError, UnicodeError, EOFError) as exc:
            raise ValueError(f"cannot read Hard shard: {path}") from exc


def validate_data(
    data_root: str | Path = DATA_ROOT,
) -> DataValidationReport:
    """Validate current dataset structure, closure, and semantic digests."""

    tasks = load_tasks(data_root)
    scoring_labels = load_scoring_labels(
        data_root,
        expected_task_ids=(task.task_id for task in tasks),
    )
    skill_ids: set[str] = set()
    hard_hasher = hashlib.sha256()
    hard_hasher.update(b"[")
    hard_records = 0
    for record in iter_hard_skills(data_root):
        if record.skill_id in skill_ids:
            raise ValueError(f"Hard pool contains duplicate skill ID: {record.skill_id}")
        skill_ids.add(record.skill_id)
        if hard_records:
            hard_hasher.update(b",")
        hard_hasher.update(_canonical_json_bytes(record.to_dict()))
        hard_records += 1
    hard_hasher.update(b"]")

    labels = scoring_labels.records
    formal = tuple(label for label in labels if label.task_type != "generic_only")
    generic = tuple(label for label in labels if label.task_type == "generic_only")
    single = sum(len(label.core_gt_ids) == 1 for label in formal)
    multi = sum(len(label.core_gt_ids) > 1 for label in formal)
    max_core = max((len(label.core_gt_ids) for label in formal), default=0)
    scored_task_ids_sha256 = canonical_json_sha256(sorted(label.task_id for label in formal))
    gold_ids = {skill_id for label in labels for skill_id in label.gt_skill_ids}
    missing_gold = sorted(gold_ids - skill_ids)
    if missing_gold:
        preview = ", ".join(missing_gold[:5])
        raise ValueError(f"all gold IDs must be present in the hard pool; missing: {preview}")

    scored_ids = {label.task_id for label in formal}
    route_tasks = _route_task_payload(task for task in tasks if task.task_id in scored_ids)
    tasks_sha256 = canonical_json_sha256(route_tasks)
    counts = {
        "hard_records": hard_records,
        "unique_skill_ids": len(skill_ids),
        "metadata_tasks": len(tasks),
        "scored_tasks": len(formal),
        "single_skill_tasks": single,
        "multi_skill_tasks": multi,
        "generic_only_tasks": len(generic),
        "max_core_gold": max_core,
    }
    scoring_labels_sha256 = canonical_json_sha256([label.to_dict() for label in labels])
    report_without_snapshot = {
        **counts,
        "scored_task_ids_sha256": scored_task_ids_sha256,
        "all_gold_in_hard_pool": True,
        "hard_skills_sha256": hard_hasher.hexdigest(),
        "tasks_sha256": tasks_sha256,
        "scoring_labels_sha256": scoring_labels_sha256,
    }
    return DataValidationReport(
        **report_without_snapshot,
        snapshot_sha256=canonical_json_sha256(report_without_snapshot),
    )


def canonical_json_sha256(value: Any) -> str:
    """Hash one JSON value using the repository's canonical encoding."""

    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _route_task_payload(tasks: Iterable[BenchmarkTask]) -> list[dict[str, str]]:
    return [{"task_id": task.task_id, "instruction_text": task.instruction_text} for task in tasks]


class _DuplicateJsonKeyError(Exception):
    def __init__(self, key: str) -> None:
        super().__init__(key)
        self.key = key


def strict_json_loads(text: str, *, label: str = "JSON") -> Any:
    """Decode JSON while rejecting duplicate keys at every object depth."""

    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise _DuplicateJsonKeyError(key)
            result[key] = value
        return result

    try:
        return json.loads(text, object_pairs_hook=unique_object)
    except _DuplicateJsonKeyError as exc:
        raise ValueError(f"duplicate JSON key {exc.key!r} in {label}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in {label}") from exc


def _canonical_json_bytes(value: Any) -> bytes:
    try:
        return canonical_json_bytes(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("value must be JSON-safe") from exc


def _hard_shards(data_root: str | Path) -> tuple[Path, ...]:
    root = Path(data_root).expanduser().resolve() / "skills"
    expected_names = tuple(f"part-{index:05d}.jsonl.gz" for index in range(HARD_SHARD_COUNT))
    actual = tuple(sorted(path.name for path in root.glob("*.jsonl.gz"))) if root.is_dir() else ()
    if actual != expected_names:
        raise ValueError("Hard pool must contain exactly the 10 canonical gzip shards")
    return tuple(root / name for name in expected_names)


def _bench_root(data_root: str | Path) -> Path:
    return Path(data_root).expanduser().resolve() / "bench"


def _parse_hard_skill(payload: Any, path: Path, line_number: int) -> HardSkillRecord:
    if not isinstance(payload, dict) or set(payload) != _HARD_FIELDS:
        raise ValueError(f"Hard skill must use canonical fields: {path}:{line_number}")
    skill_id = _require_text(payload["skill_id"], f"{path}:{line_number} skill_id")
    description_payload = payload["description"]
    if isinstance(description_payload, str):
        description: str | tuple[str, ...] = description_payload
    elif isinstance(description_payload, list):
        description = tuple(
            _require_string(item, f"{path}:{line_number} description")
            for item in description_payload
        )
    else:
        raise ValueError(f"{path}:{line_number} description must be a string or string array")
    return HardSkillRecord(
        skill_id=skill_id,
        name=_require_string(payload["name"], f"{path}:{line_number} name"),
        description=description,
        body=_require_string(payload["body"], f"{path}:{line_number} body"),
        source=_require_string(payload["source"], f"{path}:{line_number} source"),
    )


def _parse_scoring_label(task_id: str, payload: Any) -> ScoringLabel:
    if not isinstance(payload, dict) or set(payload) != _LABEL_FIELDS:
        raise ValueError(f"scoring label for {task_id} must use canonical fields")
    gt_ids = _text_tuple(payload["gt_skill_ids"], f"{task_id} gt_skill_ids")
    core_ids = _text_tuple(payload["core_gt_ids"], f"{task_id} core_gt_ids")
    auxiliary_ids = _text_tuple(
        payload["auxiliary_gt_ids"],
        f"{task_id} auxiliary_gt_ids",
    )
    if not set(core_ids).issubset(gt_ids) or not set(auxiliary_ids).issubset(gt_ids):
        raise ValueError(f"scoring label for {task_id} has gold subset mismatch")
    if set(core_ids) & set(auxiliary_ids):
        raise ValueError(f"scoring label for {task_id} has overlapping gold subsets")
    if set(core_ids) | set(auxiliary_ids) != set(gt_ids):
        raise ValueError(f"scoring label for {task_id} has incomplete gold partition")
    relevance_payload = payload["relevance"]
    if not isinstance(relevance_payload, dict):
        raise ValueError(f"scoring relevance for {task_id} must be an object")
    relevance: dict[str, int] = {}
    for skill_id, score in relevance_payload.items():
        checked_id = _require_text(skill_id, f"{task_id} relevance skill ID")
        if isinstance(score, bool) or not isinstance(score, int) or score < 0:
            raise ValueError(f"scoring relevance for {task_id} must use non-negative integers")
        relevance[checked_id] = score
    if not set(gt_ids).issubset(relevance):
        raise ValueError(f"scoring label for {task_id} has gold IDs without relevance")
    task_type = _require_text(payload["task_type"], f"{task_id} task_type")
    if task_type not in {"clean", "mixed", "generic_only"}:
        raise ValueError(f"scoring label for {task_id} has invalid task_type")
    if task_type == "generic_only" and core_ids:
        raise ValueError(f"generic_only task {task_id} must have no core gold")
    if task_type != "generic_only" and not core_ids:
        raise ValueError(f"scored task {task_id} must have core gold")
    return ScoringLabel(
        task_id=task_id,
        gt_skill_ids=gt_ids,
        relevance=relevance,
        core_gt_ids=core_ids,
        auxiliary_gt_ids=auxiliary_ids,
        task_type=task_type,
    )


def _text_tuple(value: Any, label: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be a JSON array")
    result = tuple(_require_text(item, label) for item in value)
    if len(result) != len(set(result)):
        raise ValueError(f"{label} must not contain duplicates")
    return result


def _expected_task_id_set(values: Iterable[str]) -> set[str]:
    if isinstance(values, (str, bytes)):
        raise ValueError("expected task IDs must be an iterable of strings")
    task_ids = tuple(_require_text(value, "expected task ID") for value in values)
    if len(task_ids) != len(set(task_ids)):
        raise ValueError("expected task IDs must be unique")
    return set(task_ids)


def _require_string(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string")
    return value


def _require_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{label} must be a non-empty, trimmed string")
    return value

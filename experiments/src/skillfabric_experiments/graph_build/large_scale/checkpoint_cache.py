"""Stream-based JSON checkpoint cache compatible with SkillFabric artifacts."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from skillfabric.storage.checkpoint_cache import CheckpointCacheError

_CHECKPOINT_NAME = re.compile(r"^(?P<sequence>[0-9]{8})\.json$")
_CHECKPOINT_TEMP_NAME = re.compile(r"^[0-9]{8}\.json\.tmp$")


class StreamingJsonObjectCheckpointCache:
    """Persist object caches without materializing a second serialized string."""

    def __init__(self, path: str | Path | None, *, interval: int) -> None:
        if isinstance(interval, bool) or not isinstance(interval, int) or interval < 1:
            raise ValueError("checkpoint interval must be a positive integer")
        self.path = None if path is None else Path(path)
        self.interval = interval
        self._entries: dict[str, dict[str, Any]] = {}
        self._pending: dict[str, dict[str, Any]] = {}
        self._next_sequence = 1

    @property
    def checkpoint_dir(self) -> Path | None:
        if self.path is None:
            return None
        return self.path.with_name(f"{self.path.stem}.checkpoints")

    @property
    def retired_checkpoint_dir(self) -> Path | None:
        checkpoint_dir = self.checkpoint_dir
        if checkpoint_dir is None:
            return None
        return checkpoint_dir.with_name(f"{checkpoint_dir.name}.retired")

    def load(self) -> dict[str, dict[str, Any]]:
        self._entries = {}
        self._pending = {}
        self._next_sequence = 1
        if self.path is not None and (self.path.exists() or self.path.is_symlink()):
            if self.path.is_symlink() or not self.path.is_file():
                raise CheckpointCacheError(f"canonical cache must be a regular file: {self.path}")
            self._merge(_read_json_object(self.path, label="canonical cache"), self.path)

        retired_dir = self.retired_checkpoint_dir
        if retired_dir is not None and (retired_dir.exists() or retired_dir.is_symlink()):
            if self.path is None or not self.path.is_file() or self.path.is_symlink():
                raise CheckpointCacheError(
                    f"retired checkpoint directory has no canonical cache: {retired_dir}"
                )
            _validate_retired_checkpoint_dir(retired_dir)

        checkpoint_dir = self.checkpoint_dir
        try:
            if checkpoint_dir is None or not checkpoint_dir.exists():
                return dict(self._entries)
            if checkpoint_dir.is_symlink() or not checkpoint_dir.is_dir():
                raise CheckpointCacheError(
                    f"checkpoint path must be a non-symlink directory: {checkpoint_dir}"
                )
            shards: list[tuple[int, Path]] = []
            for candidate in checkpoint_dir.iterdir():
                match = _CHECKPOINT_NAME.fullmatch(candidate.name)
                if match is not None and candidate.is_file() and not candidate.is_symlink():
                    shards.append((int(match.group("sequence")), candidate))
                    continue
                if (
                    _CHECKPOINT_TEMP_NAME.fullmatch(candidate.name)
                    and candidate.is_file()
                    and not candidate.is_symlink()
                ):
                    continue
                raise CheckpointCacheError(f"unexpected checkpoint artifact: {candidate}")
        except OSError as exc:
            raise CheckpointCacheError(
                f"failed to inspect checkpoint directory {checkpoint_dir}: {exc}"
            ) from exc

        for expected_sequence, (sequence, shard_path) in enumerate(sorted(shards), start=1):
            if sequence != expected_sequence:
                raise CheckpointCacheError(
                    f"checkpoint sequence must be contiguous from 00000001; found {shard_path.name}"
                )
            additions = _read_json_object(shard_path, label="checkpoint shard")
            if len(additions) > self.interval:
                raise CheckpointCacheError(
                    f"checkpoint shard exceeds interval {self.interval}: {shard_path}"
                )
            self._merge(additions, shard_path)
            self._next_sequence = sequence + 1
        return dict(self._entries)

    def record(self, key: str, value: dict[str, Any]) -> None:
        normalized_key = str(key)
        existing = self._entries.get(normalized_key)
        if existing is not None:
            if existing != value:
                raise CheckpointCacheError(f"conflicting cache entry for key {normalized_key}")
            return
        self._entries[normalized_key] = value
        self._pending[normalized_key] = value
        if len(self._pending) >= self.interval:
            self.flush()

    def flush(self) -> None:
        if not self._pending or self.path is None:
            return
        checkpoint_dir = self.checkpoint_dir
        assert checkpoint_dir is not None
        shard_path = checkpoint_dir / f"{self._next_sequence:08d}.json"
        try:
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            _atomic_dump_json_object(shard_path, self._pending)
        except (OSError, ValueError) as exc:
            raise CheckpointCacheError(
                f"failed to write checkpoint shard {shard_path}: {exc}"
            ) from exc
        self._pending = {}
        self._next_sequence += 1

    def compact(self) -> None:
        if self.path is None:
            return
        self.flush()
        try:
            _atomic_dump_json_object(self.path, self._entries)
        except (OSError, ValueError) as exc:
            raise CheckpointCacheError(
                f"failed to write canonical cache {self.path}: {exc}"
            ) from exc
        checkpoint_dir = self.checkpoint_dir
        if checkpoint_dir is None or not checkpoint_dir.exists():
            retired_dir = self.retired_checkpoint_dir
            if retired_dir is not None and (retired_dir.exists() or retired_dir.is_symlink()):
                try:
                    _remove_retired_checkpoint_dir(retired_dir)
                except OSError as exc:
                    raise CheckpointCacheError(
                        f"failed to remove retired checkpoint directory {retired_dir}: {exc}"
                    ) from exc
            return
        retired_dir = self.retired_checkpoint_dir
        assert retired_dir is not None
        try:
            if retired_dir.exists() or retired_dir.is_symlink():
                _remove_retired_checkpoint_dir(retired_dir)
            checkpoint_dir.replace(retired_dir)
            _remove_retired_checkpoint_dir(retired_dir)
        except OSError as exc:
            raise CheckpointCacheError(
                f"failed to remove retired checkpoint directory {retired_dir}: {exc}"
            ) from exc

    def _merge(self, additions: dict[str, dict[str, Any]], source: Path) -> None:
        for key, value in additions.items():
            existing = self._entries.get(key)
            if existing is not None and existing != value:
                raise CheckpointCacheError(f"conflicting cache entry for key {key} in {source}")
            self._entries[key] = value


def _read_json_object(path: Path, *, label: str) -> dict[str, dict[str, Any]]:
    try:
        with path.open("r", encoding="utf-8") as stream:
            payload = json.load(
                stream,
                object_pairs_hook=_unique_json_object,
                parse_constant=_reject_json_constant,
            )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise CheckpointCacheError(f"failed to read {label} {path}: {exc}") from exc
    if not isinstance(payload, dict) or any(
        not isinstance(value, dict) for value in payload.values()
    ):
        raise CheckpointCacheError(f"{label} must map keys to JSON objects: {path}")
    return {str(key): value for key, value in payload.items()}


def _atomic_dump_json_object(path: Path, payload: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(
                payload,
                stream,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _validate_retired_checkpoint_dir(path: Path) -> None:
    if path.is_symlink() or not path.is_dir():
        raise CheckpointCacheError(f"retired checkpoint path must be a directory: {path}")
    for candidate in path.iterdir():
        if (
            candidate.is_symlink()
            or not candidate.is_file()
            or not (
                _CHECKPOINT_NAME.fullmatch(candidate.name)
                or _CHECKPOINT_TEMP_NAME.fullmatch(candidate.name)
            )
        ):
            raise CheckpointCacheError(f"unexpected retired checkpoint artifact: {candidate}")


def _remove_retired_checkpoint_dir(path: Path) -> None:
    _validate_retired_checkpoint_dir(path)
    for candidate in path.iterdir():
        candidate.unlink()
    path.rmdir()


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for key, value in pairs:
        if key in payload:
            raise ValueError(f"duplicate JSON key: {key}")
        payload[key] = value
    return payload


def _reject_json_constant(value: str) -> Any:
    raise ValueError(f"non-finite JSON number: {value}")


JsonObjectCheckpointCache = StreamingJsonObjectCheckpointCache

__all__ = [
    "CheckpointCacheError",
    "JsonObjectCheckpointCache",
    "StreamingJsonObjectCheckpointCache",
]

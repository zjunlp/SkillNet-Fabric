from __future__ import annotations

import json
from pathlib import Path

import pytest
from skillfabric.storage.checkpoint_cache import CheckpointCacheError

import skillfabric_experiments.graph_build.large_scale.checkpoint_cache as checkpoint_cache_module
from skillfabric_experiments.graph_build.large_scale.checkpoint_cache import (
    StreamingJsonObjectCheckpointCache,
)


def _dump(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")


def test_streaming_cache_loads_and_compacts_product_compatible_shards(tmp_path: Path) -> None:
    path = tmp_path / "cache.json"
    _dump(path, {"a": {"value": 1}})
    _dump(tmp_path / "cache.checkpoints" / "00000001.json", {"b": {"value": 2}})
    cache = StreamingJsonObjectCheckpointCache(path, interval=1)

    assert cache.load() == {"a": {"value": 1}, "b": {"value": 2}}
    cache.record("c", {"value": 3})
    cache.compact()

    with path.open("r", encoding="utf-8") as stream:
        assert json.load(stream) == {
            "a": {"value": 1},
            "b": {"value": 2},
            "c": {"value": 3},
        }
    assert not (tmp_path / "cache.checkpoints").exists()


def test_streaming_cache_never_uses_path_text_helpers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "cache.json"
    _dump(path, {"a": {"value": 1}})

    def reject(*_args: object, **_kwargs: object) -> str:
        raise AssertionError("whole-file text helpers are forbidden for graph caches")

    monkeypatch.setattr(Path, "read_text", reject)
    monkeypatch.setattr(Path, "write_text", reject)
    cache = StreamingJsonObjectCheckpointCache(path, interval=1)

    assert cache.load() == {"a": {"value": 1}}
    cache.record("b", {"value": 2})
    cache.compact()


def test_streaming_cache_rejects_conflicting_resume_entry(tmp_path: Path) -> None:
    path = tmp_path / "cache.json"
    _dump(path, {"a": {"value": 1}})
    _dump(tmp_path / "cache.checkpoints" / "00000001.json", {"a": {"value": 2}})

    with pytest.raises(CheckpointCacheError, match="conflicting cache entry"):
        StreamingJsonObjectCheckpointCache(path, interval=1).load()


@pytest.mark.parametrize(
    "content",
    [
        '{"a":{"value":1},"a":{"value":1}}\n',
        '{"a":{"value":NaN}}\n',
    ],
)
def test_streaming_cache_rejects_noncanonical_json(content: str, tmp_path: Path) -> None:
    path = tmp_path / "cache.json"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(CheckpointCacheError, match="failed to read"):
        StreamingJsonObjectCheckpointCache(path, interval=1).load()


def test_streaming_cache_rejects_nonfinite_values_before_writing(tmp_path: Path) -> None:
    cache = StreamingJsonObjectCheckpointCache(tmp_path / "cache.json", interval=1)
    cache.load()

    with pytest.raises(CheckpointCacheError, match="failed to write"):
        cache.record("a", {"value": float("nan")})


def test_compaction_remains_resumable_when_retired_shard_cleanup_is_interrupted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "cache.json"
    cache = StreamingJsonObjectCheckpointCache(path, interval=1)
    cache.load()
    cache.record("a", {"value": 1})
    cache.record("b", {"value": 2})

    with monkeypatch.context() as patch:
        patch.setattr(
            checkpoint_cache_module,
            "_remove_retired_checkpoint_dir",
            lambda _path: (_ for _ in ()).throw(OSError("interrupted cleanup")),
            raising=False,
        )
        with pytest.raises(CheckpointCacheError, match="retired checkpoint"):
            cache.compact()

    checkpoint_dir = tmp_path / "cache.checkpoints"
    retired_dir = tmp_path / "cache.checkpoints.retired"
    assert path.is_file()
    assert not checkpoint_dir.exists()
    assert retired_dir.is_dir()

    resumed = StreamingJsonObjectCheckpointCache(path, interval=1)
    assert resumed.load() == {"a": {"value": 1}, "b": {"value": 2}}
    resumed.compact()
    assert not retired_dir.exists()


def test_retired_checkpoint_directory_requires_canonical_cache(tmp_path: Path) -> None:
    path = tmp_path / "cache.json"
    _dump(tmp_path / "cache.checkpoints.retired" / "00000001.json", {"a": {"value": 1}})

    with pytest.raises(CheckpointCacheError, match="has no canonical cache"):
        StreamingJsonObjectCheckpointCache(path, interval=1).load()

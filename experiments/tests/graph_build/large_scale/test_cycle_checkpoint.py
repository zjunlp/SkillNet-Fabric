from __future__ import annotations

import json
from pathlib import Path

import pytest

from skillfabric_experiments.graph_build.large_scale.cycle_checkpoint import (
    CycleCheckpointError,
    CycleCheckpointIdentity,
    CycleProjectionCheckpoint,
    CycleResponseRecord,
    CycleWaveManifest,
    ReplacementRecord,
)


def _digest(character: str) -> str:
    return "sha256:" + character * 64


def _identity(*, base_digest: str | None = None) -> CycleCheckpointIdentity:
    return CycleCheckpointIdentity(
        strategy_version="scc-edge-disjoint-v1",
        base_relation_sha256=base_digest or _digest("a"),
        prompt_id="large_scale_dependency_cycle",
        prompt_fingerprint="f" * 64,
        model="openai/responses/gpt-5.6-luna",
        reasoning_effort="medium",
    )


def _manifest() -> CycleWaveManifest:
    return CycleWaveManifest(
        wave_index=1,
        graph_digest=_digest("b"),
        cycle_pair_keys=(
            (("skill:a", "skill:b"), ("skill:a", "skill:c"), ("skill:b", "skill:c")),
            (("skill:d", "skill:e"), ("skill:d", "skill:f"), ("skill:e", "skill:f")),
        ),
        concurrency=192,
        max_inflight_prompt_tokens=12_000_000,
        rate_limit_per_minute=900.0,
    )


def _response(
    pair_keys: tuple[tuple[str, str], ...],
    *,
    relation: str,
    reason: str,
) -> CycleResponseRecord:
    return CycleResponseRecord(
        cycle_pair_keys=pair_keys,
        replacements=tuple(
            ReplacementRecord(
                pair_key=pair_key,
                relation=relation if index == 0 else "depend_on",
                confidence=0.7 + index / 100,
                reason=f"{reason} {index}",
            )
            for index, pair_key in enumerate(pair_keys)
        ),
    )


def test_checkpoint_initializes_canonical_empty_state(tmp_path: Path) -> None:
    root = tmp_path / "cycle_projection"

    checkpoint = CycleProjectionCheckpoint.open(root, _identity())

    assert checkpoint.next_wave == 1
    assert checkpoint.cycle_review_count == 0
    assert checkpoint.overlay == {}
    assert checkpoint.provider_attempt_count == 0
    assert checkpoint.estimated_prompt_tokens == 0
    assert checkpoint.transport_failure_count == 0
    assert checkpoint.elapsed_seconds == 0.0
    assert checkpoint.concurrency_tier_index == 0
    assert checkpoint.pending_wave is None
    assert checkpoint.complete is False
    payload = json.loads((root / "state.json").read_text(encoding="utf-8"))
    assert payload["identity"] == _identity().to_dict()


def test_partial_wave_resumes_only_recorded_response_slots(tmp_path: Path) -> None:
    root = tmp_path / "cycle_projection"
    checkpoint = CycleProjectionCheckpoint.open(root, _identity())
    manifest = _manifest()
    first_response = _response(
        manifest.cycle_pair_keys[0],
        relation="compose_with",
        reason="first",
    )

    checkpoint.start_wave(manifest)
    checkpoint.record_response(0, first_response)
    reloaded = CycleProjectionCheckpoint.open(root, _identity())

    assert reloaded.pending_wave == manifest
    assert reloaded.response_slots() == {0: first_response}
    assert reloaded.missing_slots() == (1,)


def test_response_slots_are_idempotent_but_conflicts_fail_closed(tmp_path: Path) -> None:
    checkpoint = CycleProjectionCheckpoint.open(tmp_path / "checkpoint", _identity())
    manifest = _manifest()
    response = _response(
        manifest.cycle_pair_keys[0],
        relation="compose_with",
        reason="stable",
    )
    checkpoint.start_wave(manifest)

    checkpoint.record_response(0, response)
    checkpoint.record_response(0, response)

    conflict = _response(
        manifest.cycle_pair_keys[0],
        relation="none",
        reason="conflict",
    )
    with pytest.raises(CycleCheckpointError, match="conflicting response slot"):
        checkpoint.record_response(0, conflict)


def test_commit_requires_every_slot_and_merges_in_manifest_order(tmp_path: Path) -> None:
    checkpoint = CycleProjectionCheckpoint.open(tmp_path / "checkpoint", _identity())
    manifest = _manifest()
    first = _response(
        manifest.cycle_pair_keys[0],
        relation="compose_with",
        reason="first",
    )
    second = _response(
        manifest.cycle_pair_keys[1],
        relation="none",
        reason="second",
    )
    checkpoint.start_wave(manifest)
    checkpoint.record_response(1, second)

    with pytest.raises(CycleCheckpointError, match="missing response slots"):
        checkpoint.commit_wave()

    checkpoint.record_response(0, first)
    checkpoint.commit_wave()

    assert checkpoint.next_wave == 2
    assert checkpoint.cycle_review_count == 2
    assert checkpoint.pending_wave is None
    assert checkpoint.overlay[("skill:a", "skill:b")].relation == "compose_with"
    assert checkpoint.overlay[("skill:d", "skill:e")].relation == "none"
    reloaded = CycleProjectionCheckpoint.open(checkpoint.root, _identity())
    assert reloaded.overlay == checkpoint.overlay


@pytest.mark.parametrize("field", ["cycle_review_count", "overlay"])
def test_checkpoint_rejects_state_that_disagrees_with_committed_waves(
    tmp_path: Path,
    field: str,
) -> None:
    root = tmp_path / "checkpoint"
    checkpoint = CycleProjectionCheckpoint.open(root, _identity())
    manifest = _manifest()
    checkpoint.start_wave(manifest)
    for slot, pair_keys in enumerate(manifest.cycle_pair_keys):
        checkpoint.record_response(
            slot,
            _response(
                pair_keys,
                relation="compose_with",
                reason=f"slot {slot}",
            ),
        )
    checkpoint.commit_wave()

    state_path = root / "state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if field == "cycle_review_count":
        state[field] += 1
    else:
        state[field] = {}
    state_path.write_text(json.dumps(state) + "\n", encoding="utf-8")

    with pytest.raises(CycleCheckpointError, match="committed cycle waves"):
        CycleProjectionCheckpoint.open(root, _identity())


def test_checkpoint_rejects_identity_drift(tmp_path: Path) -> None:
    root = tmp_path / "checkpoint"
    CycleProjectionCheckpoint.open(root, _identity())

    with pytest.raises(CycleCheckpointError, match="identity"):
        CycleProjectionCheckpoint.open(root, _identity(base_digest=_digest("c")))


def test_checkpoint_rejects_symlinks_and_unexpected_artifacts(tmp_path: Path) -> None:
    target = tmp_path / "target"
    target.mkdir()
    symlink = tmp_path / "checkpoint-link"
    symlink.symlink_to(target, target_is_directory=True)

    with pytest.raises(CycleCheckpointError, match="non-symlink directory"):
        CycleProjectionCheckpoint.open(symlink, _identity())

    root = tmp_path / "checkpoint"
    CycleProjectionCheckpoint.open(root, _identity())
    (root / "unexpected.txt").write_text("unexpected", encoding="utf-8")
    with pytest.raises(CycleCheckpointError, match="unexpected checkpoint artifact"):
        CycleProjectionCheckpoint.open(root, _identity())


def test_checkpoint_rejects_malformed_state_and_response_json(tmp_path: Path) -> None:
    root = tmp_path / "checkpoint"
    checkpoint = CycleProjectionCheckpoint.open(root, _identity())
    manifest = _manifest()
    checkpoint.start_wave(manifest)
    response_path = root / "waves" / "00000001" / "responses" / "00000000.json"
    response_path.write_text("{", encoding="utf-8")

    with pytest.raises(CycleCheckpointError, match="response slot"):
        CycleProjectionCheckpoint.open(root, _identity())

    state_path = root / "state.json"
    state_path.write_text("[]\n", encoding="utf-8")
    with pytest.raises(CycleCheckpointError, match="state"):
        CycleProjectionCheckpoint.open(root, _identity())


def test_checkpoint_rejects_noncanonical_accounting(tmp_path: Path) -> None:
    root = tmp_path / "checkpoint"
    CycleProjectionCheckpoint.open(root, _identity())
    accounting_path = root / "accounting.json"
    accounting = json.loads(accounting_path.read_text(encoding="utf-8"))
    accounting["provider_attempt_count"] = -1
    accounting_path.write_text(json.dumps(accounting) + "\n", encoding="utf-8")

    with pytest.raises(CycleCheckpointError, match="accounting"):
        CycleProjectionCheckpoint.open(root, _identity())


def test_complete_checkpoint_cannot_start_another_wave(tmp_path: Path) -> None:
    checkpoint = CycleProjectionCheckpoint.open(tmp_path / "checkpoint", _identity())

    checkpoint.mark_complete()

    assert checkpoint.complete is True
    with pytest.raises(CycleCheckpointError, match="already complete"):
        checkpoint.start_wave(_manifest())


def test_accounting_and_scheduler_state_survive_reload(tmp_path: Path) -> None:
    root = tmp_path / "checkpoint"
    checkpoint = CycleProjectionCheckpoint.open(root, _identity())

    checkpoint.record_accounting(
        provider_attempt_count=7,
        estimated_prompt_tokens=12_345,
        transport_failure_count=2,
        elapsed_seconds=15.25,
    )

    manifest = _manifest()
    checkpoint.start_wave(manifest)
    for slot, pair_keys in enumerate(manifest.cycle_pair_keys):
        checkpoint.record_response(
            slot,
            _response(
                pair_keys,
                relation="compose_with",
                reason=f"slot {slot}",
            ),
        )
    checkpoint.commit_wave(next_concurrency_tier_index=1)

    reloaded = CycleProjectionCheckpoint.open(root, _identity())
    assert reloaded.provider_attempt_count == 7
    assert reloaded.estimated_prompt_tokens == 12_345
    assert reloaded.transport_failure_count == 2
    assert reloaded.elapsed_seconds == 15.25
    assert reloaded.concurrency_tier_index == 1

from __future__ import annotations

import json
from pathlib import Path

import pytest

from skillfabric_experiments.paths import ARTIFACTS_ROOT, CONFIG_ROOT
from skillfabric_experiments.skillsbench.models import StageUsage, TrialContext, TrialKey
from skillfabric_experiments.skillsbench.skillsvote_selection import (
    RecordedSkillsVoteMethod,
    load_skillsvote_selection,
)

TASK_DIGESTS = {
    "task-a": "sha256:" + "a" * 64,
    "task-b": "sha256:" + "b" * 64,
}
MODELS = (
    ("model-a", "medium", "run-a"),
    ("model-b", "high", "run-b"),
)


def _ids(prefix: str) -> list[str]:
    return [f"skill:{prefix}-{index:02d}-{index:016x}" for index in range(3)]


def _write_selection(path: Path, *, selected: list[str] | None = None) -> set[str]:
    candidates: set[str] = set()
    slots: list[dict[str, object]] = []
    for model, effort, run_id in MODELS:
        for task_id, digest in TASK_DIGESTS.items():
            for trial in (1, 2):
                chosen = selected or _ids(f"{model}-{task_id}-{trial}")
                candidates.update(chosen)
                slots.append(
                    {
                        "model": model,
                        "reasoning_effort": effort,
                        "source_run_id": run_id,
                        "task_id": task_id,
                        "trial": trial,
                        "task_digest": digest,
                        "selected_canonical_ids": chosen,
                        "route_usage": StageUsage(attempts=1, input_tokens=10).to_dict(),
                    }
                )
    payload = {
        "schema_version": 1,
        "method_id": "skillsvote",
        "selection_mode": "recorded",
        "sources": [
            {
                "model": model,
                "reasoning_effort": effort,
                "run_id": run_id,
                "condition_provenance": {"corpus_nodes_sha256": "sha256:" + "c" * 64},
            }
            for model, effort, run_id in MODELS
        ],
        "slots": slots,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return candidates


def test_loads_configured_models_tasks_and_trials(tmp_path: Path) -> None:
    path = tmp_path / "selection.json"
    candidates = _write_selection(path)

    selection = load_skillsvote_selection(
        path,
        expected_task_ids=tuple(TASK_DIGESTS),
        candidate_ids=candidates,
    )

    assert len(selection.sources) == 2
    assert len(selection.slots) == 8
    assert selection.metadata["selection"] == "recorded-skillsvote"


def test_manifest_matches_selection_file_and_routing_sources(tmp_path: Path) -> None:
    path = tmp_path / "selection.json"
    candidates = _write_selection(path)
    selection = load_skillsvote_selection(
        path, expected_task_ids=tuple(TASK_DIGESTS), candidate_ids=candidates
    )
    manifest = tmp_path / "run_manifest.json"
    selection.verify_metadata(selection.metadata, path=manifest)
    with pytest.raises(ValueError, match="selection_sha256"):
        selection.verify_metadata(
            {**selection.metadata, "selection_sha256": "wrong"}, path=manifest
        )

    sources = json.loads(path.read_text(encoding="utf-8"))["sources"]
    frozen = {"selection": "frozen-skillsvote", "selection_sha256": selection.sha256}
    with pytest.raises(ValueError, match="sources"):
        selection.verify_metadata(frozen, path=manifest)
    frozen["sources"] = sources
    selection.verify_metadata(frozen, path=manifest)
    sources[1]["condition_provenance"]["corpus_nodes_sha256"] = "sha256:" + "d" * 64
    with pytest.raises(ValueError, match=r"sources.*run_manifest\.json"):
        selection.verify_metadata(frozen, path=manifest)


def test_method_replays_selected_ids_and_route_usage(tmp_path: Path) -> None:
    path = tmp_path / "selection.json"
    candidates = _write_selection(path)
    selection = load_skillsvote_selection(
        path,
        expected_task_ids=tuple(TASK_DIGESTS),
        candidate_ids=candidates,
    )
    method = RecordedSkillsVoteMethod(selection)
    context = TrialContext(
        run_id="experiment",
        key=TrialKey("task-a", 1, "skillsvote"),
        task_digest=TASK_DIGESTS["task-a"],
        task_query="Complete task A.",
        model="model-a",
        reasoning_effort="medium",
        artifact_root=tmp_path / "run",
        graph_build_id=None,
    )

    prepared = method.prepare_trial(context)

    assert prepared.selected_canonical_ids == tuple(_ids("model-a-task-a-1"))
    assert prepared.route_usage.attempts == 1
    assert (context.artifact_root / "route" / "skillsvote_selection.json").is_file()


def test_rejects_selection_outside_candidate_corpus(tmp_path: Path) -> None:
    path = tmp_path / "selection.json"
    candidates = _write_selection(path)
    candidates.remove(next(iter(candidates)))

    with pytest.raises(ValueError, match="outside the candidate corpus"):
        load_skillsvote_selection(
            path,
            expected_task_ids=tuple(TASK_DIGESTS),
            candidate_ids=candidates,
        )


def test_rejects_incomplete_task_roster(tmp_path: Path) -> None:
    path = tmp_path / "selection.json"
    candidates = _write_selection(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["slots"] = [slot for slot in payload["slots"] if slot["task_id"] != "task-b"]
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="roster"):
        load_skillsvote_selection(
            path,
            expected_task_ids=tuple(TASK_DIGESTS),
            candidate_ids=candidates,
        )


@pytest.mark.skipif(
    not (ARTIFACTS_ROOT / "data/skillsbench/bench/registry.json").is_file(),
    reason="requires downloaded paper artifacts",
)
def test_current_selection_closes_against_current_corpus() -> None:
    from skillfabric_experiments.skillsbench.benchmark import (
        DEFAULT_RELEASE_ROOT,
        validate_benchmark_release,
    )
    from skillfabric_experiments.skillsbench.corpus import load_corpus_manifest, release_corpus

    benchmark = validate_benchmark_release(DEFAULT_RELEASE_ROOT)
    corpus = load_corpus_manifest(release_corpus(ARTIFACTS_ROOT))
    selection = load_skillsvote_selection(
        CONFIG_ROOT / "skillsbench/selections/skillsvote/selection.json",
        expected_task_ids=benchmark.task_ids,
        candidate_ids=corpus.nodes,
    )

    assert len(selection.sources) == 2
    assert len(selection.slots) == 522
    assert (
        len({item for slot in selection.slots.values() for item in slot.selected_canonical_ids})
        == 2025
    )

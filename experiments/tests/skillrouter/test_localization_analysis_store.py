from __future__ import annotations

import json
from pathlib import Path

import pytest
from skillfabric.router.models import RouterSkillCandidate

from skillfabric_experiments.skillrouter.localization_analysis import store as store_module
from skillfabric_experiments.skillrouter.localization_analysis.protocol import (
    LOCALIZATION_BUDGETS,
    condition_label,
)
from skillfabric_experiments.skillrouter.localization_analysis.ranking import (
    TaskLocalizationRanking,
    write_task_ranking,
)
from skillfabric_experiments.skillrouter.localization_analysis.store import (
    PreparedWikiArtifact,
    load_localization_store,
    publish_localization_store,
)
from skillfabric_experiments.skillrouter.models import BenchmarkTask


def _tasks() -> tuple[BenchmarkTask, ...]:
    return (
        BenchmarkTask(task_id="task-a", instruction_text="Route A."),
        BenchmarkTask(task_id="task-b", instruction_text="Route B."),
    )


def _ranking(task: BenchmarkTask, *, count: int = 10000) -> TaskLocalizationRanking:
    return TaskLocalizationRanking.create(
        task=task,
        graph_build_id="graph-build",
        graph_fingerprint="a" * 64,
        candidates=tuple(
            RouterSkillCandidate(
                skill_id=f"skill:item-{index:05d}",
                name=f"item-{index}",
                score=1.0 / (index + 1),
                is_seed=index < 100,
                retrieval_ranks={"bm25": index + 1} if index < 100 else {},
                graph_depth=0 if index < 100 else 1,
            )
            for index in range(count)
        ),
    )


def _wiki(root: Path, *, condition: str, task_id: str | None, count: int) -> PreparedWikiArtifact:
    wiki = root / "wikis" / condition / (task_id or "task_wiki")
    if task_id is not None:
        wiki /= "task_wiki"
    wiki.mkdir(parents=True)
    (wiki / "manifest.json").write_text(
        json.dumps({"condition": condition, "task_id": task_id, "count": count}),
        encoding="utf-8",
    )
    (wiki / "index.md").write_text("# Wiki\n", encoding="utf-8")
    return PreparedWikiArtifact.create(
        store_root=root,
        root=wiki,
        condition=condition,
        task_id=task_id,
        candidate_count=count,
    )


def _publish(root: Path, *, ranking_count: int = 10000):
    tasks = _tasks()
    rankings = {}
    finite = {}
    for task in tasks:
        ranking = _ranking(task, count=ranking_count)
        path = root / "rankings" / f"{task.task_id}.json"
        write_task_ranking(path, ranking)
        rankings[task.task_id] = ranking
    for budget in LOCALIZATION_BUDGETS:
        label = condition_label(budget)
        finite[label] = {
            task.task_id: _wiki(
                root,
                condition=label,
                task_id=task.task_id,
                count=min(budget, ranking_count),
            )
            for task in tasks
        }
    full = _wiki(root, condition="FULL", task_id=None, count=79141)
    return publish_localization_store(
        root,
        tasks=tasks,
        graph_build_id="graph-build",
        graph_fingerprint="a" * 64,
        rankings=rankings,
        finite_wikis=finite,
        full_pool_wiki=full,
    )


def test_relocated_store_keeps_both_digests_and_checks_the_protocol(tmp_path: Path) -> None:
    manifest = _publish(tmp_path, ranking_count=100)
    published = manifest.public_manifest()
    assert published["rankings"]["task-a"]["relative_path"] == "candidates/task-a.json"
    assert published["source_store_sha256"] == manifest.store_sha256
    assert published["store_sha256"] != manifest.store_sha256
    assert store_module.LocalizationStoreManifest.from_public(published) == manifest
    for key in ("protocol_sha256", "source_store_sha256", "store_sha256"):
        with pytest.raises(ValueError):
            store_module.LocalizationStoreManifest.from_public(dict(published, **{key: "b" * 64}))


def test_store_publication_is_complete_idempotent_and_resolvable(tmp_path: Path) -> None:
    manifest = _publish(tmp_path)
    store = load_localization_store(
        tmp_path,
        tasks=_tasks(),
        graph_build_id="graph-build",
        graph_fingerprint="a" * 64,
    )

    assert manifest == store.manifest
    assert (
        publish_localization_store(
            tmp_path,
            tasks=_tasks(),
            graph_build_id="graph-build",
            graph_fingerprint="a" * 64,
            rankings={task.task_id: _ranking(task) for task in _tasks()},
            finite_wikis={
                label: {task.task_id: store.resolve(task.task_id, budget) for task in _tasks()}
                for budget in LOCALIZATION_BUDGETS
                for label in (condition_label(budget),)
            },
            full_pool_wiki=store.resolve("task-a", 79141),
        )
        == manifest
    )
    assert store.resolve("task-a", 10).candidate_count == 10
    assert store.resolve("task-b", 79141).task_id is None


def test_store_records_realized_candidate_count_below_the_nominal_cap(tmp_path: Path) -> None:
    _publish(tmp_path, ranking_count=3200)
    store = load_localization_store(
        tmp_path,
        tasks=_tasks(),
        graph_build_id="graph-build",
        graph_fingerprint="a" * 64,
    )

    assert store.resolve("task-a", 10).candidate_count == 10
    assert store.resolve("task-a", 10000).candidate_count == 3200


def test_store_rejects_incomplete_roster_and_content_drift(tmp_path: Path) -> None:
    store = (
        load_localization_store(
            tmp_path,
            tasks=_tasks(),
            graph_build_id="graph-build",
            graph_fingerprint="a" * 64,
        )
        if (tmp_path / "manifest.json").exists()
        else None
    )
    assert store is None
    _publish(tmp_path)

    with pytest.raises(ValueError, match="task roster"):
        load_localization_store(
            tmp_path,
            tasks=_tasks()[:1],
            graph_build_id="graph-build",
            graph_fingerprint="a" * 64,
        )

    target = tmp_path / "wikis" / "K00010" / "task-a" / "task_wiki" / "index.md"
    target.write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="digest"):
        load_localization_store(
            tmp_path,
            tasks=_tasks(),
            graph_build_id="graph-build",
            graph_fingerprint="a" * 64,
        )


def test_runtime_store_load_trusts_the_prevalidated_wiki_digests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _publish(tmp_path)

    def unexpected_verify(
        _artifact: PreparedWikiArtifact,
        _store_root: str | Path,
    ) -> PreparedWikiArtifact:
        pytest.fail("runtime store loading must not rehash prepared Wiki trees")

    monkeypatch.setattr(PreparedWikiArtifact, "verify", unexpected_verify)
    store = load_localization_store(
        tmp_path,
        tasks=_tasks(),
        graph_build_id="graph-build",
        graph_fingerprint="a" * 64,
        verify_content=False,
    )

    artifact = store.resolve("task-a", 10)
    assert artifact.candidate_count == 10
    assert store.wiki_root(artifact).is_dir()


def test_store_rejects_symlinked_wiki_content(tmp_path: Path) -> None:
    root = tmp_path / "store"
    wiki = root / "wikis" / "K00010" / "task-a" / "task_wiki"
    wiki.mkdir(parents=True)
    outside = tmp_path / "outside.md"
    outside.write_text("outside", encoding="utf-8")
    (wiki / "manifest.json").write_text("{}", encoding="utf-8")
    (wiki / "leak.md").symlink_to(outside)

    with pytest.raises(ValueError, match="symlink"):
        PreparedWikiArtifact.create(
            store_root=root,
            root=wiki,
            condition="K00010",
            task_id="task-a",
            candidate_count=10,
        )


def test_store_rejects_an_embedded_explorer_prompt(tmp_path: Path) -> None:
    root = tmp_path / "store"
    wiki = root / "wikis" / "K00010" / "task-a" / "task_wiki"
    wiki.mkdir(parents=True)
    (wiki / "manifest.json").write_text("{}", encoding="utf-8")
    (wiki / "EXPLORER.md").write_text("Conflicting routing policy.", encoding="utf-8")

    with pytest.raises(ValueError, match="Explorer prompt"):
        PreparedWikiArtifact.create(
            store_root=root,
            root=wiki,
            condition="K00010",
            task_id="task-a",
            candidate_count=10,
        )


def test_preverified_artifact_reuses_existing_digests_without_rescanning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "store"
    wiki = root / "wikis" / "K00010" / "task-a" / "task_wiki"

    def unexpected_hash(_path: Path) -> str:
        pytest.fail("preverified artifact construction must not rescan Wiki content")

    monkeypatch.setattr(store_module, "file_sha256", unexpected_hash)
    monkeypatch.setattr(store_module, "tree_sha256", unexpected_hash)

    artifact = PreparedWikiArtifact.from_verified_digests(
        store_root=root,
        root=wiki,
        condition="K00010",
        task_id="task-a",
        candidate_count=10,
        manifest_sha256="1" * 64,
        tree_sha256="2" * 64,
    )

    assert artifact.relative_path == "wikis/K00010/task-a/task_wiki"
    assert artifact.manifest_sha256 == "1" * 64
    assert artifact.tree_sha256 == "2" * 64


def test_preverified_publication_skips_duplicate_content_verification(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tasks = _tasks()
    rankings = {}
    for task in tasks:
        ranking = _ranking(task, count=100)
        write_task_ranking(tmp_path / "rankings" / f"{task.task_id}.json", ranking)
        rankings[task.task_id] = ranking
    finite = {
        condition_label(budget): {
            task.task_id: _wiki(
                tmp_path,
                condition=condition_label(budget),
                task_id=task.task_id,
                count=min(budget, 100),
            )
            for task in tasks
        }
        for budget in LOCALIZATION_BUDGETS
    }
    full = _wiki(tmp_path, condition="FULL", task_id=None, count=79141)

    def unexpected_verify(
        _artifact: PreparedWikiArtifact,
        _store_root: str | Path,
    ) -> PreparedWikiArtifact:
        pytest.fail("preverified publication must not rehash Wiki content")

    monkeypatch.setattr(PreparedWikiArtifact, "verify", unexpected_verify)

    manifest = publish_localization_store(
        tmp_path,
        tasks=tasks,
        graph_build_id="graph-build",
        graph_fingerprint="a" * 64,
        rankings=rankings,
        finite_wikis=finite,
        full_pool_wiki=full,
        preverified_artifacts=True,
    )

    assert manifest.task_ids == ("task-a", "task-b")

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from skillfabric_experiments.skillrouter.localization_analysis.fabric import PreparedWikiFabric
from skillfabric_experiments.skillrouter.localization_analysis.method import (
    LocalizationAnalysisMethod,
)
from skillfabric_experiments.skillrouter.localization_analysis.protocol import (
    LocalizationAnalysisProtocol,
    analysis_run_config,
)
from skillfabric_experiments.skillrouter.models import BenchmarkTask, RouteRequest


def _task() -> BenchmarkTask:
    return BenchmarkTask(task_id="task-a", instruction_text="Route this task.")


_PROTOCOL = LocalizationAnalysisProtocol(
    protocol_id="localization-exploration-v3",
    selection_budget=10,
    retrieval_anchor_limit=100,
    max_depth=2,
    reasoning_effort="medium",
    localization_budgets=(10, 100, 500),
    full_pool_size=500,
    routing_models=("current-model",),
    repetitions=(4,),
    scored_task_count=1,
)


class _Store:
    def __init__(self, *, localization_budget: int = 10) -> None:
        condition = f"K{localization_budget:05d}"
        self.manifest = SimpleNamespace(
            store_sha256="b" * 64,
            graph_build_id="graph-current",
            graph_fingerprint="a" * 64,
            protocol_id="localization-exploration-v3",
        )
        self.artifact = SimpleNamespace(
            condition=condition,
            task_id="task-a",
            candidate_count=min(localization_budget, 75),
            relative_path=f"wikis/{condition}/task-a/task_wiki",
        )

    def resolve(self, task_id: str, _localization_budget: int):
        assert task_id == "task-a"
        return self.artifact


def _config(
    tmp_path: Path,
    *,
    model: str = "current-model",
    repetition: int = 4,
    localization_budget: int = 10,
):
    return analysis_run_config(
        model=model,
        localization_budget=localization_budget,
        repetition=repetition,
        graph_workspace=tmp_path / "graph",
        env_file=tmp_path / ".env",
        runs_root=tmp_path / "runs",
        protocol=_PROTOCOL,
    )


def test_analysis_method_accepts_configurable_model_and_repetition(tmp_path: Path) -> None:
    config = _config(tmp_path)
    store = _Store()

    method = LocalizationAnalysisMethod(
        config,
        store=store,
        tasks=(_task(),),
        source=SimpleNamespace(build_id="graph-current"),
        protocol=_PROTOCOL,
        backend_factory=lambda **_kwargs: object(),
    )

    metadata = method.metadata()
    assert metadata.model == "current-model"
    assert metadata.details["localization_condition"] == "K00010"
    assert metadata.details["localization_budget"] == 10
    assert metadata.details["localization_store_sha256"] == "b" * 64
    assert config.run_id == "run-04"


def test_default_factory_binds_the_prepared_store(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path, localization_budget=100)
    store = _Store(localization_budget=100)
    seen: dict[str, object] = {}

    def prepared_fabric(**kwargs):
        seen.update(kwargs)
        return SimpleNamespace(localization_budget=kwargs["localization_budget"])

    monkeypatch.setattr(
        "skillfabric_experiments.skillrouter.localization_analysis.method.PreparedWikiFabric",
        prepared_fabric,
    )
    method = LocalizationAnalysisMethod(
        config,
        store=store,
        tasks=(_task(),),
        source=SimpleNamespace(build_id="graph-current"),
        protocol=_PROTOCOL,
        backend_factory=lambda **_kwargs: object(),
    )

    fabric = method.fabric_factory(
        workspace=config.graph_workspace,
        env_file=config.env_file,
    )

    assert fabric.localization_budget == 100
    assert seen["store"] is store
    assert seen["tasks"] == (_task(),)
    assert seen["protocol"] == _PROTOCOL


def test_method_uses_prepared_wiki_without_live_retrieval(tmp_path: Path) -> None:
    config = _config(tmp_path)
    store = _Store()

    class WikiRequested(Exception):
        pass

    def wiki_root(artifact):
        assert artifact is store.artifact
        raise WikiRequested

    store.wiki_root = wiki_root
    method = LocalizationAnalysisMethod(
        config,
        store=store,
        tasks=(_task(),),
        source=SimpleNamespace(build_id="graph-current"),
        protocol=_PROTOCOL,
        backend_factory=lambda **_kwargs: object(),
        fabric_factory=lambda **kwargs: PreparedWikiFabric(
            **kwargs,
            store=store,
            tasks=(_task(),),
            localization_budget=10,
            protocol=_PROTOCOL,
            bundle_resolver=lambda *_: None,
        ),
    )
    with pytest.raises(WikiRequested):
        method.route(RouteRequest(config.run_id, "trace", _task(), config.budget), tmp_path / "out")


def test_analysis_method_rejects_graph_store_mismatch(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="graph build"):
        LocalizationAnalysisMethod(
            _config(tmp_path),
            store=_Store(),
            tasks=(_task(),),
            source=SimpleNamespace(build_id="different-graph"),
            protocol=_PROTOCOL,
        )

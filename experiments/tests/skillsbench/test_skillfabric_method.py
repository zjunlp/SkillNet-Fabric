from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from skillfabric.runtime import llm as product_llm

import skillfabric_experiments.skillsbench.skillfabric_method as skillfabric_method_module
from skillfabric_experiments.skillsbench.models import StageUsage, TrialContext, TrialKey
from skillfabric_experiments.skillsbench.skillfabric_method import (
    ExplorerOutcome,
    MeteredEmbeddingProvider,
    PreparationStageError,
    SkillFabricMethod,
    TelemetryIncompleteError,
    _load_usage,
)


class FakeRoute:
    selected_skill_ids = (
        "skill:first-1111111111111111",
        "skill:second-2222222222222222",
    )

    def to_dict(self):
        return {"selected_skills": list(self.selected_skill_ids)}


class FakeFabric:
    def __init__(self) -> None:
        self.calls = []

    def plan(self, query: str, **kwargs):
        self.calls.append((query, kwargs))
        package_root = Path(kwargs["package_root"])
        package_root.mkdir(parents=True)
        prompt = "<original_task>\nRoute only this body.\n</original_task>\n\n<execution_plan>Do it.</execution_plan>\n"
        prompt_path = package_root / "execution_prompt.md"
        prompt_path.write_text(prompt, encoding="utf-8")
        usage_path = Path(kwargs["usage_log_path"])
        usage_path.parent.mkdir(parents=True, exist_ok=True)
        usage_path.write_text(
            json.dumps(_usage_record()) + "\n",
            encoding="utf-8",
        )
        return SimpleNamespace(root=package_root, prompt_path=prompt_path)


def _usage_record(**overrides):
    record = {
        "timestamp": "2027-01-01T00:00:00+00:00",
        "call_id": "call_test",
        "operation": "planner.execution_prompt",
        "model": "openai/responses/gpt-5.4-mini",
        "prompt_tokens": 30,
        "completion_tokens": 5,
        "total_tokens": 35,
        "cached_prompt_tokens": 0,
        "cache_write_prompt_tokens": 0,
        "billable_prompt_tokens": 30,
        "cost_usd": None,
        "estimated": False,
        "pricing_known": False,
        "pricing_source": "unknown",
        "duration_ms": 10,
        "status": "completed",
        "error": None,
        "metadata": {"selected_skill_count": 2},
    }
    record.update(overrides)
    return record


def _context(tmp_path: Path) -> TrialContext:
    (tmp_path / "runtime.env").write_text(
        "MODEL=openai/responses/gpt-5.4-mini\nSKILLFABRIC_LLM_REASONING_EFFORT=medium\n",
        encoding="utf-8",
    )
    return TrialContext(
        run_id="formal-gpt54",
        key=TrialKey("task-a", 1, "skillfabric"),
        task_digest="sha256:" + "1" * 64,
        task_query="Route only this body.",
        model="gpt-5.4-mini",
        reasoning_effort="medium",
        artifact_root=tmp_path / "trial-01" / "task-a",
        graph_build_id="build-a",
    )


def _embedding_provider(*, requester=None) -> MeteredEmbeddingProvider:
    return MeteredEmbeddingProvider(
        model_id="openai/text-embedding-test",
        dimension=2,
        api_key="secret",
        api_base="https://company.example/v1",
        timeout=12.0,
        max_text_chars=100,
        requester=requester
        or (
            lambda **_kwargs: {
                "data": [{"index": 0, "embedding": [0.25, 0.75]}],
                "usage": {"prompt_tokens": 7, "total_tokens": 7},
            }
        ),
    )


def test_default_product_method_requires_validated_graph_embedding_identity(
    tmp_path: Path,
) -> None:
    _context(tmp_path)

    with pytest.raises(ValueError, match="validated graph embedding identity"):
        SkillFabricMethod(
            graph_workspace=tmp_path / "graph",
            env_file=tmp_path / "runtime.env",
            explorer=object(),
            embedding_provider=_embedding_provider(),
        )


@pytest.mark.parametrize(
    ("expected_model_id", "expected_dimension"),
    [
        ("openai/other-embedding", 2),
        ("openai/text-embedding-test", 3),
    ],
)
def test_embedding_identity_mismatch_is_rejected_before_any_request(
    tmp_path: Path,
    expected_model_id: str,
    expected_dimension: int,
) -> None:
    _context(tmp_path)
    requester_calls = 0

    def requester(**_kwargs):
        nonlocal requester_calls
        requester_calls += 1
        return {
            "data": [{"index": 0, "embedding": [0.25, 0.75]}],
            "usage": {"prompt_tokens": 7, "total_tokens": 7},
        }

    with pytest.raises(ValueError, match=r"embedding (model_id|dimension)"):
        SkillFabricMethod(
            graph_workspace=tmp_path / "graph",
            env_file=tmp_path / "runtime.env",
            explorer=object(),
            build_bundle=lambda _config, **_kwargs: object(),
            embedding_provider=_embedding_provider(requester=requester),
            expected_embedding_model_id=expected_model_id,
            expected_embedding_dimension=expected_dimension,
        )

    assert requester_calls == 0


def test_prepare_trial_composes_public_product_stages_with_fixed_limits(tmp_path: Path) -> None:
    context = _context(tmp_path)
    (tmp_path / "runtime.env").write_text(
        "MODEL=openai/responses/gpt-5.6-terra\nSKILLFABRIC_LLM_REASONING_EFFORT=xhigh\n",
        encoding="utf-8",
    )
    fabric = FakeFabric()
    calls = {}
    package = object()
    bundle = object()
    embedding_provider = MeteredEmbeddingProvider(
        model_id="openai/text-embedding-test",
        dimension=2,
        api_key="secret",
        api_base="https://company.example/v1",
        timeout=12.0,
        max_text_chars=100,
        requester=lambda **_kwargs: {
            "data": [{"index": 0, "embedding": [0.25, 0.75]}],
            "usage": {"prompt_tokens": 7, "total_tokens": 7},
        },
    )

    def build_bundle(config, *, embedding_provider=None):
        calls["bundle_config"] = config
        assert isinstance(embedding_provider, MeteredEmbeddingProvider)
        assert embedding_provider.embed_query(config.query) == [0.25, 0.75]
        return bundle

    def materialize(workspace, passed_bundle, *, trace_dir):
        assert Path(workspace) == tmp_path / "graph"
        assert passed_bundle is bundle
        root = trace_dir / "task_wiki"
        root.mkdir(parents=True)
        calls["task_wiki"] = root
        return SimpleNamespace(root=root)

    class Explorer:
        def explore(self, *, query, task_wiki_root, trace_dir):
            assert query == "Route only this body."
            assert task_wiki_root == calls["task_wiki"]
            assert trace_dir == context.artifact_root / "route"
            return ExplorerOutcome(
                package=package,
                usage=StageUsage(input_tokens=11, output_tokens=3, attempts=1),
                artifact_paths=("route/codex/events.jsonl",),
            )

    def validate(passed_package, task_wiki_root, *, max_selected_skills):
        assert passed_package is package
        assert task_wiki_root == calls["task_wiki"]
        assert max_selected_skills == 10
        return SimpleNamespace(valid=True, errors=())

    def convert(passed_package, passed_bundle):
        assert passed_package is package
        assert passed_bundle is bundle
        return FakeRoute()

    method = SkillFabricMethod(
        graph_workspace=tmp_path / "graph",
        env_file=tmp_path / "runtime.env",
        planner_api_key="skillsbench-key",
        planner_api_base="https://skillsbench.example/v1",
        fabric=fabric,
        explorer=Explorer(),
        build_bundle=build_bundle,
        materialize_task_wiki=materialize,
        validate_skill_package=validate,
        route_from_skill_package=convert,
        embedding_provider=embedding_provider,
        expected_embedding_model_id="openai/text-embedding-test",
        expected_embedding_dimension=2,
    )

    prepared = method.prepare_trial(context)

    config = calls["bundle_config"]
    assert config.query == context.task_query
    assert config.seed_limit == 100
    assert config.expanded_limit == 1000
    assert config.max_depth == 2
    assert config.workspace == tmp_path / "graph"
    assert prepared.selected_canonical_ids == FakeRoute.selected_skill_ids
    assert prepared.route_usage.input_tokens == 18
    assert prepared.route_usage.attempts == 2
    assert prepared.planner_usage.input_tokens == 30
    assert prepared.method_prompt.startswith("<original_task>")
    assert (context.artifact_root / "route" / "route.json").is_file()
    assert fabric.calls[0][0] == context.task_query
    planner_options = fabric.calls[0][1]
    assert planner_options["planner_max_attempts"] == 2
    assert planner_options["planner_retry_delay_seconds"] == 0
    assert planner_options["llm_timeout_seconds"] == 0.0
    assert planner_options["llm_model"] == f"openai/responses/{context.model}"
    assert planner_options["llm_reasoning_effort"] == context.reasoning_effort
    assert planner_options["llm_api_key"] == "skillsbench-key"
    assert planner_options["llm_api_base"] == "https://skillsbench.example/v1"
    assert planner_options["package_root"] == context.artifact_root / "execution_package"
    assert set(prepared.artifact_paths) >= {
        "route/route.json",
        "route/codex/events.jsonl",
        "execution_package/execution_prompt.md",
    }


def test_default_fabric_plans_into_trial_without_mutating_ready_graph(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    context = _context(tmp_path)
    graph_workspace = tmp_path / "graph"
    graph_artifacts = {
        "status.json": b'{"state":"ready","stage":"complete","build_id":"build-a"}\n',
        "graph/graph.json": b"{}\n",
        "graph/registry.jsonl": b"{}\n",
        "graph/contracts.jsonl": b"{}\n",
        "reports/build_summary.json": b"{}\n",
    }
    for relative_path, content in graph_artifacts.items():
        path = graph_workspace / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)

    def graph_snapshot() -> dict[str, tuple[str, bytes | None]]:
        return {
            path.relative_to(graph_workspace).as_posix(): (
                "directory" if path.is_dir() else "file",
                None if path.is_dir() else path.read_bytes(),
            )
            for path in graph_workspace.rglob("*")
        }

    before = graph_snapshot()
    observed: dict[str, Path] = {}

    def fake_plan_execution_package(workspace, _route, **kwargs):
        observed["root"] = workspace.root
        observed["graph_dir"] = workspace.graph_dir
        observed["runs_dir"] = workspace.runs_dir
        workspace.ensure()
        package_root = Path(kwargs["package_root"])
        package_root.mkdir(parents=True, exist_ok=False)
        prompt_path = package_root / "execution_prompt.md"
        prompt_path.write_text(
            "<original_task>task</original_task>\n<execution_plan>plan</execution_plan>\n",
            encoding="utf-8",
        )
        usage_path = Path(kwargs["usage_log_path"])
        usage_path.parent.mkdir(parents=True, exist_ok=True)
        usage_path.write_text(json.dumps(_usage_record()) + "\n", encoding="utf-8")
        return SimpleNamespace(root=package_root, prompt_path=prompt_path)

    monkeypatch.setattr(
        "skillfabric_experiments.skillsbench.skillfabric_method.plan_execution_package",
        fake_plan_execution_package,
    )

    def materialize(_workspace, _bundle, *, trace_dir):
        root = trace_dir / "task_wiki"
        root.mkdir(parents=True)
        return SimpleNamespace(root=root)

    method = SkillFabricMethod(
        graph_workspace=graph_workspace,
        env_file=tmp_path / "runtime.env",
        explorer=SimpleNamespace(
            explore=lambda **_kwargs: ExplorerOutcome(
                package=object(),
                usage=StageUsage(input_tokens=1, output_tokens=1, attempts=1),
            )
        ),
        build_bundle=lambda _config, **_kwargs: object(),
        materialize_task_wiki=materialize,
        validate_skill_package=lambda *_args, **_kwargs: SimpleNamespace(
            valid=True,
            errors=(),
        ),
        route_from_skill_package=lambda *_args: FakeRoute(),
        embedding_provider=SimpleNamespace(usage=StageUsage()),
    )

    prepared = method.prepare_trial(context)

    assert prepared.method_prompt.startswith("<original_task>")
    assert observed == {
        "root": graph_workspace,
        "graph_dir": graph_workspace / "graph",
        "runs_dir": context.artifact_root,
    }
    assert graph_snapshot() == before
    assert not (graph_workspace / "runs").exists()
    assert (context.artifact_root / "execution_package" / "execution_prompt.md").is_file()


@pytest.mark.parametrize("graph_inside_trial", [False, True])
def test_trial_planner_workspace_requires_disjoint_graph_and_trial_roots(
    tmp_path: Path,
    graph_inside_trial: bool,
) -> None:
    if graph_inside_trial:
        trial_root = tmp_path / "trial"
        graph_root = trial_root / "graph"
    else:
        graph_root = tmp_path / "graph"
        trial_root = graph_root / "trial"

    with pytest.raises(ValueError, match="must be disjoint"):
        skillfabric_method_module._TrialPlannerWorkspace(graph_root, trial_root)


def test_metered_query_embedding_requires_provider_usage_and_disables_hidden_retries() -> None:
    calls = []

    def requester(**kwargs):
        calls.append(kwargs)
        return {
            "data": [{"index": 0, "embedding": [0.25, 0.75]}],
            "usage": {"prompt_tokens": 7, "total_tokens": 7},
        }

    provider = MeteredEmbeddingProvider(
        model_id="openai/text-embedding-test",
        dimension=2,
        api_key="secret",
        api_base="https://company.example/v1",
        timeout=12.0,
        max_text_chars=100,
        requester=requester,
    )

    assert provider.embed_query("route this task") == [0.25, 0.75]
    assert provider.usage == StageUsage(input_tokens=7, attempts=1)
    assert calls[0]["max_retries"] == 0
    assert calls[0]["input"] == ["route this task"]


def test_metered_embedding_counts_request_attempt_before_requester_failure() -> None:
    def request_failure(**_kwargs):
        raise RuntimeError("embedding unavailable")

    provider = _embedding_provider(requester=request_failure)

    with pytest.raises(TelemetryIncompleteError):
        provider.embed_query("route this task")

    assert provider.request_attempts == 1
    assert provider.usage == StageUsage()


def test_metered_query_embedding_fails_closed_without_provider_usage() -> None:
    provider = MeteredEmbeddingProvider(
        model_id="openai/text-embedding-test",
        dimension=2,
        api_key="secret",
        api_base="https://company.example/v1",
        timeout=12.0,
        max_text_chars=100,
        requester=lambda **_kwargs: {
            "data": [{"index": 0, "embedding": [0.25, 0.75]}],
        },
    )

    with pytest.raises(ValueError, match="embedding token telemetry"):
        provider.embed_query("route this task")


@pytest.mark.parametrize("normalization_target", ["response", "usage"])
def test_embedding_normalization_exception_is_telemetry_incomplete(
    normalization_target: str,
) -> None:
    class BrokenResponse:
        def model_dump(self):
            raise RuntimeError("response normalization failed")

    class BrokenUsage:
        def dict(self):
            raise RuntimeError("usage normalization failed")

    response = (
        BrokenResponse()
        if normalization_target == "response"
        else {
            "data": [{"index": 0, "embedding": [0.25, 0.75]}],
            "usage": BrokenUsage(),
        }
    )
    provider = _embedding_provider(requester=lambda **_kwargs: response)

    with pytest.raises(TelemetryIncompleteError) as raised:
        provider.embed_query("route this task")

    assert isinstance(raised.value.__cause__, RuntimeError)
    assert "normalization failed" in str(raised.value.__cause__)
    assert provider.usage == StageUsage()


def test_embedding_vector_failure_after_usage_remains_auditable() -> None:
    provider = _embedding_provider(
        requester=lambda **_kwargs: {
            "data": [{"index": 0, "embedding": [0.25]}],
            "usage": {"prompt_tokens": 7, "total_tokens": 7},
        }
    )

    with pytest.raises(ValueError, match="dimension") as raised:
        provider.embed_query("route this task")

    assert not isinstance(raised.value, TelemetryIncompleteError)
    assert provider.usage == StageUsage(input_tokens=7, attempts=1)


def test_materialize_failure_preserves_completed_embedding_usage(tmp_path: Path) -> None:
    context = _context(tmp_path)
    embedding_provider = _embedding_provider()

    def build_bundle(config, *, embedding_provider):
        embedding_provider.embed_query(config.query)
        return object()

    def materialize_failure(*_args, **_kwargs):
        raise RuntimeError("query wiki unavailable")

    method = SkillFabricMethod(
        graph_workspace=tmp_path / "graph",
        env_file=tmp_path / "runtime.env",
        fabric=FakeFabric(),
        explorer=object(),
        build_bundle=build_bundle,
        materialize_task_wiki=materialize_failure,
        embedding_provider=embedding_provider,
    )

    with pytest.raises(PreparationStageError) as raised:
        method.prepare_trial(context)

    assert raised.value.stage == "route"
    assert raised.value.telemetry_complete is True
    assert raised.value.route_usage == StageUsage(input_tokens=7, attempts=1)


def test_explorer_failure_usage_is_merged_with_embedding_usage(tmp_path: Path) -> None:
    context = _context(tmp_path)
    embedding_provider = _embedding_provider()

    def build_bundle(config, *, embedding_provider):
        embedding_provider.embed_query(config.query)
        return object()

    def materialize(_workspace, _bundle, *, trace_dir):
        root = trace_dir / "task_wiki"
        root.mkdir(parents=True)
        return SimpleNamespace(root=root)

    class ExplorerFailure(RuntimeError):
        def __init__(self) -> None:
            super().__init__("exploration failed")
            self.usage = StageUsage(input_tokens=11, output_tokens=3, attempts=2)

    class Explorer:
        def explore(self, **_kwargs):
            raise ExplorerFailure

    method = SkillFabricMethod(
        graph_workspace=tmp_path / "graph",
        env_file=tmp_path / "runtime.env",
        fabric=FakeFabric(),
        explorer=Explorer(),
        build_bundle=build_bundle,
        materialize_task_wiki=materialize,
        embedding_provider=embedding_provider,
    )

    with pytest.raises(PreparationStageError) as raised:
        method.prepare_trial(context)

    assert raised.value.stage == "route"
    assert raised.value.telemetry_complete is True
    assert raised.value.route_usage == StageUsage(
        input_tokens=18,
        output_tokens=3,
        attempts=3,
    )


def test_non_object_embedding_response_marks_route_telemetry_incomplete(tmp_path: Path) -> None:
    context = _context(tmp_path)
    embedding_provider = _embedding_provider(requester=lambda **_kwargs: ["not-an-object"])

    def build_bundle(config, *, embedding_provider):
        embedding_provider.embed_query(config.query)
        return object()

    method = SkillFabricMethod(
        graph_workspace=tmp_path / "graph",
        env_file=tmp_path / "runtime.env",
        fabric=FakeFabric(),
        explorer=object(),
        build_bundle=build_bundle,
        embedding_provider=embedding_provider,
    )

    with pytest.raises(PreparationStageError) as raised:
        method.prepare_trial(context)

    assert raised.value.stage == "route"
    assert raised.value.telemetry_complete is False
    assert raised.value.route_usage.cost_usd is None
    assert isinstance(raised.value.__cause__, TelemetryIncompleteError)


def test_invalid_explorer_outcome_preserves_original_route_failure(tmp_path: Path) -> None:
    context = _context(tmp_path)

    def materialize(_workspace, _bundle, *, trace_dir):
        root = trace_dir / "task_wiki"
        root.mkdir(parents=True)
        return SimpleNamespace(root=root)

    method = SkillFabricMethod(
        graph_workspace=tmp_path / "graph",
        env_file=tmp_path / "runtime.env",
        fabric=FakeFabric(),
        explorer=SimpleNamespace(explore=lambda **_kwargs: object()),
        build_bundle=lambda _config, **_kwargs: object(),
        materialize_task_wiki=materialize,
        embedding_provider=SimpleNamespace(usage=None),
    )

    with pytest.raises(PreparationStageError) as raised:
        method.prepare_trial(context)

    assert raised.value.stage == "route"
    assert "explorer must return ExplorerOutcome" in str(raised.value)
    assert isinstance(raised.value.__cause__, TypeError)
    assert raised.value.route_usage == StageUsage()


def test_downstream_failure_does_not_duplicate_completed_explorer_usage(
    tmp_path: Path,
) -> None:
    context = _context(tmp_path)
    embedding_provider = _embedding_provider()

    def build_bundle(config, *, embedding_provider):
        embedding_provider.embed_query(config.query)
        return object()

    def materialize(_workspace, _bundle, *, trace_dir):
        root = trace_dir / "task_wiki"
        root.mkdir(parents=True)
        return SimpleNamespace(root=root)

    class ValidationFailure(RuntimeError):
        def __init__(self) -> None:
            super().__init__("validation failed")
            self.usage = StageUsage(input_tokens=50, attempts=4)

    def validate_failure(*_args, **_kwargs):
        raise ValidationFailure

    method = SkillFabricMethod(
        graph_workspace=tmp_path / "graph",
        env_file=tmp_path / "runtime.env",
        fabric=FakeFabric(),
        explorer=SimpleNamespace(
            explore=lambda **_kwargs: ExplorerOutcome(
                package=object(),
                usage=StageUsage(input_tokens=11, output_tokens=3, attempts=2),
            )
        ),
        build_bundle=build_bundle,
        materialize_task_wiki=materialize,
        validate_skill_package=validate_failure,
        embedding_provider=embedding_provider,
    )

    with pytest.raises(PreparationStageError) as raised:
        method.prepare_trial(context)

    assert raised.value.route_usage == StageUsage(
        input_tokens=18,
        output_tokens=3,
        attempts=3,
    )


def test_wrong_embedding_usage_type_marks_route_telemetry_incomplete(tmp_path: Path) -> None:
    context = _context(tmp_path)
    outcome_usage = StageUsage(input_tokens=11, output_tokens=3, attempts=1)

    def materialize(_workspace, _bundle, *, trace_dir):
        root = trace_dir / "task_wiki"
        root.mkdir(parents=True)
        return SimpleNamespace(root=root)

    method = SkillFabricMethod(
        graph_workspace=tmp_path / "graph",
        env_file=tmp_path / "runtime.env",
        fabric=FakeFabric(),
        explorer=SimpleNamespace(
            explore=lambda **_kwargs: ExplorerOutcome(
                package=object(),
                usage=outcome_usage,
            )
        ),
        build_bundle=lambda _config, **_kwargs: object(),
        materialize_task_wiki=materialize,
        embedding_provider=SimpleNamespace(usage={"attempts": 1}),
    )

    with pytest.raises(PreparationStageError) as raised:
        method.prepare_trial(context)

    assert raised.value.telemetry_complete is False
    assert isinstance(raised.value.__cause__, TelemetryIncompleteError)
    assert raised.value.route_usage == outcome_usage


@pytest.mark.parametrize("attempts", [0, 2])
def test_formal_route_requires_exactly_one_embedding_attempt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    attempts: int,
) -> None:
    context = _context(tmp_path)
    embedding_usage = StageUsage(input_tokens=7 * attempts, attempts=attempts)
    outcome_usage = StageUsage(input_tokens=11, output_tokens=3, attempts=1)

    def build_bundle(_config, **_kwargs):
        return object()

    monkeypatch.setattr(
        "skillfabric_experiments.skillsbench.skillfabric_method.build_router_bundle",
        build_bundle,
    )

    def materialize(_workspace, _bundle, *, trace_dir):
        root = trace_dir / "task_wiki"
        root.mkdir(parents=True)
        return SimpleNamespace(root=root)

    method = SkillFabricMethod(
        graph_workspace=tmp_path / "graph",
        env_file=tmp_path / "runtime.env",
        fabric=FakeFabric(),
        explorer=SimpleNamespace(
            explore=lambda **_kwargs: ExplorerOutcome(
                package=object(),
                usage=outcome_usage,
            )
        ),
        build_bundle=build_bundle,
        materialize_task_wiki=materialize,
        validate_skill_package=lambda *_args, **_kwargs: SimpleNamespace(
            valid=True,
            errors=(),
        ),
        route_from_skill_package=lambda *_args: FakeRoute(),
        embedding_provider=SimpleNamespace(usage=embedding_usage),
    )

    with pytest.raises(PreparationStageError) as raised:
        method.prepare_trial(context)

    assert raised.value.telemetry_complete is False
    assert isinstance(raised.value.__cause__, TelemetryIncompleteError)
    assert raised.value.route_usage == StageUsage(
        input_tokens=embedding_usage.input_tokens + outcome_usage.input_tokens,
        output_tokens=outcome_usage.output_tokens,
        attempts=attempts + outcome_usage.attempts,
    )


@pytest.mark.parametrize("attempts", [0, 2])
def test_formal_materialize_failure_audits_embedding_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    attempts: int,
) -> None:
    context = _context(tmp_path)
    embedding_usage = StageUsage(input_tokens=7 * attempts, attempts=attempts)

    def build_bundle(_config, **_kwargs):
        return object()

    monkeypatch.setattr(
        "skillfabric_experiments.skillsbench.skillfabric_method.build_router_bundle",
        build_bundle,
    )

    def materialize_failure(*_args, **_kwargs):
        raise RuntimeError("query wiki unavailable")

    method = SkillFabricMethod(
        graph_workspace=tmp_path / "graph",
        env_file=tmp_path / "runtime.env",
        fabric=FakeFabric(),
        explorer=object(),
        build_bundle=build_bundle,
        materialize_task_wiki=materialize_failure,
        embedding_provider=SimpleNamespace(
            usage=embedding_usage,
            request_attempts=attempts,
        ),
    )

    with pytest.raises(PreparationStageError) as raised:
        method.prepare_trial(context)

    assert raised.value.telemetry_complete is False
    assert isinstance(raised.value.__cause__, RuntimeError)
    assert raised.value.route_usage == embedding_usage


@pytest.mark.parametrize("request_attempts", [2, "1", None])
def test_formal_materialize_failure_requires_matching_request_counter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request_attempts: object,
) -> None:
    context = _context(tmp_path)
    embedding_usage = StageUsage(input_tokens=7, attempts=1)

    def build_bundle(_config, **_kwargs):
        return object()

    monkeypatch.setattr(
        "skillfabric_experiments.skillsbench.skillfabric_method.build_router_bundle",
        build_bundle,
    )

    def materialize_failure(*_args, **_kwargs):
        raise RuntimeError("query wiki unavailable")

    embedding_provider = SimpleNamespace(usage=embedding_usage)
    if request_attempts is not None:
        embedding_provider.request_attempts = request_attempts
    method = SkillFabricMethod(
        graph_workspace=tmp_path / "graph",
        env_file=tmp_path / "runtime.env",
        fabric=FakeFabric(),
        explorer=object(),
        build_bundle=build_bundle,
        materialize_task_wiki=materialize_failure,
        embedding_provider=embedding_provider,
    )

    with pytest.raises(PreparationStageError) as raised:
        method.prepare_trial(context)

    assert raised.value.telemetry_complete is False
    assert isinstance(raised.value.__cause__, RuntimeError)
    assert raised.value.route_usage == embedding_usage


def test_formal_route_rejects_request_counter_mismatch_after_outcome(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = _context(tmp_path)
    embedding_usage = StageUsage(input_tokens=7, attempts=1)
    outcome_usage = StageUsage(input_tokens=11, output_tokens=3, attempts=1)

    def build_bundle(_config, **_kwargs):
        return object()

    monkeypatch.setattr(
        "skillfabric_experiments.skillsbench.skillfabric_method.build_router_bundle",
        build_bundle,
    )

    def materialize(_workspace, _bundle, *, trace_dir):
        root = trace_dir / "task_wiki"
        root.mkdir(parents=True)
        return SimpleNamespace(root=root)

    method = SkillFabricMethod(
        graph_workspace=tmp_path / "graph",
        env_file=tmp_path / "runtime.env",
        fabric=FakeFabric(),
        explorer=SimpleNamespace(
            explore=lambda **_kwargs: ExplorerOutcome(
                package=object(),
                usage=outcome_usage,
            )
        ),
        build_bundle=build_bundle,
        materialize_task_wiki=materialize,
        validate_skill_package=lambda *_args, **_kwargs: SimpleNamespace(
            valid=True,
            errors=(),
        ),
        route_from_skill_package=lambda *_args: FakeRoute(),
        embedding_provider=SimpleNamespace(
            usage=embedding_usage,
            request_attempts=2,
        ),
    )

    with pytest.raises(PreparationStageError) as raised:
        method.prepare_trial(context)

    assert raised.value.telemetry_complete is False
    assert isinstance(raised.value.__cause__, TelemetryIncompleteError)
    assert raised.value.route_usage == StageUsage(
        input_tokens=18,
        output_tokens=3,
        attempts=2,
    )


def test_formal_build_failure_with_two_embedding_attempts_is_incomplete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = _context(tmp_path)
    embedding_usage = StageUsage(input_tokens=14, attempts=2)

    def build_failure(_config, **_kwargs):
        raise RuntimeError("bundle failed after duplicate embedding")

    monkeypatch.setattr(
        "skillfabric_experiments.skillsbench.skillfabric_method.build_router_bundle",
        build_failure,
    )
    method = SkillFabricMethod(
        graph_workspace=tmp_path / "graph",
        env_file=tmp_path / "runtime.env",
        fabric=FakeFabric(),
        explorer=object(),
        build_bundle=build_failure,
        embedding_provider=SimpleNamespace(
            usage=embedding_usage,
            request_attempts=2,
        ),
    )

    with pytest.raises(PreparationStageError) as raised:
        method.prepare_trial(context)

    assert raised.value.telemetry_complete is False
    assert isinstance(raised.value.__cause__, RuntimeError)
    assert raised.value.route_usage == embedding_usage


def test_pre_explorer_failure_with_wrong_embedding_usage_type_is_incomplete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = _context(tmp_path)

    def build_bundle(_config, **_kwargs):
        return object()

    monkeypatch.setattr(
        "skillfabric_experiments.skillsbench.skillfabric_method.build_router_bundle",
        build_bundle,
    )

    def materialize_failure(*_args, **_kwargs):
        raise RuntimeError("query wiki unavailable")

    method = SkillFabricMethod(
        graph_workspace=tmp_path / "graph",
        env_file=tmp_path / "runtime.env",
        fabric=FakeFabric(),
        explorer=object(),
        build_bundle=build_bundle,
        materialize_task_wiki=materialize_failure,
        embedding_provider=SimpleNamespace(
            usage={"attempts": 0},
            request_attempts=0,
        ),
    )

    with pytest.raises(PreparationStageError) as raised:
        method.prepare_trial(context)

    assert raised.value.telemetry_complete is False
    assert isinstance(raised.value.__cause__, RuntimeError)
    assert raised.value.route_usage == StageUsage()


def test_formal_build_failure_with_unproven_zero_usage_is_incomplete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = _context(tmp_path)

    def build_failure(_config, **_kwargs):
        raise RuntimeError("bundle failed at an unknown point")

    monkeypatch.setattr(
        "skillfabric_experiments.skillsbench.skillfabric_method.build_router_bundle",
        build_failure,
    )
    method = SkillFabricMethod(
        graph_workspace=tmp_path / "graph",
        env_file=tmp_path / "runtime.env",
        fabric=FakeFabric(),
        explorer=object(),
        build_bundle=build_failure,
        embedding_provider=SimpleNamespace(usage=StageUsage()),
    )

    with pytest.raises(PreparationStageError) as raised:
        method.prepare_trial(context)

    assert raised.value.telemetry_complete is False
    assert isinstance(raised.value.__cause__, RuntimeError)
    assert raised.value.route_usage == StageUsage()


def test_formal_route_failure_before_model_call_keeps_zero_usage_auditable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = _context(tmp_path)

    def build_failure(_config, **_kwargs):
        raise RuntimeError("bundle failed before embedding")

    monkeypatch.setattr(
        "skillfabric_experiments.skillsbench.skillfabric_method.build_router_bundle",
        build_failure,
    )
    embedding_provider = _embedding_provider()
    method = SkillFabricMethod(
        graph_workspace=tmp_path / "graph",
        env_file=tmp_path / "runtime.env",
        fabric=FakeFabric(),
        explorer=object(),
        build_bundle=build_failure,
        embedding_provider=embedding_provider,
    )

    with pytest.raises(PreparationStageError) as raised:
        method.prepare_trial(context)

    assert raised.value.telemetry_complete is True
    assert isinstance(raised.value.__cause__, RuntimeError)
    assert raised.value.route_usage == StageUsage()
    assert embedding_provider.request_attempts == 0


def test_wrong_explorer_usage_type_marks_route_telemetry_incomplete(tmp_path: Path) -> None:
    context = _context(tmp_path)
    embedding_usage = StageUsage(input_tokens=7, attempts=1)

    def materialize(_workspace, _bundle, *, trace_dir):
        root = trace_dir / "task_wiki"
        root.mkdir(parents=True)
        return SimpleNamespace(root=root)

    method = SkillFabricMethod(
        graph_workspace=tmp_path / "graph",
        env_file=tmp_path / "runtime.env",
        fabric=FakeFabric(),
        explorer=SimpleNamespace(
            explore=lambda **_kwargs: ExplorerOutcome(
                package=object(),
                usage={"attempts": 1},  # type: ignore[arg-type]
            )
        ),
        build_bundle=lambda _config, **_kwargs: object(),
        materialize_task_wiki=materialize,
        embedding_provider=SimpleNamespace(usage=embedding_usage),
    )

    with pytest.raises(PreparationStageError) as raised:
        method.prepare_trial(context)

    assert raised.value.telemetry_complete is False
    assert isinstance(raised.value.__cause__, TelemetryIncompleteError)
    assert raised.value.route_usage == embedding_usage


@pytest.mark.parametrize("telemetry_complete", [1, 0, "true", None])
def test_preparation_stage_error_requires_exact_boolean_telemetry(
    telemetry_complete: object,
) -> None:
    with pytest.raises(ValueError, match="telemetry_complete must be a boolean"):
        PreparationStageError(
            "route",
            "failed",
            telemetry_complete=telemetry_complete,  # type: ignore[arg-type]
        )


def test_invalid_explorer_output_is_a_route_failure(tmp_path: Path) -> None:
    context = _context(tmp_path)

    def materialize(_workspace, _bundle, *, trace_dir):
        root = trace_dir / "task_wiki"
        root.mkdir(parents=True)
        return SimpleNamespace(root=root)

    method = SkillFabricMethod(
        graph_workspace=tmp_path / "graph",
        env_file=tmp_path / "runtime.env",
        fabric=FakeFabric(),
        explorer=SimpleNamespace(
            explore=lambda **_kwargs: ExplorerOutcome(
                package=object(),
                usage=StageUsage(attempts=2),
            )
        ),
        build_bundle=lambda _config, **_kwargs: object(),
        materialize_task_wiki=materialize,
        validate_skill_package=lambda *_args, **_kwargs: SimpleNamespace(
            valid=False,
            errors=("bad evidence",),
        ),
        route_from_skill_package=lambda *_args: FakeRoute(),
    )

    with pytest.raises(PreparationStageError) as raised:
        method.prepare_trial(context)

    assert raised.value.stage == "route"
    assert "bad evidence" in str(raised.value)
    assert raised.value.telemetry_complete is True
    assert raised.value.route_usage.attempts == 2


def test_planner_failure_is_classified_separately(tmp_path: Path) -> None:
    context = _context(tmp_path)

    class BrokenFabric:
        def plan(self, *_args, **_kwargs):
            raise RuntimeError("planner unavailable")

    def materialize(_workspace, _bundle, *, trace_dir):
        root = trace_dir / "task_wiki"
        root.mkdir(parents=True)
        return SimpleNamespace(root=root)

    method = SkillFabricMethod(
        graph_workspace=tmp_path / "graph",
        env_file=tmp_path / "runtime.env",
        fabric=BrokenFabric(),
        explorer=SimpleNamespace(
            explore=lambda **_kwargs: ExplorerOutcome(
                package=object(), usage=StageUsage(attempts=1)
            )
        ),
        build_bundle=lambda _config, **_kwargs: object(),
        materialize_task_wiki=materialize,
        validate_skill_package=lambda *_args, **_kwargs: SimpleNamespace(valid=True, errors=()),
        route_from_skill_package=lambda *_args: FakeRoute(),
    )

    with pytest.raises(PreparationStageError) as raised:
        method.prepare_trial(context)

    assert raised.value.stage == "planning"
    assert raised.value.route_usage.attempts == 1
    assert raised.value.planner_usage.attempts == 0
    assert raised.value.telemetry_complete is False


def test_planner_usage_rejects_missing_token_telemetry(tmp_path: Path) -> None:
    path = tmp_path / "planner_usage.jsonl"
    path.write_text('{"cost_usd":null}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="token telemetry"):
        _load_usage(path, expected_model="gpt-5.4-mini")


def test_planner_usage_sums_rejected_retry_and_completed_attempt(tmp_path: Path) -> None:
    path = tmp_path / "planner_usage.jsonl"
    path.write_text(
        json.dumps(
            _usage_record(
                call_id="call_rejected",
                status="rejected",
                error="ValueError: invalid planner output",
            )
        )
        + "\n"
        + json.dumps(_usage_record(call_id="call_completed"))
        + "\n",
        encoding="utf-8",
    )

    usage = _load_usage(path, expected_model="gpt-5.4-mini")

    assert usage == StageUsage(
        input_tokens=60,
        output_tokens=10,
        attempts=2,
        cost_usd=None,
    )


def test_rejected_planner_attempts_are_complete_failure_telemetry(tmp_path: Path) -> None:
    context = _context(tmp_path)

    class RejectedFabric:
        def plan(self, *_args, **kwargs):
            usage_path = Path(kwargs["usage_log_path"])
            usage_path.parent.mkdir(parents=True, exist_ok=True)
            usage_path.write_text(
                json.dumps(
                    _usage_record(
                        call_id="call_rejected_one",
                        status="rejected",
                        error="ValueError: invalid planner output",
                    )
                )
                + "\n"
                + json.dumps(
                    _usage_record(
                        call_id="call_rejected_two",
                        status="rejected",
                        error="ValueError: invalid planner output",
                    )
                )
                + "\n",
                encoding="utf-8",
            )
            raise ValueError("invalid planner output")

    def materialize(_workspace, _bundle, *, trace_dir):
        root = trace_dir / "task_wiki"
        root.mkdir(parents=True)
        return SimpleNamespace(root=root)

    method = SkillFabricMethod(
        graph_workspace=tmp_path / "graph",
        env_file=tmp_path / "runtime.env",
        fabric=RejectedFabric(),
        explorer=SimpleNamespace(
            explore=lambda **_kwargs: ExplorerOutcome(
                package=object(),
                usage=StageUsage(attempts=1),
            )
        ),
        build_bundle=lambda _config, **_kwargs: object(),
        materialize_task_wiki=materialize,
        validate_skill_package=lambda *_args, **_kwargs: SimpleNamespace(valid=True, errors=()),
        route_from_skill_package=lambda *_args: FakeRoute(),
    )

    with pytest.raises(PreparationStageError) as raised:
        method.prepare_trial(context)

    assert raised.value.stage == "planning"
    assert raised.value.planner_usage.attempts == 2
    assert raised.value.telemetry_complete is True


def test_formal_planner_disables_product_network_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}
    config = product_llm.LLMConfig(
        api_base="https://company.example/v1",
        api_key="secret",
        model="openai/responses/gpt-5.4-mini",
        reasoning_effort="medium",
        timeout=10.0,
    )

    monkeypatch.setattr(product_llm, "DEFAULT_NETWORK_RETRIES", 2)
    monkeypatch.setattr(product_llm, "_should_use_process_timeout", lambda _timeout: False)

    def completion(call_kwargs, _timeout):
        captured.update(call_kwargs)
        return {
            "choices": [{"message": {"content": "ok"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }

    monkeypatch.setattr(product_llm, "_direct_litellm_completion", completion)

    with skillfabric_method_module._formal_planner_network_policy():
        product_llm.litellm_completion(
            messages=[{"role": "user", "content": "plan"}],
            config=config,
        )

    assert captured["max_retries"] == 0
    assert product_llm.DEFAULT_NETWORK_RETRIES == 2


def test_planner_usage_rejects_multiple_completed_rows(tmp_path: Path) -> None:
    path = tmp_path / "planner_usage.jsonl"
    path.write_text(
        json.dumps(_usage_record(call_id="call_one"))
        + "\n"
        + json.dumps(_usage_record(call_id="call_two"))
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="exactly one"):
        _load_usage(path, expected_model="gpt-5.4-mini")


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"operation": "other"}, "operation"),
        ({"model": "openai/responses/gpt-5.6-terra"}, "model"),
        ({"status": "failed", "error": "provider failed"}, "status"),
        ({"estimated": True}, "provider token telemetry"),
        ({"total_tokens": 99}, "total_tokens"),
    ],
)
def test_planner_usage_requires_canonical_accepted_provider_record(
    tmp_path: Path,
    overrides: dict,
    message: str,
) -> None:
    path = tmp_path / "planner_usage.jsonl"
    path.write_text(json.dumps(_usage_record(**overrides)) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        _load_usage(path, expected_model="gpt-5.4-mini")


def test_method_rejects_explorer_model_identity_mismatch_before_route(tmp_path: Path) -> None:
    context = _context(tmp_path)
    method = SkillFabricMethod(
        graph_workspace=tmp_path / "graph",
        env_file=tmp_path / "runtime.env",
        fabric=FakeFabric(),
        explorer=SimpleNamespace(
            config=SimpleNamespace(
                model="gpt-5.6-terra",
                reasoning_effort="xhigh",
            )
        ),
        expected_embedding_model_id="openai/text-embedding-3-small",
        expected_embedding_dimension=1536,
    )

    with pytest.raises(ValueError, match="model/reasoning"):
        method.prepare_trial(context)

    assert not (context.artifact_root / "route").exists()

from __future__ import annotations

import hashlib
import json
import signal
import subprocess
import sys
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from skillfabric_experiments.skillsbench import benchflow_worker
from skillfabric_experiments.skillsbench.benchflow import BenchflowRequest
from skillfabric_experiments.skillsbench.benchflow_worker import read_worker_progress, run_worker
from skillfabric_experiments.skillsbench.benchmark import DEFAULT_TASKS_ROOT, task_directory_digest
from skillfabric_experiments.skillsbench.environment_repairs import (
    REPAIR_MANIFEST_NAME,
    apply_environment_repair,
)
from skillfabric_experiments.skillsbench.models import sha256_text
from skillfabric_experiments.skillsbench.packages import package_tree_sha256

TASK_DIGEST = "sha256:" + hashlib.sha256(b"").hexdigest()
CANONICAL_ID = "skill:first-1111111111111111"
RUNTIME_NAME = "first-1111111111111111"
_HAS_PUBLISHED_TASKS = (DEFAULT_TASKS_ROOT / "seismic-phase-picking").is_dir()


class _UnusedPlanes:
    async def connect_acp(self, **_kwargs: object) -> object:
        raise AssertionError("this test must not open an ACP connection")


def _install_fake_codex_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    install_command = "npm install -g @agentclientprotocol/codex-acp@0.0.45"
    agent = SimpleNamespace(
        install_cmd=install_command,
        launch_cmd="/opt/benchflow/bin/codex-acp",
    )
    agents_module = ModuleType("benchflow.agents")
    registry_module = ModuleType("benchflow.agents.registry")
    registry_module.AGENTS = {"codex-acp": agent}
    registry_module.AGENT_INSTALLERS = {"codex-acp": install_command}
    registry_module.AGENT_LAUNCH = {"codex-acp": agent.launch_cmd}
    agents_module.registry = registry_module
    rollout_planes_module = ModuleType("benchflow.rollout_planes")
    rollout_planes_module.DefaultRolloutPlanes = _UnusedPlanes
    root_module = sys.modules.get("benchflow")
    if root_module is None:
        root_module = ModuleType("benchflow")
        monkeypatch.setitem(sys.modules, "benchflow", root_module)
    root_module.agents = agents_module
    monkeypatch.setitem(sys.modules, "benchflow.agents", agents_module)
    monkeypatch.setitem(sys.modules, "benchflow.agents.registry", registry_module)
    monkeypatch.setitem(sys.modules, "benchflow.rollout_planes", rollout_planes_module)
    monkeypatch.setattr(benchflow_worker, "_cleanup_benchflow_projects", lambda _request: None)


def _request(tmp_path: Path) -> BenchflowRequest:
    tasks = tmp_path / "tasks"
    (tasks / "task-a").mkdir(parents=True)
    skills = tmp_path / "runtime-skills"
    (skills / RUNTIME_NAME).mkdir(parents=True)
    (skills / RUNTIME_NAME).chmod(0o755)
    (skills / RUNTIME_NAME / "SKILL.md").write_text("# Skill\n", encoding="utf-8")
    (skills / RUNTIME_NAME / "SKILL.md").chmod(0o644)
    prompt = tmp_path / "final_prompt.md"
    prompt.write_text("Do the task.\n", encoding="utf-8")
    skill_md = skills / RUNTIME_NAME / "SKILL.md"
    package = {
        "canonical_id": CANONICAL_ID,
        "folder_name": RUNTIME_NAME,
        "name": "first",
        "repository": "example/skills",
        "commit": "a" * 40,
        "source_path": f"skills/{RUNTIME_NAME}",
        "relative_local_path": f"skills/{RUNTIME_NAME}",
        "skill_md_sha256": "sha256:" + hashlib.sha256(skill_md.read_bytes()).hexdigest(),
        "tree_sha256": package_tree_sha256(skills / RUNTIME_NAME),
    }
    closure = tmp_path / "package_closure.json"
    closure.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "canonical_ids": [CANONICAL_ID],
                "package_count": 1,
                "packages": [package],
            },
            sort_keys=True,
            indent=2,
        )
        + "\n"
    )
    closure_digest = "sha256:" + hashlib.sha256(closure.read_bytes()).hexdigest()
    selected = tmp_path / "selected-packages.json"
    selected.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "key": {"task_id": "task-a", "trial": 1, "method_id": "skillfabric"},
                "package_closure_sha256": closure_digest,
                "selected_canonical_ids": [CANONICAL_ID],
                "runtime_names": [RUNTIME_NAME],
                "packages": [package],
            },
            sort_keys=True,
        )
        + "\n"
    )
    return BenchflowRequest(
        method_id="skillfabric",
        task_id="task-a",
        task_digest=TASK_DIGEST,
        tasks_dir=tasks,
        jobs_dir=tmp_path / "jobs",
        runtime_skills_dir=skills,
        prompt_path=prompt,
        prompt_sha256=sha256_text(prompt.read_text(encoding="utf-8")),
        selected_packages_path=selected,
        package_closure_path=closure,
        model="gpt-5.4-mini",
        reasoning_effort="medium",
        job_name="trial-01-task-a",
        package_closure_sha256=closure_digest,
    )


def _write_native(
    root: Path,
    rollout: str,
    *,
    reward: float,
    started_at: str | None = "2026-07-18 10:00:00.123456",
    finished_at: str | None = "2026-07-18 10:01:00.234567",
) -> None:
    target = root / "trial-01-task-a" / rollout
    target.mkdir(parents=True)
    task_source = {
        "type": "github",
        "repo": "benchflow-ai/skillsbench",
        "requested_ref": "v1.1",
        "resolved_sha": "55bfe693f2a19f6b2f29aca3f54fe98b9d994668",
        "path": "tasks/task-a",
        "dirty": False,
        "file_hashes": {},
    }
    (target / "config.json").write_text(
        json.dumps(
            {
                "agent": "codex-acp",
                "model": "gpt-5.4-mini",
                "reasoning_effort": None,
                "skill_mode": "with-skill",
                "skill_source": "custom_runtime",
                "include_task_skills": False,
                "usage_tracking": {"requested": "required"},
                "source": task_source,
                "dataset_name": "skillsbench",
                "dataset_version": "1.1",
                "task_digest": TASK_DIGEST,
            }
        ),
        encoding="utf-8",
    )
    result_payload = {
        "task_name": "task-a",
        "task_digest": TASK_DIGEST,
        "rollout_name": rollout,
        "model": "gpt-5.4-mini",
        "skill_mode": "with-skill",
        "skill_source": "custom_runtime",
        "include_task_skills": False,
        "source": task_source,
        "dataset_name": "skillsbench",
        "dataset_version": "1.1",
        "error": None,
        "verifier_error": None,
        "rewards": {"reward": reward},
        "usage_tracking": {
            "requested": "required",
            "status": "enabled",
            "environment": "docker",
            "endpoint_kind": "host",
            "usage_source": "provider_response",
        },
        "agent_result": {
            "n_tool_calls": 1,
            "n_skill_invocations": 0,
            "n_prompts": 1,
            "n_input_tokens": 10,
            "n_output_tokens": 2,
            "n_cache_read_tokens": 0,
            "n_cache_creation_tokens": 0,
            "total_tokens": 12,
            "cost_usd": None,
            "usage_source": "provider_response",
            "price_source": None,
        },
        "final_metrics": {
            "total_prompt_tokens": 10,
            "total_completion_tokens": 2,
            "total_cached_tokens": 0,
            "total_cost_usd": None,
        },
    }
    if started_at is not None:
        result_payload["started_at"] = started_at
    if finished_at is not None:
        result_payload["finished_at"] = finished_at
    (target / "result.json").write_text(
        json.dumps(result_payload),
        encoding="utf-8",
    )


def test_worker_uses_explicit_final_rollout_pointer_and_preserves_attempts(tmp_path: Path) -> None:
    request = _request(tmp_path)

    def fake_backend(passed_request, *, config_kwargs, retry_kwargs, agent_env):
        assert passed_request == request
        assert config_kwargs["concurrency"] == 1
        assert retry_kwargs["max_retries"] == 2
        assert agent_env["OPENAI_API_KEY"] == "secret"
        _write_native(request.jobs_dir, "attempt-one", reward=0.0)
        _write_native(request.jobs_dir, "attempt-final", reward=0.4)
        return "attempt-final"

    outcome = run_worker(
        request,
        source_env={
            "OPENAI_API_KEY": "secret",
            "OPENAI_BASE_URL": "https://company.example/v1",
        },
        evaluation_backend=fake_backend,
    )

    assert outcome.final_rollout_name == "attempt-final"
    assert outcome.final_result_path.endswith("attempt-final/result.json")
    assert outcome.result.status == "completed"
    assert outcome.result.reward == 0.4
    assert outcome.all_result_paths == (
        "trial-01-task-a/attempt-one/result.json",
        "trial-01-task-a/attempt-final/result.json",
    )


def test_worker_orders_benchflow_naive_timestamps_deterministically_and_keeps_final_last(
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)

    def fake_backend(passed_request, **_kwargs):
        _write_native(
            passed_request.jobs_dir,
            "attempt-z",
            reward=0.0,
            started_at="2026-07-18 10:00:02.123456",
        )
        _write_native(
            passed_request.jobs_dir,
            "attempt-final",
            reward=0.4,
            started_at="2026-07-18 09:59:59.123456",
        )
        _write_native(
            passed_request.jobs_dir,
            "attempt-b",
            reward=0.0,
            started_at="2026-07-18 10:00:02.123456",
        )
        _write_native(
            passed_request.jobs_dir,
            "attempt-c",
            reward=0.0,
            started_at="2026-07-18 10:00:01.123456",
        )
        return "attempt-final"

    outcome = run_worker(
        request,
        source_env={
            "OPENAI_API_KEY": "secret",
            "OPENAI_BASE_URL": "https://company.example/v1",
        },
        evaluation_backend=fake_backend,
    )

    assert outcome.all_result_paths == (
        "trial-01-task-a/attempt-c/result.json",
        "trial-01-task-a/attempt-b/result.json",
        "trial-01-task-a/attempt-z/result.json",
        "trial-01-task-a/attempt-final/result.json",
    )


def test_worker_rejects_mixed_aware_and_naive_attempt_timestamps(tmp_path: Path) -> None:
    request = _request(tmp_path)

    def fake_backend(passed_request, **_kwargs):
        _write_native(
            passed_request.jobs_dir,
            "attempt-aware",
            reward=0.0,
            started_at="2026-07-18T10:00:01+00:00",
        )
        _write_native(
            passed_request.jobs_dir,
            "attempt-final",
            reward=0.4,
            started_at="2026-07-18 10:00:02.123456",
        )
        return "attempt-final"

    with pytest.raises(RuntimeError, match="ordering metadata"):
        run_worker(
            request,
            source_env={
                "OPENAI_API_KEY": "secret",
                "OPENAI_BASE_URL": "https://company.example/v1",
            },
            evaluation_backend=fake_backend,
        )


def test_worker_rejects_invalid_attempt_timestamp(tmp_path: Path) -> None:
    request = _request(tmp_path)

    def fake_backend(passed_request, **_kwargs):
        _write_native(
            passed_request.jobs_dir,
            "attempt-invalid",
            reward=0.0,
            started_at="not-a-timestamp",
        )
        _write_native(
            passed_request.jobs_dir,
            "attempt-final",
            reward=0.4,
            started_at="2026-07-18 10:00:02.123456",
        )
        return "attempt-final"

    with pytest.raises(RuntimeError, match="ordering metadata"):
        run_worker(
            request,
            source_env={
                "OPENAI_API_KEY": "secret",
                "OPENAI_BASE_URL": "https://company.example/v1",
            },
            evaluation_backend=fake_backend,
        )


def test_normal_worker_atomically_records_bound_callback_order(
    tmp_path: Path,
    monkeypatch,
) -> None:
    request = _request(tmp_path)
    set_models: list[str] = []
    usage_modes: list[dict[str, str]] = []

    class FakeClient:
        async def set_model(self, model_id: str) -> dict[str, object]:
            set_models.append(model_id)
            return {}

    class FakeRollout:
        def __init__(self) -> None:
            self._acp_client = FakeClient()
            self._session = SimpleNamespace(
                model_state={
                    "currentModelId": "gpt-5.6-terra[medium]",
                    "availableModels": [{"modelId": "gpt-5.4-mini[medium]"}],
                }
            )

        async def connect(self) -> None:
            return None

    class FakeEvaluation:
        def __init__(self, *, on_result, **_kwargs):
            self.on_result = on_result

        async def run(self):
            await FakeRollout().connect()
            _write_native(request.jobs_dir, "attempt-z", reward=0.0)
            _write_native(request.jobs_dir, "attempt-a", reward=0.4)
            job_root = request.jobs_dir / request.job_name
            (job_root / "summary.json").write_text("{}\n", encoding="utf-8")
            (job_root / "verifiers.jsonl").write_text("", encoding="utf-8")
            (job_root / "adp.jsonl").write_text("", encoding="utf-8")
            self.on_result(
                request.task_id,
                SimpleNamespace(rollout_name="attempt-a"),
            )

    benchflow = ModuleType("benchflow")
    benchflow.Evaluation = FakeEvaluation
    benchflow.EvaluationConfig = lambda **kwargs: kwargs
    benchflow.RetryConfig = lambda **kwargs: kwargs
    usage_tracking = ModuleType("benchflow.usage_tracking")

    def usage_tracking_config(**kwargs):
        usage_modes.append(kwargs)
        return kwargs

    usage_tracking.UsageTrackingConfig = usage_tracking_config
    rollout = ModuleType("benchflow.rollout")
    rollout.Rollout = FakeRollout
    monkeypatch.setitem(sys.modules, "benchflow", benchflow)
    monkeypatch.setitem(sys.modules, "benchflow.usage_tracking", usage_tracking)
    monkeypatch.setitem(sys.modules, "benchflow.rollout", rollout)
    _install_fake_codex_registry(monkeypatch)

    outcome = run_worker(
        request,
        source_env={
            "OPENAI_API_KEY": "secret",
            "OPENAI_BASE_URL": "https://company.example/v1",
        },
    )

    assert usage_modes == [{"mode": "off"}]
    progress_path = request.jobs_dir.parent / "worker_progress.json"
    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    assert progress == {
        "schema_version": 1,
        "task_id": request.task_id,
        "job_name": request.job_name,
        "callbacks": [
            {
                "order": 1,
                "rollout_name": "attempt-a",
                "result_path": "trial-01-task-a/attempt-a/result.json",
            },
        ],
        "latest_final_rollout_name": "attempt-a",
        "latest_final_result_path": "trial-01-task-a/attempt-a/result.json",
    }
    assert outcome.all_result_paths == (
        "trial-01-task-a/attempt-z/result.json",
        "trial-01-task-a/attempt-a/result.json",
    )
    assert set_models == ["gpt-5.4-mini[medium]"]


def test_normal_worker_isolates_the_vendored_task_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _request(tmp_path)
    source_task = request.tasks_dir / request.task_id
    evaluation_tasks_dirs: list[Path] = []
    provenance_roots: list[Path] = []

    class FakeClient:
        async def set_model(self, _model_id: str) -> dict[str, object]:
            return {}

    class FakeRollout:
        def __init__(self) -> None:
            self._acp_client = FakeClient()
            self._session = SimpleNamespace(
                model_state={
                    "currentModelId": "gpt-5.4-mini[medium]",
                    "availableModels": [{"modelId": "gpt-5.4-mini[medium]"}],
                }
            )

        async def connect(self) -> None:
            return None

    class MutatingEvaluation:
        def __init__(self, *, tasks_dir: Path, config, on_result, **_kwargs):
            self.tasks_dir = Path(tasks_dir)
            self.on_result = on_result
            evaluation_tasks_dirs.append(self.tasks_dir)
            provenance_roots.append(Path(config["source_provenance"]["local_path"]))

        async def run(self):
            generated = self.tasks_dir / request.task_id / "__pycache__" / "generated.pyc"
            generated.parent.mkdir()
            generated.write_bytes(b"runtime cache")
            _write_native(request.jobs_dir, "attempt-final", reward=1.0)
            self.on_result(
                request.task_id,
                SimpleNamespace(rollout_name="attempt-final"),
            )

    benchflow = ModuleType("benchflow")
    benchflow.Evaluation = MutatingEvaluation
    benchflow.EvaluationConfig = lambda **kwargs: kwargs
    benchflow.RetryConfig = lambda **kwargs: kwargs
    usage_tracking = ModuleType("benchflow.usage_tracking")
    usage_tracking.UsageTrackingConfig = lambda **kwargs: kwargs
    rollout = ModuleType("benchflow.rollout")
    rollout.Rollout = FakeRollout
    monkeypatch.setitem(sys.modules, "benchflow", benchflow)
    monkeypatch.setitem(sys.modules, "benchflow.usage_tracking", usage_tracking)
    monkeypatch.setitem(sys.modules, "benchflow.rollout", rollout)
    _install_fake_codex_registry(monkeypatch)

    run_worker(
        request,
        source_env={
            "OPENAI_API_KEY": "secret",
            "OPENAI_BASE_URL": "https://company.example/v1",
        },
    )

    assert len(evaluation_tasks_dirs) == 1
    assert evaluation_tasks_dirs[0] != request.tasks_dir
    assert provenance_roots == evaluation_tasks_dirs
    assert not evaluation_tasks_dirs[0].exists()
    assert not (source_task / "__pycache__").exists()


@pytest.mark.parametrize(
    "task_id",
    ["earthquake-phase-association", "seismic-phase-picking"],
)
@pytest.mark.skipif(not _HAS_PUBLISHED_TASKS, reason="requires downloaded paper artifacts")
def test_worker_repairs_seisbench_setuptools_only_in_isolated_task_copy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    task_id: str,
) -> None:
    request = _request(tmp_path)
    selected = json.loads(request.selected_packages_path.read_text(encoding="utf-8"))
    selected["key"]["task_id"] = task_id
    request.selected_packages_path.write_text(json.dumps(selected), encoding="utf-8")
    tasks_dir = DEFAULT_TASKS_ROOT
    official_task = tasks_dir / task_id
    official_dockerfile = official_task / "environment" / "Dockerfile"
    official_bytes = official_dockerfile.read_bytes()
    request = replace(
        request,
        task_id=task_id,
        task_digest=task_directory_digest(official_task),
        tasks_dir=tasks_dir,
        job_name=f"trial-01-{task_id}",
    )

    class InspectionComplete(RuntimeError):
        pass

    class InspectingEvaluation:
        def __init__(self, *, tasks_dir: Path, **_kwargs):
            isolated_task = Path(tasks_dir) / task_id
            dockerfile = (isolated_task / "environment" / "Dockerfile").read_text(encoding="utf-8")
            assert "setuptools==80.9.0" in dockerfile
            repair = json.loads(
                (isolated_task / ".skillfabric-environment-repair.json").read_text(encoding="utf-8")
            )
            assert repair["repair_id"] == "skillsbench-seisbench-setuptools-v1"
            assert repair["official_task_digest"] == request.task_digest
            raise InspectionComplete

    benchflow = ModuleType("benchflow")
    benchflow.Evaluation = InspectingEvaluation
    benchflow.EvaluationConfig = lambda **kwargs: kwargs
    benchflow.RetryConfig = lambda **kwargs: kwargs
    usage_tracking = ModuleType("benchflow.usage_tracking")
    usage_tracking.UsageTrackingConfig = lambda **kwargs: kwargs
    monkeypatch.setitem(sys.modules, "benchflow", benchflow)
    monkeypatch.setitem(sys.modules, "benchflow.usage_tracking", usage_tracking)
    rollout = ModuleType("benchflow.rollout")
    rollout.Rollout = type("UnusedRollout", (), {"connect": lambda _self: None})
    monkeypatch.setitem(sys.modules, "benchflow.rollout", rollout)
    _install_fake_codex_registry(monkeypatch)

    with pytest.raises(InspectionComplete):
        run_worker(
            request,
            source_env={
                "OPENAI_API_KEY": "secret",
                "OPENAI_BASE_URL": "https://company.example/v1",
            },
        )

    assert official_dockerfile.read_bytes() == official_bytes
    assert "setuptools==80.9.0" not in official_bytes.decode("utf-8")


@pytest.mark.parametrize(
    "task_id",
    ["earthquake-phase-association", "seismic-phase-picking"],
)
@pytest.mark.skipif(not _HAS_PUBLISHED_TASKS, reason="requires downloaded paper artifacts")
def test_seisbench_environment_repair_rejects_dockerfile_drift(
    tmp_path: Path,
    task_id: str,
) -> None:
    official_task = DEFAULT_TASKS_ROOT / task_id
    task_root = tmp_path / task_id
    target = task_root / "environment" / "Dockerfile"
    target.parent.mkdir(parents=True)
    target.write_bytes((official_task / "environment" / "Dockerfile").read_bytes() + b"\n")

    with pytest.raises(ValueError, match="environment repair source changed"):
        apply_environment_repair(
            task_root,
            task_id=task_id,
            official_task_digest=task_directory_digest(official_task),
        )

    assert not (task_root / REPAIR_MANIFEST_NAME).exists()


def test_formal_single_task_worker_rejects_a_second_result_callback(
    tmp_path: Path,
    monkeypatch,
) -> None:
    request = _request(tmp_path)

    class InvalidEvaluation:
        def __init__(self, *, on_result, **_kwargs):
            self.on_result = on_result

        async def run(self):
            _write_native(request.jobs_dir, "attempt-one", reward=0.0)
            self.on_result(
                request.task_id,
                SimpleNamespace(rollout_name="attempt-one"),
            )
            _write_native(request.jobs_dir, "attempt-final", reward=0.4)
            with suppress(RuntimeError):
                self.on_result(
                    request.task_id,
                    SimpleNamespace(rollout_name="attempt-final"),
                )

    benchflow = ModuleType("benchflow")
    benchflow.Evaluation = InvalidEvaluation
    benchflow.EvaluationConfig = lambda **kwargs: kwargs
    benchflow.RetryConfig = lambda **kwargs: kwargs
    usage_tracking = ModuleType("benchflow.usage_tracking")
    usage_tracking.UsageTrackingConfig = lambda **kwargs: kwargs
    rollout = ModuleType("benchflow.rollout")
    rollout.Rollout = type("UnusedRollout", (), {"connect": lambda _self: None})
    monkeypatch.setitem(sys.modules, "benchflow", benchflow)
    monkeypatch.setitem(sys.modules, "benchflow.usage_tracking", usage_tracking)
    monkeypatch.setitem(sys.modules, "benchflow.rollout", rollout)
    _install_fake_codex_registry(monkeypatch)

    with pytest.raises(RuntimeError, match="exactly one result callback"):
        run_worker(
            request,
            source_env={
                "OPENAI_API_KEY": "secret",
                "OPENAI_BASE_URL": "https://company.example/v1",
            },
        )

    progress = json.loads(
        (request.jobs_dir.parent / "worker_progress.json").read_text(encoding="utf-8")
    )
    assert len(progress["callbacks"]) == 2
    with pytest.raises(ValueError, match="exactly one final callback"):
        read_worker_progress(request)


def test_formal_worker_surfaces_error_callback_without_rollout_pointer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _request(tmp_path)

    class ErrorEvaluation:
        def __init__(self, *, on_result, **_kwargs):
            self.on_result = on_result

        async def run(self):
            with suppress(RuntimeError):
                self.on_result(
                    request.task_id,
                    SimpleNamespace(
                        rollout_name="",
                        error=(
                            "Unexpected: source provenance mismatch; "
                            "OPENAI_API_KEY=company-secret-value"
                        ),
                    ),
                )

    benchflow = ModuleType("benchflow")
    benchflow.Evaluation = ErrorEvaluation
    benchflow.EvaluationConfig = lambda **kwargs: kwargs
    benchflow.RetryConfig = lambda **kwargs: kwargs
    usage_tracking = ModuleType("benchflow.usage_tracking")
    usage_tracking.UsageTrackingConfig = lambda **kwargs: kwargs
    rollout = ModuleType("benchflow.rollout")
    rollout.Rollout = type("UnusedRollout", (), {"connect": lambda _self: None})
    monkeypatch.setitem(sys.modules, "benchflow", benchflow)
    monkeypatch.setitem(sys.modules, "benchflow.usage_tracking", usage_tracking)
    monkeypatch.setitem(sys.modules, "benchflow.rollout", rollout)
    _install_fake_codex_registry(monkeypatch)

    with pytest.raises(RuntimeError, match="source provenance mismatch") as exc_info:
        run_worker(
            request,
            source_env={
                "OPENAI_API_KEY": "company-secret-value",
                "OPENAI_BASE_URL": "https://company.example/v1",
            },
        )
    assert "company-secret-value" not in str(exc_info.value)


def test_live_worker_rejects_nonfinal_rollout_directory_identity_mismatch(
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)

    def mismatched_backend(passed_request, **_kwargs):
        _write_native(passed_request.jobs_dir, "attempt-folder", reward=0.0)
        first_result = (
            passed_request.jobs_dir / passed_request.job_name / "attempt-folder" / "result.json"
        )
        payload = json.loads(first_result.read_text(encoding="utf-8"))
        payload["rollout_name"] = "attempt-claimed"
        first_result.write_text(json.dumps(payload), encoding="utf-8")
        _write_native(passed_request.jobs_dir, "attempt-final", reward=0.4)
        return "attempt-final"

    with pytest.raises(RuntimeError, match=r"rollout.*path|path.*rollout"):
        run_worker(
            request,
            source_env={
                "OPENAI_API_KEY": "secret",
                "OPENAI_BASE_URL": "https://company.example/v1",
            },
            evaluation_backend=mismatched_backend,
        )


@pytest.mark.parametrize("mutation", ["noncanonical", "path-escape", "extra-secret"])
def test_worker_progress_rejects_noncanonical_or_unsafe_evidence(
    tmp_path: Path,
    mutation: str,
) -> None:
    request = _request(tmp_path)
    progress_path = request.jobs_dir.parent / "worker_progress.json"
    payload = {
        "schema_version": 1,
        "task_id": request.task_id,
        "job_name": request.job_name,
        "callbacks": [
            {
                "order": 1,
                "rollout_name": "attempt-final",
                "result_path": "trial-01-task-a/attempt-final/result.json",
            }
        ],
        "latest_final_rollout_name": "attempt-final",
        "latest_final_result_path": "trial-01-task-a/attempt-final/result.json",
    }
    if mutation == "path-escape":
        payload["callbacks"][0]["rollout_name"] = "../outside"
        payload["callbacks"][0]["result_path"] = "trial-01-task-a/../outside/result.json"
        payload["latest_final_rollout_name"] = "../outside"
        payload["latest_final_result_path"] = "trial-01-task-a/../outside/result.json"
    elif mutation == "extra-secret":
        payload["provider_error"] = "opaque-secret-must-not-be-recorded"
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    if mutation == "noncanonical":
        encoded = json.dumps(payload)
    progress_path.write_text(encoded, encoding="utf-8")

    with pytest.raises(ValueError, match=r"worker progress|rollout_name"):
        read_worker_progress(request)


def test_worker_progress_rejects_symlink(tmp_path: Path) -> None:
    request = _request(tmp_path)
    external = tmp_path / "external-progress.json"
    external.write_text("{}\n", encoding="utf-8")
    (request.jobs_dir.parent / "worker_progress.json").symlink_to(external)

    with pytest.raises(ValueError, match="progress path"):
        read_worker_progress(request)


@pytest.mark.parametrize("failure", [None, TimeoutError("timeout"), SystemExit(143)])
def test_evaluation_guard_always_cleans_current_worker_projects(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: BaseException | None,
) -> None:
    request = _request(tmp_path)
    cleaned: list[BenchflowRequest] = []

    class FakeEvaluation:
        async def run(self) -> None:
            if failure is not None:
                raise failure

    monkeypatch.setattr(
        benchflow_worker,
        "_cleanup_benchflow_projects",
        cleaned.append,
    )

    if failure is None:
        benchflow_worker._run_evaluation_guarded(FakeEvaluation(), request)
    else:
        with pytest.raises(type(failure)):
            benchflow_worker._run_evaluation_guarded(FakeEvaluation(), request)

    assert cleaned == [request]


def test_docker_cleanup_is_scoped_to_current_worker_rollout(tmp_path: Path) -> None:
    request = _request(tmp_path)
    current_project = "task-a__12345678"
    current_rollout = request.jobs_dir / request.job_name / current_project
    current_rollout.mkdir(parents=True)
    unrelated_rollout = tmp_path / "other-jobs" / "other-task__87654321"
    unrelated_rollout.mkdir(parents=True)
    calls: list[tuple[str, ...]] = []

    def fake_runner(command, **kwargs):
        assert kwargs == {
            "capture_output": True,
            "text": True,
            "check": False,
            "timeout": 30,
        }
        frozen = tuple(command)
        calls.append(frozen)
        if frozen[1:3] in {
            ("container", "ls"),
            ("network", "ls"),
            ("volume", "ls"),
        }:
            resource = frozen[1]
            return subprocess.CompletedProcess(command, 0, f"{resource}-id\n", "")
        return subprocess.CompletedProcess(command, 0, "", "")

    benchflow_worker._cleanup_benchflow_projects(request, command_runner=fake_runner)

    assert calls == [
        (
            "docker",
            "container",
            "ls",
            "--all",
            "--quiet",
            "--filter",
            "label=benchflow.owned=true",
            "--filter",
            f"label=com.docker.compose.project={current_project}",
        ),
        ("docker", "container", "rm", "--force", "--volumes", "container-id"),
        (
            "docker",
            "network",
            "ls",
            "--quiet",
            "--filter",
            "label=benchflow.owned=true",
            "--filter",
            f"label=com.docker.compose.project={current_project}",
        ),
        ("docker", "network", "rm", "network-id"),
        (
            "docker",
            "volume",
            "ls",
            "--quiet",
            "--filter",
            f"label=com.docker.compose.project={current_project}",
        ),
        ("docker", "volume", "rm", "volume-id"),
    ]
    assert all("other-task__87654321" not in part for call in calls for part in call)


def test_docker_cleanup_stops_after_confirming_no_container_residue(tmp_path: Path) -> None:
    request = _request(tmp_path)
    current_project = "task-a__12345678"
    (request.jobs_dir / request.job_name / current_project).mkdir(parents=True)
    calls: list[tuple[str, ...]] = []

    def fake_runner(command, **_kwargs):
        calls.append(tuple(command))
        return subprocess.CompletedProcess(command, 0, "", "")

    benchflow_worker._cleanup_benchflow_projects(request, command_runner=fake_runner)

    assert calls == [
        (
            "docker",
            "container",
            "ls",
            "--all",
            "--quiet",
            "--filter",
            "label=benchflow.owned=true",
            "--filter",
            f"label=com.docker.compose.project={current_project}",
        )
    ]


def test_worker_termination_handler_unwinds_and_restores_sigterm() -> None:
    previous = signal.getsignal(signal.SIGTERM)

    with benchflow_worker._termination_signals_as_exit():
        handler = signal.getsignal(signal.SIGTERM)
        assert callable(handler)
        with pytest.raises(SystemExit) as exc_info:
            handler(signal.SIGTERM, None)

    assert exc_info.value.code == 128 + signal.SIGTERM
    assert signal.getsignal(signal.SIGTERM) == previous

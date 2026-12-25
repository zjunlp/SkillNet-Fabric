from __future__ import annotations

import asyncio
import hashlib
import json
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

import skillfabric_experiments.skillsbench.benchflow as benchflow_module
from skillfabric_experiments.skillsbench.benchflow import (
    BenchflowContractError,
    BenchflowRequest,
    build_agent_env,
    evaluation_config_kwargs,
    parse_native_result,
    retry_config_kwargs,
)
from skillfabric_experiments.skillsbench.benchmark import DEFAULT_TASKS_ROOT, task_directory_digest
from skillfabric_experiments.skillsbench.environment_repairs import apply_environment_repair
from skillfabric_experiments.skillsbench.models import sha256_text
from skillfabric_experiments.skillsbench.packages import package_tree_sha256

TASK_DIGEST = "sha256:" + hashlib.sha256(b"").hexdigest()
CANONICAL_ID = "skill:first-1111111111111111"
RUNTIME_NAME = "first-1111111111111111"
_HAS_PUBLISHED_TASKS = (DEFAULT_TASKS_ROOT / "seismic-phase-picking").is_dir()


class _UnusedPlanes:
    async def connect_acp(self, **_kwargs: object) -> object:
        raise AssertionError("this test must not open an ACP connection")


def test_codex_identity_lock_reapplies_exact_model_effort_after_connect() -> None:
    set_models: list[str] = []

    class FakeClient:
        async def set_model(self, model_id: str) -> dict[str, object]:
            set_models.append(model_id)
            return {}

    class FakeRollout:
        connect_calls = 0

        def __init__(self) -> None:
            self._acp_client = FakeClient()
            self._session = SimpleNamespace(
                model_state={
                    "currentModelId": "gpt-5.6-terra[medium]",
                    "availableModels": [
                        {"modelId": "gpt-5.6-terra[medium]"},
                        {"modelId": "gpt-5.6-terra[xhigh]"},
                    ],
                }
            )

        async def connect(self) -> None:
            type(self).connect_calls += 1

    original_connect = FakeRollout.connect
    rollout = FakeRollout()
    with benchflow_module.pin_benchflow_codex_identity(
        "gpt-5.6-terra",
        "xhigh",
        rollout_class=FakeRollout,
        planes_class=_UnusedPlanes,
    ):
        asyncio.run(rollout.connect())

    assert FakeRollout.connect_calls == 1
    assert set_models == ["gpt-5.6-terra[xhigh]"]
    assert rollout._session.model_state["currentModelId"] == "gpt-5.6-terra[xhigh]"
    assert FakeRollout.connect is original_connect


def test_codex_identity_lock_bypasses_benchflow_model_config_before_exact_set() -> None:
    configured_models: list[str | None] = []
    set_models: list[str] = []

    class FakeClient:
        async def set_model(self, model_id: str) -> dict[str, object]:
            set_models.append(model_id)
            return {}

    session = SimpleNamespace(
        model_state={
            "currentModelId": "gpt-5.6-terra[medium]",
            "availableModels": [{"modelId": "gpt-5.4-mini[medium]"}],
        }
    )
    client = FakeClient()

    class FakePlanes:
        async def connect_acp(self, **kwargs: object) -> tuple[object, object, object, str]:
            configured_models.append(kwargs["model"])
            return client, session, object(), "codex-acp"

    class FakeRollout:
        def __init__(self) -> None:
            self._planes = FakePlanes()

        async def connect(self) -> None:
            (
                self._acp_client,
                self._session,
                self._session_adapter,
                self._agent_name,
            ) = await self._planes.connect_acp(
                agent="codex-acp",
                model="gpt-5.4-mini",
            )

    rollout = FakeRollout()
    with benchflow_module.pin_benchflow_codex_identity(
        "gpt-5.4-mini",
        "medium",
        rollout_class=FakeRollout,
        planes_class=FakePlanes,
    ):
        asyncio.run(rollout.connect())

    assert configured_models == [None]
    assert set_models == ["gpt-5.4-mini[medium]"]
    assert rollout._session.model_state["currentModelId"] == "gpt-5.4-mini[medium]"


def test_codex_identity_lock_applies_to_direct_plane_reconnects() -> None:
    configured_models: list[str | None] = []
    set_models: list[str] = []

    class FakeClient:
        async def set_model(self, model_id: str) -> dict[str, object]:
            set_models.append(model_id)
            return {}

    session = SimpleNamespace(
        model_state={
            "currentModelId": "gpt-5.6-terra[medium]",
            "availableModels": [{"modelId": "gpt-5.4-mini[medium]"}],
        }
    )
    client = FakeClient()

    class FakePlanes:
        async def connect_acp(self, **kwargs: object) -> tuple[object, object, object, str]:
            configured_models.append(kwargs["model"])
            return client, session, object(), "codex-acp"

    class FakeRollout:
        async def connect(self) -> None:
            return None

        def __init__(self) -> None:
            self._planes = FakePlanes()

        async def connect_as(self) -> None:
            await self._planes.connect_acp(
                agent="codex-acp",
                model="gpt-5.4-mini",
                reasoning_effort="medium",
            )

    rollout = FakeRollout()
    with benchflow_module.pin_benchflow_codex_identity(
        "gpt-5.4-mini",
        "medium",
        rollout_class=FakeRollout,
        planes_class=FakePlanes,
    ):
        asyncio.run(rollout.connect_as())

    assert configured_models == [None]
    assert set_models == ["gpt-5.4-mini[medium]"]
    assert session.model_state["currentModelId"] == "gpt-5.4-mini[medium]"


def test_codex_identity_lock_fails_closed_when_exact_pair_is_not_advertised() -> None:
    set_models: list[str] = []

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
                    "availableModels": [{"modelId": "gpt-5.6-terra[medium]"}],
                }
            )

        async def connect(self) -> None:
            return None

    original_connect = FakeRollout.connect
    with (
        benchflow_module.pin_benchflow_codex_identity(
            "gpt-5.6-terra",
            "xhigh",
            rollout_class=FakeRollout,
            planes_class=_UnusedPlanes,
        ),
        pytest.raises(BenchflowContractError, match="advertise exact model/effort"),
    ):
        asyncio.run(FakeRollout().connect())

    assert set_models == []
    assert FakeRollout.connect is original_connect


def _request(tmp_path: Path) -> BenchflowRequest:
    tasks = tmp_path / "tasks"
    (tasks / "task-a").mkdir(parents=True)
    skills = tmp_path / "runtime-skills"
    (skills / RUNTIME_NAME).mkdir(parents=True)
    (skills / RUNTIME_NAME).chmod(0o755)
    (skills / RUNTIME_NAME / "SKILL.md").write_text("# Skill\n", encoding="utf-8")
    (skills / RUNTIME_NAME / "SKILL.md").chmod(0o644)
    jobs = tmp_path / "benchflow"
    prompt = tmp_path / "final_prompt.md"
    prompt.write_text("Complete the task.\n", encoding="utf-8")
    skill_digest = (
        "sha256:" + hashlib.sha256((skills / RUNTIME_NAME / "SKILL.md").read_bytes()).hexdigest()
    )
    package = {
        "canonical_id": CANONICAL_ID,
        "folder_name": RUNTIME_NAME,
        "name": "first",
        "repository": "example/skills",
        "commit": "a" * 40,
        "source_path": "skills/first",
        "relative_local_path": f"skills/{RUNTIME_NAME}",
        "skill_md_sha256": skill_digest,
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
        + "\n",
        encoding="utf-8",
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
        + "\n",
        encoding="utf-8",
    )
    return BenchflowRequest(
        method_id="skillfabric",
        task_id="task-a",
        task_digest=TASK_DIGEST,
        tasks_dir=tasks,
        jobs_dir=jobs,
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


def test_evaluation_config_locks_all_benchflow_fields(tmp_path: Path) -> None:
    request = _request(tmp_path)
    agent_env = build_agent_env(
        request.model,
        request.reasoning_effort,
        {
            "OPENAI_API_KEY": "secret",
            "OPENAI_BASE_URL": "https://company.example/v1",
            "HTTP_PROXY": "http://127.0.0.1:7890",
            "HTTPS_PROXY": "http://127.0.0.1:7890",
            "NO_PROXY": "localhost,127.0.0.1",
            "SSL_CERT_FILE": "/host/cert.pem",
            "UNRELATED_SECRET": "do-not-pass",
        },
    )

    retry = retry_config_kwargs()
    config = evaluation_config_kwargs(request, agent_env=agent_env, retry=object())

    assert retry == {
        "max_retries": 2,
        "retry_on_install": True,
        "retry_on_pipe": True,
        "retry_on_acp": True,
        "retry_on_idle_timeout": True,
        "retry_on_infra": True,
        "retry_on_verifier_infra": True,
        "retry_on_api_error": True,
        "wait_multiplier": 2.0,
        "min_wait_sec": 1.0,
        "max_wait_sec": 30.0,
        "exclude_categories": {"timeout", "provider_auth", "provider_rate_limit"},
    }
    assert config["agent"] == "codex-acp"
    assert config["model"] == request.model
    assert config["reasoning_effort"] is None
    assert config["concurrency"] == 1
    assert config["build_concurrency"] == 1
    assert config["prompts"] == ["Complete the task.\n"]
    assert config["skills_dir"] == str(request.runtime_skills_dir)
    assert config["skill_mode"] == "with-skill"
    assert config["include_tasks"] == {"task-a"}
    assert config["sandbox_setup_timeout"] == 120
    assert config["agent_idle_timeout"] == 600
    assert config["loop_strategy"] == "single-shot"
    assert config["usage_tracking"] == "off"
    assert config["dataset_name"] == "skillsbench"
    assert config["dataset_version"] == "1.1"
    assert config["dataset_task_digests"] == {"task-a": request.task_digest}
    assert config["source_provenance"] == {
        "type": "github",
        "repo": "benchflow-ai/skillsbench",
        "requested_ref": "v1.1",
        "resolved_sha": "55bfe693f2a19f6b2f29aca3f54fe98b9d994668",
        "path": "tasks",
        "local_path": str(request.tasks_dir),
        "dirty": False,
        "file_hashes": {},
    }
    codex_config = json.loads(agent_env["CODEX_CONFIG"])
    assert codex_config["model"] == request.model
    assert codex_config["model_reasoning_effort"] == "medium"
    assert not {
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "SSL_CERT_FILE",
    }.intersection(agent_env)
    assert codex_config["model_providers"]["skillsbench-responses"]["wire_api"] == "responses"
    assert "secret" not in agent_env["CODEX_CONFIG"]
    assert "UNRELATED_SECRET" not in agent_env


def test_evaluation_config_uses_true_no_skill_protocol_for_without_skills(
    tmp_path: Path,
) -> None:
    request = replace(_request(tmp_path), method_id="without_skills")

    config = evaluation_config_kwargs(request, agent_env={}, retry=object())

    assert config["skill_mode"] == "no-skill"
    assert config["skills_dir"] is None


def test_all_conditions_share_one_execution_protocol_except_skill_exposure(
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)
    retry = object()
    with_skill = {
        method_id: evaluation_config_kwargs(
            replace(request, method_id=method_id),
            agent_env={},
            retry=retry,
        )
        for method_id in (
            "golden_skills",
            "skillrouter",
            "skillsvote",
            "skillfabric",
        )
    }

    assert all(config == with_skill["skillfabric"] for config in with_skill.values())
    without_skill = evaluation_config_kwargs(
        replace(request, method_id="without_skills"),
        agent_env={},
        retry=retry,
    )
    differing_fields = {
        key for key in without_skill if without_skill[key] != with_skill["skillfabric"][key]
    }
    assert differing_fields == {"skill_mode", "skills_dir"}


def test_request_revalidates_all_execution_input_bytes(tmp_path: Path) -> None:
    request = _request(tmp_path)

    request.validate_paths()

    request.prompt_path.write_text("tampered prompt\n", encoding="utf-8")
    with pytest.raises(ValueError, match="prompt digest"):
        request.validate_paths()


def _reload_after_replacing_path_with_symlink(
    request: BenchflowRequest,
    field: str,
) -> BenchflowRequest:
    payload = request.to_dict()
    original = Path(payload[field])
    external = original.with_name(f"external-{original.name}")
    original.rename(external)
    original.symlink_to(external, target_is_directory=external.is_dir())
    return BenchflowRequest.from_dict(payload)


def test_request_rejects_runtime_root_symlink_created_before_deserialization(
    tmp_path: Path,
) -> None:
    request = _reload_after_replacing_path_with_symlink(
        _request(tmp_path),
        "runtime_skills_dir",
    )

    with pytest.raises(BenchflowContractError, match=r"runtime Skills.*symlink"):
        request.validate_paths()


@pytest.mark.parametrize("symlink_level", ["slot", "parent"])
def test_request_rejects_common_slot_ancestor_symlink_created_before_deserialization(
    tmp_path: Path,
    symlink_level: str,
) -> None:
    request = _request(tmp_path / "parent" / "slot")
    payload = request.to_dict()
    slot_root = request.prompt_path.parent
    replaced = slot_root if symlink_level == "slot" else slot_root.parent
    external = replaced.with_name(f"external-{replaced.name}")
    replaced.rename(external)
    replaced.symlink_to(external, target_is_directory=True)
    request = BenchflowRequest.from_dict(payload)

    with pytest.raises(BenchflowContractError, match=r"slot root.*symlink"):
        request.validate_paths()


@pytest.mark.parametrize("symlink_level", ["leaf", "ancestor"])
def test_request_rejects_tasks_path_component_symlink(
    tmp_path: Path,
    symlink_level: str,
) -> None:
    request = _request(tmp_path / "slot")
    payload = request.to_dict()
    if symlink_level == "leaf":
        external = tmp_path / "external-tasks"
        request.tasks_dir.rename(external)
        request.tasks_dir.symlink_to(external, target_is_directory=True)
    else:
        external_parent = tmp_path / "external-tasks-parent"
        external_parent.mkdir()
        external = external_parent / "tasks"
        request.tasks_dir.rename(external)
        linked_parent = tmp_path / "linked-tasks-parent"
        linked_parent.symlink_to(external_parent, target_is_directory=True)
        payload["tasks_dir"] = str(linked_parent / "tasks")
    request = BenchflowRequest.from_dict(payload)

    with pytest.raises(BenchflowContractError, match=r"tasks directory.*symlink"):
        request.validate_paths()


@pytest.mark.parametrize("symlink_level", ["leaf", "parent"])
def test_request_rejects_jobs_path_component_symlink(
    tmp_path: Path,
    symlink_level: str,
) -> None:
    request = _request(tmp_path / "slot")
    payload = request.to_dict()
    external = tmp_path / "external-jobs"
    external.mkdir()
    if symlink_level == "leaf":
        request.jobs_dir.symlink_to(external, target_is_directory=True)
    else:
        linked = tmp_path / "linked-jobs"
        linked.symlink_to(external, target_is_directory=True)
        payload["jobs_dir"] = str(linked / "jobs")
    request = BenchflowRequest.from_dict(payload)

    with pytest.raises(BenchflowContractError, match=r"jobs directory.*symlink"):
        request.validate_paths()


def test_request_rejects_closure_parent_symlink_outside_slot(tmp_path: Path) -> None:
    request = _request(tmp_path / "slot")
    payload = request.to_dict()
    external = tmp_path / "external-closure"
    external.mkdir()
    external_closure = external / request.package_closure_path.name
    request.package_closure_path.rename(external_closure)
    linked = tmp_path / "linked-closure"
    linked.symlink_to(external, target_is_directory=True)
    payload["package_closure_path"] = str(linked / external_closure.name)
    request = BenchflowRequest.from_dict(payload)

    with pytest.raises(BenchflowContractError, match=r"package closure.*symlink"):
        request.validate_paths()


def test_request_rejects_runtime_descendant_symlink_as_contract_error(
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)
    external = tmp_path / "external-reference.md"
    external.write_text("external\n", encoding="utf-8")
    package = request.runtime_skills_dir / RUNTIME_NAME
    (package / "reference.md").symlink_to(external)

    with pytest.raises(BenchflowContractError, match=r"runtime Skills.*symlink"):
        request.validate_paths()


@pytest.mark.parametrize(
    ("field", "error"),
    [
        ("prompt_path", "final prompt"),
        ("selected_packages_path", "selected packages"),
        ("package_closure_path", "package closure"),
    ],
)
def test_request_preserves_input_artifact_symlinks_for_validation(
    tmp_path: Path,
    field: str,
    error: str,
) -> None:
    request = _reload_after_replacing_path_with_symlink(_request(tmp_path), field)

    with pytest.raises(FileNotFoundError, match=error):
        request.validate_paths()


def test_request_normalizes_parent_segments_without_resolving_paths(tmp_path: Path) -> None:
    payload = _request(tmp_path).to_dict()
    jobs_dir = Path(payload["jobs_dir"])
    payload["jobs_dir"] = str(jobs_dir / "child" / "..")

    request = BenchflowRequest.from_dict(payload)

    assert request.jobs_dir == jobs_dir
    assert request.jobs_dir.is_absolute()
    assert ".." not in request.jobs_dir.parts


def test_request_rejects_runtime_tree_and_task_digest_changes(tmp_path: Path) -> None:
    request = _request(tmp_path)
    skill_md = request.runtime_skills_dir / RUNTIME_NAME / "SKILL.md"
    skill_md.write_text("mutated\n", encoding="utf-8")
    with pytest.raises(BenchflowContractError, match=r"SKILL\.md digest"):
        request.validate_paths()

    request = _request(tmp_path / "task-case")
    (request.tasks_dir / request.task_id / "late-file").write_text("changed")
    with pytest.raises(ValueError, match="task digest"):
        request.validate_paths()


@pytest.mark.parametrize("drift", ["file-mode", "root-mode", "empty-directory"])
def test_request_translates_runtime_tree_metadata_drift_to_contract_error(
    tmp_path: Path,
    drift: str,
) -> None:
    request = _request(tmp_path)
    package = request.runtime_skills_dir / RUNTIME_NAME
    if drift == "file-mode":
        (package / "SKILL.md").chmod(0o755)
    elif drift == "root-mode":
        package.chmod(0o700)
    else:
        (package / "late-empty").mkdir(mode=0o755)
        (package / "late-empty").chmod(0o755)

    with pytest.raises(BenchflowContractError, match="runtime package tree"):
        request.validate_paths()


def test_runtime_contract_rejects_consistently_bound_noncanonical_id(tmp_path: Path) -> None:
    request = _request(tmp_path)
    invalid_id = "skill:first"
    invalid_folder = "first"
    (request.runtime_skills_dir / RUNTIME_NAME).rename(request.runtime_skills_dir / invalid_folder)

    closure = json.loads(request.package_closure_path.read_text(encoding="utf-8"))
    package = closure["packages"][0]
    package["canonical_id"] = invalid_id
    package["folder_name"] = invalid_folder
    closure["canonical_ids"] = [invalid_id]
    request.package_closure_path.write_text(
        json.dumps(closure, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    closure_digest = (
        "sha256:" + hashlib.sha256(request.package_closure_path.read_bytes()).hexdigest()
    )

    selected = json.loads(request.selected_packages_path.read_text(encoding="utf-8"))
    selected["package_closure_sha256"] = closure_digest
    selected["selected_canonical_ids"] = [invalid_id]
    selected["runtime_names"] = [invalid_folder]
    selected["packages"] = [package]
    request.selected_packages_path.write_text(
        json.dumps(selected, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    request = replace(request, package_closure_sha256=closure_digest)

    with pytest.raises(BenchflowContractError, match="canonical Skill ID"):
        request.validate_paths()


def _rewrite_package_contract(
    request: BenchflowRequest,
    *,
    package_changes: dict[str, object] | None = None,
    closure_changes: dict[str, object] | None = None,
    selected_changes: dict[str, object] | None = None,
) -> BenchflowRequest:
    closure = json.loads(request.package_closure_path.read_text(encoding="utf-8"))
    selected = json.loads(request.selected_packages_path.read_text(encoding="utf-8"))
    if package_changes:
        closure["packages"][0].update(package_changes)
        selected["packages"][0].update(package_changes)
    if closure_changes:
        closure.update(closure_changes)
    request.package_closure_path.write_text(
        json.dumps(closure, ensure_ascii=True, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    closure_digest = (
        "sha256:" + hashlib.sha256(request.package_closure_path.read_bytes()).hexdigest()
    )
    selected["package_closure_sha256"] = closure_digest
    if selected_changes:
        selected.update(selected_changes)
    request.selected_packages_path.write_text(
        json.dumps(selected, ensure_ascii=True, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return replace(request, package_closure_sha256=closure_digest)


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"name": " padded "}, "name"),
        ({"name": "different"}, "name"),
        ({"repository": "\ud800"}, "repository"),
        ({"commit": "A" * 40}, "commit"),
        ({"source_path": "../escape"}, "source_path"),
        ({"relative_local_path": "skills/first"}, "relative_local_path"),
        ({"name": 7}, "name"),
        ({"tree_sha256": "0" * 64}, "tree_sha256"),
    ],
    ids=[
        "name",
        "canonical-name-mismatch",
        "repository-utf8",
        "commit",
        "source-path",
        "local-path",
        "field-type",
        "digest",
    ],
)
def test_runtime_contract_rejects_invalid_package_record_fields(
    tmp_path: Path,
    changes: dict[str, object],
    error: str,
) -> None:
    request = _rewrite_package_contract(_request(tmp_path), package_changes=changes)

    with pytest.raises(BenchflowContractError, match=error):
        request.validate_paths()


@pytest.mark.parametrize(
    ("target", "changes"),
    [
        ("selected", {"schema_version": True}),
        ("closure", {"schema_version": True}),
        ("closure", {"package_count": True}),
    ],
    ids=["selected-schema-bool", "closure-schema-bool", "closure-count-bool"],
)
def test_runtime_contract_rejects_boolean_integer_metadata(
    tmp_path: Path,
    target: str,
    changes: dict[str, object],
) -> None:
    request = _request(tmp_path)
    request = _rewrite_package_contract(
        request,
        closure_changes=changes if target == "closure" else None,
        selected_changes=changes if target == "selected" else None,
    )

    with pytest.raises(BenchflowContractError):
        request.validate_paths()


def test_request_rejects_frozen_closure_digest_change(tmp_path: Path) -> None:
    request = _request(tmp_path)
    request.package_closure_path.write_text("{}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="closure digest"):
        request.validate_paths()


def _native_artifacts(
    root: Path,
    *,
    reward=0.625,
    error=None,
    verifier_error=None,
    skill_source="custom_runtime",
    include_task_skills=False,
    skill_mode="with-skill",
    usage_requested="required",
    usage_status="enabled",
    usage_source="provider_response",
    usage=(100, 20, 7),
    cache_creation_tokens=0,
    thought_tokens=0,
    started_at="2026-07-18 10:00:00.123456",
    finished_at="2026-07-18 10:00:01.234567",
) -> tuple[Path, Path]:
    root.mkdir(parents=True)
    task_source = {
        "type": "github",
        "repo": "benchflow-ai/skillsbench",
        "requested_ref": "v1.1",
        "resolved_sha": "55bfe693f2a19f6b2f29aca3f54fe98b9d994668",
        "path": "tasks/task-a",
        "dirty": False,
        "file_hashes": {},
    }
    config_path = root / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "agent": "codex-acp",
                "model": "gpt-5.4-mini",
                "reasoning_effort": None,
                "skill_mode": skill_mode,
                "skill_source": skill_source,
                "include_task_skills": include_task_skills,
                "usage_tracking": {"requested": usage_requested},
                "source": task_source,
                "dataset_name": "skillsbench",
                "dataset_version": "1.1",
                "task_digest": TASK_DIGEST,
            }
        ),
        encoding="utf-8",
    )
    result_path = root / "result.json"
    input_tokens, output_tokens, cached_tokens = usage
    total_tokens = input_tokens + output_tokens
    if usage_source == "agent_native_acp":
        total_tokens += cached_tokens + cache_creation_tokens
    agent_result = {
        "n_tool_calls": 1,
        "n_skill_invocations": 0,
        "n_prompts": 1,
        "n_input_tokens": input_tokens,
        "n_output_tokens": output_tokens,
        "n_cache_read_tokens": cached_tokens,
        "n_cache_creation_tokens": cache_creation_tokens,
        "total_tokens": total_tokens,
        "cost_usd": None,
        "usage_source": usage_source,
        "price_source": None,
    }
    if usage_source == "agent_native_acp":
        agent_result["usage_details"] = {"thought_tokens": thought_tokens}
    result_path.write_text(
        json.dumps(
            {
                "task_name": "task-a",
                "task_digest": TASK_DIGEST,
                "rollout_name": root.name,
                "model": "gpt-5.4-mini",
                "skill_mode": skill_mode,
                "skill_source": skill_source,
                "include_task_skills": include_task_skills,
                "source": task_source,
                "dataset_name": "skillsbench",
                "dataset_version": "1.1",
                "started_at": started_at,
                "finished_at": finished_at,
                "error": error,
                "verifier_error": verifier_error,
                "rewards": None if reward is None else {"reward": reward},
                "usage_tracking": {
                    "requested": usage_requested,
                    "status": usage_status,
                    "environment": "docker",
                    "endpoint_kind": "none" if usage_requested == "off" else "host",
                    "usage_source": usage_source,
                },
                "agent_result": agent_result,
                "final_metrics": {
                    "total_prompt_tokens": input_tokens,
                    "total_completion_tokens": output_tokens,
                    "total_cached_tokens": cached_tokens,
                    "total_cost_usd": None,
                },
            }
        ),
        encoding="utf-8",
    )
    return result_path, config_path


def _set_native_source(
    request: BenchflowRequest,
    result_path: Path,
    config_path: Path,
) -> None:
    source = benchflow_module._canonical_task_sources(request)[0]
    for path in (result_path, config_path):
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["source"] = source
        path.write_text(json.dumps(payload), encoding="utf-8")


def test_native_parser_accepts_clean_no_skill_evidence(tmp_path: Path) -> None:
    request = replace(_request(tmp_path), method_id="without_skills")
    result_path, config_path = _native_artifacts(
        tmp_path / "rollout-no-skill",
        skill_mode="no-skill",
        skill_source="none",
    )

    result = parse_native_result(result_path, config_path, request=request)

    assert result.status == "completed"
    assert result.reward == 0.625


def test_native_parser_accepts_unmetered_success(tmp_path: Path) -> None:
    request = _request(tmp_path)
    result_path, config_path = _native_artifacts(
        tmp_path / "rollout-unmetered",
        usage_requested="off",
        usage_status="off",
        usage_source="unavailable",
        usage=(0, 0, 0),
    )

    result = parse_native_result(result_path, config_path, request=request)

    assert result.status == "completed"
    assert result.reward == 0.625
    assert result.usage.input_tokens == 0
    assert result.usage.output_tokens == 0
    assert result.usage.cost_usd is None


def test_native_parser_requires_verifier_declared_ctrf_evidence(tmp_path: Path) -> None:
    request = _request(tmp_path)
    verifier = request.tasks_dir / request.task_id / "verifier"
    verifier.mkdir()
    (verifier / "test.sh").write_text(
        "pytest --ctrf /logs/verifier/ctrf.json /verifier/test_outputs.py\n",
        encoding="utf-8",
    )
    result_path, config_path = _native_artifacts(tmp_path / "rollout-no-ctrf")
    _set_native_source(request, result_path, config_path)

    result = parse_native_result(result_path, config_path, request=request)

    assert result.status == "verifier_failed"
    assert result.reward is None
    assert result.verifier_error == "verifier did not produce its declared CTRF report"


def test_native_parser_accepts_valid_declared_ctrf_evidence(tmp_path: Path) -> None:
    request = _request(tmp_path)
    verifier = request.tasks_dir / request.task_id / "verifier"
    verifier.mkdir()
    (verifier / "test.sh").write_text(
        "pytest --ctrf /logs/verifier/ctrf.json /verifier/test_outputs.py\n",
        encoding="utf-8",
    )
    result_path, config_path = _native_artifacts(tmp_path / "rollout-with-ctrf")
    _set_native_source(request, result_path, config_path)
    report = result_path.parent / "verifier" / "ctrf.json"
    report.parent.mkdir()
    report.write_text('{"results": {}}\n', encoding="utf-8")

    result = parse_native_result(result_path, config_path, request=request)

    assert result.status == "completed"
    assert result.reward == 0.625


def test_native_parser_rejects_ctrf_without_results_object(tmp_path: Path) -> None:
    request = _request(tmp_path)
    verifier = request.tasks_dir / request.task_id / "verifier"
    verifier.mkdir()
    (verifier / "test.sh").write_text(
        "pytest --ctrf /logs/verifier/ctrf.json /verifier/test_outputs.py\n",
        encoding="utf-8",
    )
    result_path, config_path = _native_artifacts(tmp_path / "rollout-invalid-ctrf")
    _set_native_source(request, result_path, config_path)
    report = result_path.parent / "verifier" / "ctrf.json"
    report.parent.mkdir()
    report.write_text('{"status": "ok"}\n', encoding="utf-8")

    result = parse_native_result(result_path, config_path, request=request)

    assert result.status == "verifier_failed"
    assert result.reward is None
    assert result.verifier_error == "verifier produced an invalid CTRF report"


def test_native_parser_normalizes_native_acp_usage(tmp_path: Path) -> None:
    request = _request(tmp_path)
    result_path, config_path = _native_artifacts(
        tmp_path / "rollout-native-usage",
        usage_requested="off",
        usage_status="off",
        usage_source="agent_native_acp",
        usage=(100, 20, 7),
        cache_creation_tokens=11,
        thought_tokens=5,
    )

    result = parse_native_result(result_path, config_path, request=request)

    assert result.usage.input_tokens == 118
    assert result.usage.output_tokens == 20
    assert result.usage.cache_read_input_tokens == 7
    assert result.usage.cache_write_input_tokens == 11
    assert result.usage.total_tokens == 138


@pytest.mark.parametrize("apply_repair", [False, True], ids=["official", "repaired"])
@pytest.mark.skipif(not _HAS_PUBLISHED_TASKS, reason="requires downloaded paper artifacts")
def test_native_parser_accepts_provenance_from_seisbench_environment_variants(
    tmp_path: Path,
    apply_repair: bool,
) -> None:
    task_id = "seismic-phase-picking"
    tasks_dir = DEFAULT_TASKS_ROOT
    official_task = tasks_dir / task_id
    task_digest = task_directory_digest(official_task)
    request = replace(
        _request(tmp_path / "request"),
        task_id=task_id,
        task_digest=task_digest,
        tasks_dir=tasks_dir,
        job_name=f"trial-01-{task_id}",
    )
    result_path, config_path = _native_artifacts(tmp_path / "rollout-seisbench")
    effective_task = tmp_path / "effective-task"
    shutil.copytree(official_task, effective_task)
    if apply_repair:
        apply_environment_repair(
            effective_task,
            task_id=task_id,
            official_task_digest=task_digest,
        )
    file_hashes = {
        path.relative_to(effective_task).as_posix(): (
            "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
        )
        for path in sorted(effective_task.rglob("*"))
        if path.is_file()
        and ".git" not in path.relative_to(effective_task).parts
        and "__pycache__" not in path.relative_to(effective_task).parts
    }
    source = {
        "type": "github",
        "repo": "benchflow-ai/skillsbench",
        "requested_ref": "v1.1",
        "resolved_sha": "55bfe693f2a19f6b2f29aca3f54fe98b9d994668",
        "path": f"tasks/{task_id}",
        "dirty": False,
        "file_hashes": file_hashes,
    }
    for artifact_path in (config_path, result_path):
        payload = json.loads(artifact_path.read_text(encoding="utf-8"))
        payload["task_digest"] = task_digest
        payload["source"] = source
        if artifact_path == result_path:
            payload["task_name"] = task_id
        artifact_path.write_text(json.dumps(payload), encoding="utf-8")

    report = result_path.parent / "verifier" / "ctrf.json"
    report.parent.mkdir()
    report.write_text('{"results": {}}\n', encoding="utf-8")

    parsed = parse_native_result(result_path, config_path, request=request)

    assert parsed.status == "completed"
    assert parsed.reward == 0.625


@pytest.mark.parametrize(
    "mutation",
    [
        "missing-started",
        "missing-finished",
        "aware-started",
        "aware-finished",
        "noncanonical-started",
        "reversed",
    ],
)
def test_native_parser_requires_benchflow_063_naive_timestamps(
    tmp_path: Path,
    mutation: str,
) -> None:
    request = _request(tmp_path)
    result_path, config_path = _native_artifacts(tmp_path / f"rollout-{mutation}")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if mutation == "missing-started":
        result.pop("started_at")
    elif mutation == "missing-finished":
        result.pop("finished_at")
    elif mutation == "aware-started":
        result["started_at"] = "2026-07-18 10:00:00+00:00"
    elif mutation == "aware-finished":
        result["finished_at"] = "2026-07-18 10:00:01+00:00"
    elif mutation == "noncanonical-started":
        result["started_at"] = "2026-07-18T10:00:00.123456"
    else:
        result["finished_at"] = "2026-07-18 09:59:59.123456"
    result_path.write_text(json.dumps(result), encoding="utf-8")

    with pytest.raises(BenchflowContractError, match="timestamp"):
        parse_native_result(result_path, config_path, request=request)


@pytest.mark.parametrize(
    "mutation",
    [
        "config-dataset",
        "result-version",
        "config-task-digest",
        "result-source-missing",
        "source-repository",
        "source-task-path",
        "source-dirty",
        "source-file-hashes",
        "source-method-identity",
    ],
)
def test_native_parser_rejects_noncanonical_dataset_or_task_source(
    tmp_path: Path,
    mutation: str,
) -> None:
    request = _request(tmp_path)
    result_path, config_path = _native_artifacts(tmp_path / "rollout-source")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if mutation == "config-dataset":
        config["dataset_name"] = "other"
    elif mutation == "result-version":
        result["dataset_version"] = "1.0"
    elif mutation == "config-task-digest":
        config["task_digest"] = "sha256:" + "f" * 64
    elif mutation == "result-source-missing":
        result.pop("source")
    else:
        source_field, value = {
            "source-repository": ("repo", "other/benchmark"),
            "source-task-path": ("path", "tasks/other-task"),
            "source-dirty": ("dirty", True),
            "source-file-hashes": ("file_hashes", {"task.md": "sha256:" + "a" * 64}),
            "source-method-identity": ("method", "skillfabric"),
        }[mutation]
        result["source"][source_field] = value
    config_path.write_text(json.dumps(config), encoding="utf-8")
    result_path.write_text(json.dumps(result), encoding="utf-8")

    with pytest.raises(BenchflowContractError, match=r"dataset|task digest|source"):
        parse_native_result(result_path, config_path, request=request)


def test_native_parser_uses_continuous_reward_and_provider_usage(tmp_path: Path) -> None:
    request = _request(tmp_path)
    result_path, config_path = _native_artifacts(
        tmp_path / "rollout-a",
        cache_creation_tokens=11,
    )

    result = parse_native_result(result_path, config_path, request=request)

    assert result.status == "completed"
    assert result.reward == 0.625
    assert result.usage.input_tokens == 100
    assert result.usage.output_tokens == 20
    assert result.usage.cache_read_input_tokens == 7
    assert result.usage.cache_write_input_tokens == 11
    assert result.usage.cost_usd is None


def test_native_parser_rejects_inconsistent_total_tokens(tmp_path: Path) -> None:
    request = _request(tmp_path)
    result_path, config_path = _native_artifacts(tmp_path / "rollout-total-tokens")
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    payload["agent_result"]["total_tokens"] += 1
    result_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(BenchflowContractError, match="token telemetry"):
        parse_native_result(result_path, config_path, request=request)


@pytest.mark.parametrize(
    ("field", "value", "remove"),
    [
        ("error", None, True),
        ("verifier_error", None, True),
        ("error", 7, False),
        ("verifier_error", {}, False),
        ("error", "", False),
    ],
)
def test_native_parser_rejects_missing_or_malformed_error_channels(
    tmp_path: Path,
    field: str,
    value: object,
    remove: bool,
) -> None:
    request = _request(tmp_path)
    result_path, config_path = _native_artifacts(tmp_path / "rollout-a")
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    if remove:
        payload.pop(field)
    else:
        payload[field] = value
    result_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(BenchflowContractError, match=field):
        parse_native_result(result_path, config_path, request=request)


@pytest.mark.parametrize(
    ("overrides", "status"),
    [
        ({"error": "agent failed", "reward": None}, "execution_failed"),
        ({"verifier_error": "verifier failed", "reward": None}, "verifier_failed"),
        ({"reward": None}, "verifier_failed"),
        ({"reward": float("nan")}, "verifier_failed"),
    ],
)
def test_native_parser_classifies_every_failure(overrides, status, tmp_path: Path) -> None:
    request = _request(tmp_path)
    result_path, config_path = _native_artifacts(tmp_path / "rollout-a", **overrides)

    result = parse_native_result(result_path, config_path, request=request)

    assert result.status == status
    assert result.reward is None


def test_native_parser_rejects_gt_skill_leak_and_missing_telemetry(tmp_path: Path) -> None:
    request = _request(tmp_path)
    result_path, config_path = _native_artifacts(
        tmp_path / "rollout-a",
        skill_source="task_bundled",
        include_task_skills=True,
    )
    with pytest.raises(BenchflowContractError, match="custom_runtime"):
        parse_native_result(result_path, config_path, request=request)

    result_path, config_path = _native_artifacts(
        tmp_path / "rollout-b",
        usage_status="unavailable",
        usage_source="unavailable",
        usage=(0, 0, 0),
    )
    with pytest.raises(BenchflowContractError, match="telemetry"):
        parse_native_result(result_path, config_path, request=request)


@pytest.mark.parametrize(
    "failure",
    [
        {"reward": 0.5},
        {"verifier_error": "verifier failed", "reward": None},
    ],
    ids=["success", "verifier-error"],
)
@pytest.mark.parametrize(
    ("usage_status", "usage_source", "usage"),
    [
        ("captured", "provider_response", (100, 20, 7)),
        ("unavailable", "unavailable", (0, 0, 0)),
    ],
)
def test_native_parser_requires_enabled_provider_telemetry_without_execution_error(
    tmp_path: Path,
    failure: dict[str, object],
    usage_status: str,
    usage_source: str,
    usage: tuple[int, int, int],
) -> None:
    request = _request(tmp_path)
    result_path, config_path = _native_artifacts(
        tmp_path / f"rollout-{usage_status}-{failure.get('reward', 'verifier')}",
        usage_status=usage_status,
        usage_source=usage_source,
        usage=usage,
        **failure,
    )

    with pytest.raises(BenchflowContractError, match="telemetry"):
        parse_native_result(result_path, config_path, request=request)


def test_native_parser_accepts_canonical_unavailable_execution_error_as_zero_usage(
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)
    result_path, config_path = _native_artifacts(
        tmp_path / "rollout-unavailable-execution-error",
        error="provider API failed",
        reward=None,
        usage_status="unavailable",
        usage_source="unavailable",
        usage=(0, 0, 0),
    )

    result = parse_native_result(result_path, config_path, request=request)

    assert result.status == "execution_failed"
    assert result.reward is None
    assert result.usage.input_tokens == 0
    assert result.usage.output_tokens == 0
    assert result.usage.cache_read_input_tokens == 0
    assert result.usage.attempts == 1
    assert result.usage.cost_usd is None


def test_native_parser_preserves_provider_usage_on_execution_error(tmp_path: Path) -> None:
    request = _request(tmp_path)
    result_path, config_path = _native_artifacts(
        tmp_path / "rollout-metered-execution-error",
        error="agent failed after provider response",
        reward=None,
    )

    result = parse_native_result(result_path, config_path, request=request)

    assert result.status == "execution_failed"
    assert result.usage.input_tokens == 100
    assert result.usage.output_tokens == 20
    assert result.usage.cache_read_input_tokens == 7

"""BenchFlow execution contracts and result parsing."""

from __future__ import annotations

import json
import math
import os
import re
import stat
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any

from skillfabric_experiments.core.artifacts import bytes_sha256, is_sha256_digest
from skillfabric_experiments.skillsbench.benchmark import task_directory_digest
from skillfabric_experiments.skillsbench.config import (
    BENCHMARK_NAME,
    BENCHMARK_REPOSITORY,
    BENCHMARK_TAG,
    BENCHMARK_VERSION,
    TASK_SNAPSHOT_COMMIT,
    condition_spec,
)
from skillfabric_experiments.skillsbench.environment_repairs import (
    effective_environment_file_hashes,
)
from skillfabric_experiments.skillsbench.identity import (
    canonical_runtime_folder,
    validate_canonical_id,
)
from skillfabric_experiments.skillsbench.models import StageUsage
from skillfabric_experiments.skillsbench.packages import (
    PackageResolutionError,
    package_tree_sha256,
    validate_closure_package_record,
)

_SAFE_ID = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._:-]*[A-Za-z0-9])?")
_AGENT_ENV_KEYS = frozenset({"OPENAI_API_KEY", "OPENAI_BASE_URL"})


class BenchflowContractError(ValueError):
    """BenchFlow execution or native-result data violated its contract."""


@dataclass(frozen=True, slots=True)
class BenchflowRequest:
    method_id: str
    task_id: str
    task_digest: str
    tasks_dir: Path
    jobs_dir: Path
    runtime_skills_dir: Path
    prompt_path: Path
    prompt_sha256: str
    selected_packages_path: Path
    package_closure_path: Path
    model: str
    reasoning_effort: str
    job_name: str
    package_closure_sha256: str

    def __post_init__(self) -> None:
        for name in ("method_id", "task_id", "job_name"):
            value = getattr(self, name)
            if not isinstance(value, str) or _SAFE_ID.fullmatch(value) is None:
                raise ValueError(f"{name} must be a safe identifier")
        condition_spec(self.method_id)
        for name in ("model", "reasoning_effort"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        for name in ("task_digest", "prompt_sha256", "package_closure_sha256"):
            if not is_sha256_digest(getattr(self, name)):
                raise ValueError(f"{name} must be a sha256: digest")
        for name in (
            "tasks_dir",
            "jobs_dir",
            "runtime_skills_dir",
            "prompt_path",
            "selected_packages_path",
            "package_closure_path",
        ):
            path = Path(getattr(self, name)).expanduser()
            object.__setattr__(self, name, Path(os.path.abspath(path)))

    def validate_paths(self) -> None:
        slot_root = self.prompt_path.parent
        if self.selected_packages_path.parent != slot_root:
            raise ValueError("selected packages manifest must be inside the trial root")
        if self.runtime_skills_dir.parent != slot_root:
            raise ValueError("runtime Skills directory must be inside the trial root")
        _reject_path_component_symlinks(slot_root, "trial slot root")
        _reject_path_component_symlinks(self.tasks_dir, "BenchFlow tasks directory")
        _reject_path_component_symlinks(self.jobs_dir, "BenchFlow jobs directory")
        _reject_path_component_symlinks(
            self.package_closure_path.parent,
            "package closure directory",
        )

        task_root = self.tasks_dir / self.task_id
        if not self.tasks_dir.is_dir() or task_root.is_symlink() or not task_root.is_dir():
            raise FileNotFoundError(f"BenchFlow task is missing: {self.task_id}")
        if any(path.is_symlink() for path in task_root.rglob("*")):
            raise ValueError("BenchFlow task directory may not contain symlinks")
        if task_directory_digest(task_root) != self.task_digest:
            raise ValueError("BenchFlow task digest changed after benchmark validation")
        if self.runtime_skills_dir.is_symlink():
            raise BenchflowContractError("runtime Skills directory may not be a symlink")
        if not self.runtime_skills_dir.is_dir():
            raise FileNotFoundError(
                f"runtime Skills directory is missing: {self.runtime_skills_dir}"
            )
        if any(path.is_symlink() for path in self.runtime_skills_dir.rglob("*")):
            raise BenchflowContractError("runtime Skills directory may not contain symlinks")
        if self.prompt_path.is_symlink() or not self.prompt_path.is_file():
            raise FileNotFoundError(f"final prompt is missing: {self.prompt_path}")
        if bytes_sha256(self.prompt_path.read_bytes()) != self.prompt_sha256:
            raise ValueError("final prompt digest does not match the request")
        if self.selected_packages_path.is_symlink() or not self.selected_packages_path.is_file():
            raise FileNotFoundError("selected packages manifest is missing")
        if self.package_closure_path.is_symlink() or not self.package_closure_path.is_file():
            raise FileNotFoundError("frozen package closure is missing")
        if bytes_sha256(self.package_closure_path.read_bytes()) != self.package_closure_sha256:
            raise ValueError("frozen package closure digest does not match the request")
        _validate_runtime_package_closure(self)
        if (self.jobs_dir / ".env").exists():
            raise ValueError("BenchFlow jobs directory must not contain .env")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "method_id": self.method_id,
            "task_id": self.task_id,
            "task_digest": self.task_digest,
            "tasks_dir": str(self.tasks_dir),
            "jobs_dir": str(self.jobs_dir),
            "runtime_skills_dir": str(self.runtime_skills_dir),
            "prompt_path": str(self.prompt_path),
            "prompt_sha256": self.prompt_sha256,
            "selected_packages_path": str(self.selected_packages_path),
            "package_closure_path": str(self.package_closure_path),
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "job_name": self.job_name,
            "package_closure_sha256": self.package_closure_sha256,
        }

    @classmethod
    def from_dict(cls, payload: Any) -> BenchflowRequest:
        fields = {
            "schema_version",
            "method_id",
            "task_id",
            "task_digest",
            "tasks_dir",
            "jobs_dir",
            "runtime_skills_dir",
            "prompt_path",
            "prompt_sha256",
            "selected_packages_path",
            "package_closure_path",
            "model",
            "reasoning_effort",
            "job_name",
            "package_closure_sha256",
        }
        if not isinstance(payload, dict) or set(payload) != fields:
            raise ValueError("BenchflowRequest must use canonical fields")
        if type(payload["schema_version"]) is not int or payload["schema_version"] != 1:
            raise ValueError("BenchflowRequest schema_version must be 1")
        return cls(**{key: value for key, value in payload.items() if key != "schema_version"})


def _reject_path_component_symlinks(path: Path, label: str) -> None:
    for component in (*reversed(path.parents), path):
        try:
            mode = component.lstat().st_mode
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise BenchflowContractError(
                f"cannot inspect {label} path component: {component}"
            ) from exc
        if stat.S_ISLNK(mode):
            raise BenchflowContractError(f"{label} contains a symlink path component: {component}")


@dataclass(frozen=True, slots=True)
class NativeBenchflowResult:
    status: str
    reward: float | None
    error: str | None
    verifier_error: str | None
    usage: StageUsage
    rollout_name: str


def _validate_runtime_package_closure(request: BenchflowRequest) -> None:
    selected = _read_object(request.selected_packages_path, "selected-packages.json")
    closure = _read_object(request.package_closure_path, "package_closure.json")
    if (
        set(selected)
        != {
            "schema_version",
            "key",
            "package_closure_sha256",
            "selected_canonical_ids",
            "runtime_names",
            "packages",
        }
        or type(selected.get("schema_version")) is not int
        or selected["schema_version"] != 1
    ):
        raise BenchflowContractError("selected packages manifest uses an invalid schema")
    key = selected.get("key")
    if (
        not isinstance(key, dict)
        or set(key) != {"task_id", "trial", "method_id"}
        or key.get("task_id") != request.task_id
        or type(key.get("trial")) is not int
        or not 1 <= key["trial"] <= 3
        or key.get("method_id") != request.method_id
    ):
        raise BenchflowContractError("selected packages trial identity is invalid")
    if selected.get("package_closure_sha256") != request.package_closure_sha256:
        raise BenchflowContractError("selected packages closure digest does not match")
    if set(closure) != {"schema_version", "canonical_ids", "package_count", "packages"}:
        raise BenchflowContractError("package closure uses an invalid schema")
    closure_ids = _canonical_ids(closure.get("canonical_ids"), "closure canonical IDs")
    closure_packages = _package_records(closure.get("packages"), "package closure")
    if (
        type(closure.get("schema_version")) is not int
        or closure["schema_version"] != 1
        or type(closure.get("package_count")) is not int
        or closure["package_count"] != len(closure_packages)
        or [item["canonical_id"] for item in closure_packages] != closure_ids
    ):
        raise BenchflowContractError("package closure records do not match canonical IDs")

    selected_ids = _canonical_ids(
        selected.get("selected_canonical_ids"),
        "selected canonical IDs",
    )
    runtime_names = _unique_strings(selected.get("runtime_names"), "runtime names")
    packages = _package_records(selected.get("packages"), "selected packages")
    if len(selected_ids) != len(runtime_names) or len(selected_ids) != len(packages):
        raise BenchflowContractError("selected package lists have different lengths")
    closure_by_id = {item["canonical_id"]: item for item in closure_packages}
    if [item["canonical_id"] for item in packages] != selected_ids:
        raise BenchflowContractError("selected package records do not match selected IDs")
    if [item["folder_name"] for item in packages] != runtime_names:
        raise BenchflowContractError("selected package records do not match runtime names")
    if any(closure_by_id.get(item["canonical_id"]) != item for item in packages):
        raise BenchflowContractError("selected package record differs from frozen closure")

    actual_entries = sorted(path.name for path in request.runtime_skills_dir.iterdir())
    if actual_entries != sorted(runtime_names):
        raise BenchflowContractError("runtime Skills directory does not match selected packages")
    for package in packages:
        canonical_id = package["canonical_id"]
        folder_name = package["folder_name"]
        expected_folder = _runtime_folder(
            canonical_id,
            label="runtime package canonical ID",
        )
        if folder_name != expected_folder:
            raise BenchflowContractError("runtime package folder does not match canonical ID")
        package_root = request.runtime_skills_dir / folder_name
        skill_md = package_root / "SKILL.md"
        if package_root.is_symlink() or not package_root.is_dir() or skill_md.is_symlink():
            raise BenchflowContractError("runtime package path is invalid")
        if (
            not skill_md.is_file()
            or bytes_sha256(skill_md.read_bytes()) != package["skill_md_sha256"]
        ):
            raise BenchflowContractError("runtime package SKILL.md digest mismatch")
        try:
            runtime_tree_sha256 = package_tree_sha256(package_root)
        except PackageResolutionError as exc:
            raise BenchflowContractError("runtime package tree is invalid") from exc
        if runtime_tree_sha256 != package["tree_sha256"]:
            raise BenchflowContractError("runtime package tree digest mismatch")


def _unique_strings(value: Any, label: str) -> list[str]:
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item or item != item.strip() for item in value
    ):
        raise BenchflowContractError(f"{label} must be a string list")
    if len(value) != len(set(value)):
        raise BenchflowContractError(f"{label} contains duplicates")
    return value


def _canonical_ids(value: Any, label: str) -> list[str]:
    if not isinstance(value, list):
        raise BenchflowContractError(f"{label} must be a canonical Skill ID list")
    values = [
        _canonical_id(item, label=f"{label} item {index}") for index, item in enumerate(value)
    ]
    if len(values) != len(set(values)):
        raise BenchflowContractError(f"{label} contains duplicates")
    return values


def _canonical_id(value: Any, *, label: str) -> str:
    try:
        return validate_canonical_id(value, label=label)
    except ValueError as exc:
        raise BenchflowContractError(f"{label} must be a canonical Skill ID") from exc


def _runtime_folder(value: Any, *, label: str) -> str:
    try:
        return canonical_runtime_folder(value, label=label)
    except ValueError as exc:
        raise BenchflowContractError(f"{label} must be a canonical Skill ID") from exc


def _package_records(value: Any, label: str) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise BenchflowContractError(f"{label} package records use an invalid schema")
    records: list[dict[str, Any]] = []
    for index, item in enumerate(value):
        try:
            record = validate_closure_package_record(
                item,
                label=f"{label} package record {index}",
            )
        except ValueError as exc:
            raise BenchflowContractError(str(exc)) from exc
        records.append(record)
    return records


def retry_config_kwargs() -> dict[str, Any]:
    """Every BenchFlow 0.6.3 RetryConfig field is explicit."""

    return {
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


def evaluation_config_kwargs(
    request: BenchflowRequest,
    *,
    agent_env: dict[str, str],
    retry: Any,
) -> dict[str, Any]:
    """Return a complete EvaluationConfig constructor mapping for one slot."""

    prompt = request.prompt_path.read_text(encoding="utf-8")
    if not prompt.strip():
        raise ValueError("final prompt must be non-empty")
    condition = condition_spec(request.method_id)
    return {
        "agent": "codex-acp",
        "model": request.model,
        # CODEX_CONFIG supplies reasoning effort separately from the model ID.
        "reasoning_effort": None,
        "environment": "docker",
        "concurrency": 1,
        "build_concurrency": 1,
        "prompts": [prompt],
        "agent_env": dict(agent_env),
        "retry": retry,
        "skills_dir": (
            str(request.runtime_skills_dir) if condition.skill_mode == "with-skill" else None
        ),
        "sandbox_user": "agent",
        "sandbox_locked_paths": None,
        "sandbox_setup_timeout": 120,
        "skip_agent_install": False,
        "agent_idle_timeout": 600,
        "context_root": None,
        "exclude_tasks": set(),
        "include_tasks": {request.task_id},
        "skill_mode": condition.skill_mode,
        "skill_creator_dir": None,
        "self_gen_no_internet": False,
        "job_mode": "parallel-independent",
        "source_provenance": _canonical_parent_source(request),
        "dataset_name": BENCHMARK_NAME,
        "dataset_version": BENCHMARK_VERSION,
        "dataset_task_digests": {request.task_id: request.task_digest},
        # Direct provider requests bypass host-side token metering.
        "usage_tracking": "off",
        "environment_manifest": None,
        "loop_strategy": "single-shot",
    }


def build_agent_env(
    model: str,
    reasoning_effort: str,
    source_env: Mapping[str, str],
) -> dict[str, str]:
    """Pass the selected Responses endpoint and agent settings to BenchFlow."""

    api_key = source_env.get("OPENAI_API_KEY")
    base_url = source_env.get("OPENAI_BASE_URL")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is required")
    if not base_url:
        raise ValueError("OPENAI_BASE_URL is required")
    env = {key: source_env[key] for key in _AGENT_ENV_KEYS if source_env.get(key)}
    provider_id = "skillsbench-responses"
    config = {
        "model": model,
        "model_reasoning_effort": reasoning_effort,
        "model_provider": provider_id,
        "model_providers": {
            provider_id: {
                "name": "SkillsBench Responses",
                "base_url": base_url,
                "env_key": "OPENAI_API_KEY",
                "wire_api": "responses",
                "supports_websockets": False,
            }
        },
        "tools": {"web_search": False},
    }
    env["MODEL_PROVIDER"] = provider_id
    env["CODEX_CONFIG"] = json.dumps(config, separators=(",", ":"))
    env["DEFAULT_AUTH_REQUEST"] = json.dumps(
        {
            "methodId": "api-key",
            "_meta": {"api-key": {"apiKey": api_key}},
        },
        separators=(",", ":"),
    )
    return env


@contextmanager
def pin_benchflow_codex_identity(
    model: str,
    reasoning_effort: str,
    *,
    rollout_class: type[Any] | None = None,
    planes_class: type[Any] | None = None,
) -> Iterator[None]:
    """Set the Codex model and reasoning effort on each ACP connection."""

    # Both connect() and connect_as() use connect_acp(). BenchFlow 0.6.3 leaves
    # currentModelId stale after set_model(), so update the session there.
    if rollout_class is None:
        try:
            from benchflow.rollout import Rollout
        except ImportError as exc:
            raise RuntimeError("BenchFlow 0.6.3 is required for Codex identity locking") from exc
        rollout_class = Rollout
    if planes_class is None:
        try:
            from benchflow.rollout_planes import DefaultRolloutPlanes
        except ImportError as exc:
            raise RuntimeError("BenchFlow 0.6.3 rollout planes are required") from exc
        planes_class = DefaultRolloutPlanes
    expected_model_id = f"{model}[{reasoning_effort}]"
    original_connect = rollout_class.connect
    original_plane_connect = planes_class.connect_acp

    async def apply_exact_identity(client: Any, session: Any, *, force: bool) -> None:
        state = getattr(session, "model_state", None)
        available = state.get("availableModels") if isinstance(state, dict) else None
        available_ids = {
            item.get("modelId")
            for item in available or []
            if isinstance(item, dict) and isinstance(item.get("modelId"), str)
        }
        if expected_model_id not in available_ids:
            raise BenchflowContractError(
                f"Codex ACP did not advertise exact model/effort {expected_model_id}"
            )
        if client is None or not callable(getattr(client, "set_model", None)):
            raise BenchflowContractError("BenchFlow rollout has no active ACP model control")
        if force or state.get("currentModelId") != expected_model_id:
            await client.set_model(expected_model_id)
        state["currentModelId"] = expected_model_id

    async def locked_plane_connect(planes: Any, *args: Any, **kwargs: Any) -> Any:
        if args:
            raise BenchflowContractError("formal ACP connection requires keyword arguments")
        if kwargs.get("agent") != "codex-acp":
            raise BenchflowContractError("formal ACP connection must use codex-acp")
        if kwargs.get("model") != model:
            raise BenchflowContractError("BenchFlow ACP connection model changed")
        neutral_kwargs = dict(kwargs)
        # codex-acp 1.1.x expects separate config values. Apply BenchFlow's
        # combined model[effort] ID through set_model() after connecting.
        neutral_kwargs["model"] = None
        neutral_kwargs["reasoning_effort"] = None
        result = await original_plane_connect(planes, **neutral_kwargs)
        if not isinstance(result, tuple) or len(result) != 4:
            raise BenchflowContractError("BenchFlow ACP connection returned an invalid result")
        client, session, _adapter, _agent_name = result
        try:
            await apply_exact_identity(client, session, force=True)
        except Exception:
            close = getattr(client, "close", None)
            if callable(close):
                with suppress(Exception):
                    await close()
            raise
        return result

    async def locked_connect(rollout: Any) -> None:
        await original_connect(rollout)
        session = getattr(rollout, "_session", None)
        client = getattr(rollout, "_acp_client", None)
        await apply_exact_identity(client, session, force=False)

    planes_class.connect_acp = locked_plane_connect
    rollout_class.connect = locked_connect
    try:
        yield
    finally:
        rollout_class.connect = original_connect
        planes_class.connect_acp = original_plane_connect


@contextmanager
def configure_benchflow_codex(
    model: str,
    reasoning_effort: str,
    *,
    rollout_class: type[Any] | None = None,
    planes_class: type[Any] | None = None,
) -> Iterator[None]:
    """Apply the configured model and reasoning effort to one BenchFlow worker."""

    with pin_benchflow_codex_identity(
        model,
        reasoning_effort,
        rollout_class=rollout_class,
        planes_class=planes_class,
    ):
        yield


def _canonical_parent_source(request: BenchflowRequest) -> dict[str, Any]:
    return {
        "type": "github",
        "repo": BENCHMARK_REPOSITORY,
        "requested_ref": BENCHMARK_TAG,
        "resolved_sha": TASK_SNAPSHOT_COMMIT,
        "path": "tasks",
        "local_path": str(request.tasks_dir),
        "dirty": False,
        "file_hashes": {},
    }


def _canonical_task_source(
    request: BenchflowRequest,
    *,
    apply_repairs: bool = True,
) -> dict[str, Any]:
    task_root = request.tasks_dir / request.task_id
    try:
        if any(path.is_symlink() for path in task_root.rglob("*")):
            raise BenchflowContractError("BenchFlow task source may not contain symlinks")
        if apply_repairs:
            file_hashes = effective_environment_file_hashes(
                task_root,
                task_id=request.task_id,
                official_task_digest=request.task_digest,
            )
        else:
            file_hashes = {
                path.relative_to(task_root).as_posix(): bytes_sha256(path.read_bytes())
                for path in sorted(task_root.rglob("*"))
                if path.is_file() and not path.is_symlink()
            }
        file_hashes = {
            relative: digest
            for relative, digest in file_hashes.items()
            if ".git" not in PurePosixPath(relative).parts
            and "__pycache__" not in PurePosixPath(relative).parts
        }
    except OSError as exc:
        raise BenchflowContractError("cannot validate BenchFlow task source") from exc
    parent = _canonical_parent_source(request)
    parent.pop("local_path")
    parent["path"] = f"tasks/{request.task_id}"
    parent["file_hashes"] = file_hashes
    return parent


def _canonical_task_sources(request: BenchflowRequest) -> tuple[dict[str, Any], ...]:
    official = _canonical_task_source(request, apply_repairs=False)
    repaired = _canonical_task_source(request, apply_repairs=True)
    return (official,) if repaired == official else (official, repaired)


def parse_native_result(
    result_path: str | Path,
    config_path: str | Path,
    *,
    request: BenchflowRequest,
) -> NativeBenchflowResult:
    """Parse only the final rollout and enforce condition-specific Skill invariants."""

    result = _read_object(Path(result_path), "result.json")
    config = _read_object(Path(config_path), "config.json")
    validate_native_result_timestamps(result)
    expected_sources = _canonical_task_sources(request)
    condition = condition_spec(request.method_id)
    expected_skill_source = "none" if condition.skill_mode == "no-skill" else "custom_runtime"
    for payload, label in ((config, "config.json"), (result, "result.json")):
        if payload.get("skill_source") != expected_skill_source:
            raise BenchflowContractError(f"{label} skill_source must be {expected_skill_source}")
        if payload.get("include_task_skills") is not False:
            raise BenchflowContractError(f"{label} include_task_skills must be false")
        if payload.get("skill_mode") != condition.skill_mode:
            raise BenchflowContractError(f"{label} skill_mode must be {condition.skill_mode}")
        if (
            payload.get("dataset_name") != BENCHMARK_NAME
            or payload.get("dataset_version") != BENCHMARK_VERSION
        ):
            raise BenchflowContractError(f"{label} dataset identity does not match")
        if payload.get("task_digest") != request.task_digest:
            raise BenchflowContractError(f"{label} task digest does not match")
        if payload.get("source") not in expected_sources:
            raise BenchflowContractError(f"{label} task source is not canonical")
    if config.get("agent") != "codex-acp":
        raise BenchflowContractError("config.json agent must be codex-acp")
    if config.get("model") != request.model or result.get("model") != request.model:
        raise BenchflowContractError("BenchFlow model does not match the request")
    if config.get("reasoning_effort") is not None:
        raise BenchflowContractError("BenchFlow reasoning_effort must remain null for codex-acp")
    if result.get("task_name") != request.task_id:
        raise BenchflowContractError("result task_name does not match")
    error = _error_channel(result, "error")
    verifier_error = _error_channel(result, "verifier_error")
    if error is None and verifier_error is None:
        verifier_error = _declared_verifier_evidence_error(
            request,
            rollout_root=Path(result_path).parent,
        )
    usage = _native_usage(
        config,
        result,
        allow_unavailable=error is not None,
    )
    reward = _reward(result.get("rewards"))
    if error is not None:
        status = "execution_failed"
        reward = None
    elif verifier_error is not None:
        status = "verifier_failed"
        reward = None
    elif reward is None:
        status = "verifier_failed"
        verifier_error = "missing or invalid verifier reward"
    else:
        status = "completed"
    rollout_name = result.get("rollout_name")
    if not isinstance(rollout_name, str) or not rollout_name:
        raise BenchflowContractError("result rollout_name is missing")
    return NativeBenchflowResult(
        status=status,
        reward=reward,
        error=error,
        verifier_error=verifier_error,
        usage=usage,
        rollout_name=rollout_name,
    )


def _declared_verifier_evidence_error(
    request: BenchflowRequest,
    *,
    rollout_root: Path,
) -> str | None:
    script = request.tasks_dir / request.task_id / "verifier" / "test.sh"
    try:
        contents = script.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return None
    if "/logs/verifier/ctrf.json" not in contents:
        return None
    report = rollout_root / "verifier" / "ctrf.json"
    if report.is_symlink() or not report.is_file():
        return "verifier did not produce its declared CTRF report"
    try:
        payload = json.loads(report.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return "verifier produced an invalid CTRF report"
    if not isinstance(payload, dict) or not isinstance(payload.get("results"), dict):
        return "verifier produced an invalid CTRF report"
    return None


def validate_native_result_timestamps(result: Mapping[str, Any]) -> tuple[datetime, datetime]:
    """Return the exact naive timestamp pair emitted by BenchFlow 0.6.3."""

    values: list[datetime] = []
    for field in ("started_at", "finished_at"):
        raw = result.get(field)
        if not isinstance(raw, str) or not raw:
            raise BenchflowContractError(f"native result {field} timestamp is missing")
        try:
            parsed = datetime.fromisoformat(raw)
        except ValueError as exc:
            raise BenchflowContractError(f"native result {field} timestamp is invalid") from exc
        if parsed.tzinfo is not None or str(parsed) != raw:
            raise BenchflowContractError(
                f"native result {field} timestamp does not match BenchFlow 0.6.3"
            )
        values.append(parsed)
    started_at, finished_at = values
    if finished_at < started_at:
        raise BenchflowContractError("native result timestamp order is invalid")
    return started_at, finished_at


def _error_channel(result: Mapping[str, Any], field: str) -> str | None:
    if field not in result:
        raise BenchflowContractError(f"result {field} field is missing")
    value = result[field]
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise BenchflowContractError(f"result {field} must be null or a non-empty string")
    return value


def _native_usage(
    config: dict[str, Any],
    result: dict[str, Any],
    *,
    allow_unavailable: bool,
) -> StageUsage:
    requested = config.get("usage_tracking")
    if (
        not isinstance(requested, dict)
        or set(requested) != {"requested"}
        or requested.get("requested") not in {"off", "required"}
    ):
        raise BenchflowContractError("config usage_tracking mode is invalid")
    requested_mode = requested["requested"]
    tracking = result.get("usage_tracking")
    tracking_fields = {
        "requested",
        "status",
        "environment",
        "endpoint_kind",
        "usage_source",
    }
    if (
        not isinstance(tracking, dict)
        or set(tracking) != tracking_fields
        or tracking.get("requested") != requested_mode
        or tracking.get("environment") != "docker"
    ):
        raise BenchflowContractError("token telemetry metadata is invalid")

    status = tracking.get("status")
    usage_source = tracking.get("usage_source")
    if requested_mode == "required":
        if tracking.get("endpoint_kind") != "host":
            raise BenchflowContractError("required token telemetry metadata is invalid")
        provider_telemetry = status == "enabled" and usage_source == "provider_response"
        unavailable_usage = (
            allow_unavailable and status == "unavailable" and usage_source == "unavailable"
        )
        if not provider_telemetry and not unavailable_usage:
            raise BenchflowContractError(
                "required token telemetry was not captured from provider_response"
            )
    else:
        if (
            tracking.get("endpoint_kind") != "none"
            or status != "off"
            or usage_source not in {"agent_native_acp", "unavailable"}
        ):
            raise BenchflowContractError("disabled token telemetry metadata is invalid")
        unavailable_usage = usage_source == "unavailable"

    agent_result = result.get("agent_result")
    metrics = result.get("final_metrics")
    required_agent_fields = {
        "n_input_tokens",
        "n_output_tokens",
        "n_cache_read_tokens",
        "n_cache_creation_tokens",
        "total_tokens",
        "cost_usd",
        "usage_source",
    }
    if (
        not isinstance(agent_result, dict)
        or not required_agent_fields.issubset(agent_result)
        or not isinstance(metrics, dict)
        or set(metrics)
        != {
            "total_prompt_tokens",
            "total_completion_tokens",
            "total_cached_tokens",
            "total_cost_usd",
        }
        or agent_result.get("usage_source") != usage_source
    ):
        raise BenchflowContractError("token telemetry payload is invalid")

    input_tokens = _nonnegative_int(agent_result.get("n_input_tokens"))
    output_tokens = _nonnegative_int(agent_result.get("n_output_tokens"))
    cached = _nonnegative_int(agent_result.get("n_cache_read_tokens"))
    cache_creation = _nonnegative_int(agent_result.get("n_cache_creation_tokens"))
    total_tokens = _nonnegative_int(agent_result.get("total_tokens"))
    if usage_source == "agent_native_acp":
        usage_details = agent_result.get("usage_details")
        if not isinstance(usage_details, dict):
            raise BenchflowContractError("native ACP usage details are invalid")
        if _nonnegative_int(usage_details.get("thought_tokens")) is None:
            raise BenchflowContractError("native ACP usage details are invalid")
    raw_cost = agent_result.get("cost_usd")
    cost = _nonnegative_float_or_none(raw_cost)
    expected_total = None
    if None not in (input_tokens, output_tokens, cached, cache_creation):
        expected_total = input_tokens + output_tokens
        if usage_source == "agent_native_acp":
            expected_total += cached + cache_creation
    if (
        input_tokens is None
        or output_tokens is None
        or cached is None
        or cache_creation is None
        or total_tokens is None
        or total_tokens != expected_total
        or (raw_cost is not None and cost is None)
        or metrics.get("total_prompt_tokens") != input_tokens
        or metrics.get("total_completion_tokens") != output_tokens
        or metrics.get("total_cached_tokens") != cached
        or metrics.get("total_cost_usd") != raw_cost
    ):
        raise BenchflowContractError("token telemetry payload is invalid")
    if unavailable_usage and (
        any((input_tokens, output_tokens, cached, cache_creation, total_tokens))
        or raw_cost is not None
    ):
        raise BenchflowContractError("unavailable telemetry must be zero usage")

    if usage_source == "agent_native_acp":
        input_tokens += cached + cache_creation

    return StageUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_input_tokens=cached,
        cache_write_input_tokens=cache_creation,
        attempts=1,
        cost_usd=cost,
    )


def _reward(value: Any) -> float | None:
    if not isinstance(value, dict):
        return None
    reward = value.get("reward")
    if (
        isinstance(reward, bool)
        or not isinstance(reward, (int, float))
        or not math.isfinite(reward)
        or not 0 <= reward <= 1
    ):
        return None
    return float(reward)


def _read_object(path: Path, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise BenchflowContractError(f"cannot read {label}: {path}") from exc
    if not isinstance(payload, dict):
        raise BenchflowContractError(f"{label} must be a JSON object")
    return payload


def _nonnegative_int(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _nonnegative_float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        return None
    return float(value)


__all__ = [
    "BenchflowContractError",
    "BenchflowRequest",
    "NativeBenchflowResult",
    "build_agent_env",
    "configure_benchflow_codex",
    "evaluation_config_kwargs",
    "parse_native_result",
    "pin_benchflow_codex_identity",
    "retry_config_kwargs",
    "validate_native_result_timestamps",
]

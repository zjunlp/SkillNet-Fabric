"""Resolved paths and runtime settings for AgentSkillOS experiments."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from skillfabric.graph.models import GraphDocument
from skillfabric.registry.scanner import scan_and_parse

from skillfabric_experiments.core.artifacts import read_json_object
from skillfabric_experiments.core.graph import inspect_graph_workspace
from skillfabric_experiments.core.retrieval import binary_embedding_identity
from skillfabric_experiments.paths import DATA_ROOT as ARTIFACT_DATA_ROOT
from skillfabric_experiments.paths import OUTPUT_ROOT

DATA_ROOT = ARTIFACT_DATA_ROOT / "agentskillos"
AGENTSKILLOS_ROOT = OUTPUT_ROOT / "agentskillos"
DEFAULT_RUNS_ROOT = AGENTSKILLOS_ROOT
DEFAULT_JUDGE_MODEL = "gpt-5.6-terra"
DEFAULT_JUDGE_REASONING_EFFORT = "medium"
DEFAULT_EXECUTOR_TIMEOUT_SECONDS = 0.0
DEFAULT_EXECUTOR_MAX_ATTEMPTS = 2
DEFAULT_EXECUTOR_RETRY_DELAY_SECONDS = 30.0
DEFAULT_PLANNER_TIMEOUT_SECONDS = 0.0

TIER_SKILL_DIRECTORIES = {
    "seeds": "skill_seeds",
    "500": "skill_top500",
    "1k": "skill_top1000",
}
TIER_GRAPH_IDS = {
    "seeds": "G_A53",
    "500": "G_A500",
    "1k": "G_A1K",
}


def default_run_id() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


@dataclass(frozen=True, slots=True)
class RunConfig:
    """Configuration for one SkillFabric AgentSkillOS run."""

    tier: str
    graph_workspace: Path
    env_file: Path
    model: str
    run_id: str = ""
    runs_root: Path = DEFAULT_RUNS_ROOT
    runtime_env: Path | None = None
    reasoning_effort: str = "medium"
    parallel: int = 1
    timeout_seconds: float = DEFAULT_EXECUTOR_TIMEOUT_SECONDS
    continue_on_error: bool = True
    max_selected_skills: int = 8
    seed_limit: int = 8
    expanded_limit: int = 100
    max_depth: int = 2
    explorer_max_turns: int = 24
    explorer_load_timeout_ms: int = 30_000
    explorer_timeout_seconds: float = 300.0
    explorer_max_attempts: int = 2
    explorer_retry_delay_seconds: float = 1.0
    planner_context_max_tokens: int = 100_000
    planner_timeout_seconds: float = DEFAULT_PLANNER_TIMEOUT_SECONDS
    planner_max_attempts: int = 2
    planner_retry_delay_seconds: float = 1.0
    executor_retries: int = DEFAULT_EXECUTOR_MAX_ATTEMPTS - 1
    executor_retry_delay_seconds: float = DEFAULT_EXECUTOR_RETRY_DELAY_SECONDS
    skill_root_path: Path | None = None
    tasks_dir_path: Path | None = None

    def __post_init__(self) -> None:
        if self.tier not in TIER_SKILL_DIRECTORIES:
            raise ValueError(f"unsupported tier: {self.tier}")
        object.__setattr__(self, "graph_workspace", self.graph_workspace.expanduser().resolve())
        object.__setattr__(self, "env_file", self.env_file.expanduser().resolve())
        object.__setattr__(self, "runs_root", self.runs_root.expanduser().resolve())
        if self.runtime_env is not None:
            object.__setattr__(self, "runtime_env", self.runtime_env.expanduser().resolve())
        if self.skill_root_path is not None:
            object.__setattr__(
                self,
                "skill_root_path",
                self.skill_root_path.expanduser().resolve(),
            )
        if self.tasks_dir_path is not None:
            object.__setattr__(
                self,
                "tasks_dir_path",
                self.tasks_dir_path.expanduser().resolve(),
            )
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be a non-empty string")
        object.__setattr__(self, "model", self.model.strip())
        resolved_run_id = self.run_id or default_run_id()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", resolved_run_id):
            raise ValueError(
                "run_id may contain only letters, numbers, dots, underscores, and hyphens"
            )
        object.__setattr__(self, "run_id", resolved_run_id)
        if not isinstance(self.reasoning_effort, str) or not self.reasoning_effort.strip():
            raise ValueError("reasoning_effort must be a non-empty string")
        object.__setattr__(self, "reasoning_effort", self.reasoning_effort.strip())
        _require_integer("parallel", self.parallel, minimum=1)
        _require_number("timeout_seconds", self.timeout_seconds, minimum=0)
        _require_integer("max_selected_skills", self.max_selected_skills, minimum=1)
        _require_integer("seed_limit", self.seed_limit, minimum=1)
        _require_integer("expanded_limit", self.expanded_limit, minimum=1)
        if self.expanded_limit < self.seed_limit:
            raise ValueError("expanded_limit must be at least seed_limit")
        _require_integer("max_depth", self.max_depth, minimum=0)
        _require_integer("explorer_max_turns", self.explorer_max_turns, minimum=1)
        _require_integer(
            "explorer_load_timeout_ms",
            self.explorer_load_timeout_ms,
            minimum=1,
        )
        _require_number(
            "explorer_timeout_seconds",
            self.explorer_timeout_seconds,
            minimum=0,
        )
        _require_integer("explorer_max_attempts", self.explorer_max_attempts, minimum=1)
        _require_number(
            "explorer_retry_delay_seconds",
            self.explorer_retry_delay_seconds,
            minimum=0,
        )
        _require_integer(
            "planner_context_max_tokens",
            self.planner_context_max_tokens,
            minimum=1,
        )
        _require_number(
            "planner_timeout_seconds",
            self.planner_timeout_seconds,
            minimum=0,
        )
        _require_integer("planner_max_attempts", self.planner_max_attempts, minimum=1)
        _require_number(
            "planner_retry_delay_seconds",
            self.planner_retry_delay_seconds,
            minimum=0,
        )
        _require_integer("executor_retries", self.executor_retries, minimum=0)
        _require_number(
            "executor_retry_delay_seconds",
            self.executor_retry_delay_seconds,
            minimum=0,
        )

    @property
    def skill_root(self) -> Path:
        return self.skill_root_path or DATA_ROOT / TIER_SKILL_DIRECTORIES[self.tier]

    @property
    def tasks_dir(self) -> Path:
        return self.tasks_dir_path or DATA_ROOT / "bench" / "tasks"

    @property
    def run_root(self) -> Path:
        return self.runs_root / self.tier / self.run_id

    @property
    def planner_model(self) -> str:
        return f"openai/responses/{self.model}"

    def validate(self) -> dict[str, Any]:
        """Validate all local inputs without making external calls."""

        required_paths = [
            self.env_file,
            self.tasks_dir,
        ]
        missing = [str(path) for path in required_paths if not path.exists()]
        if missing:
            raise FileNotFoundError("missing experiment input(s): " + ", ".join(missing))

        validation = validate_graph_workspace(
            self.tier,
            self.graph_workspace,
            skill_root=self.skill_root,
        )
        task_count = len(list(self.tasks_dir.glob("*.json")))
        if task_count == 0:
            raise ValueError("AgentSkillOS skills and tasks must both be non-empty")
        return {
            **validation,
            "tasks": task_count,
        }

    def method_config(self) -> dict[str, Any]:
        """Return SkillFabric-specific settings for the run manifest."""

        return {
            "run_id": self.run_id,
            "execution": {
                "parallel": self.parallel,
                "continue_on_error": self.continue_on_error,
                "terminal_result_policy": "immutable",
                "model": self.model,
                "reasoning_effort": self.reasoning_effort,
                "timeout_seconds": self.timeout_seconds,
                "max_attempts": self.executor_retries + 1,
                "retry_delay_seconds": self.executor_retry_delay_seconds,
            },
            "routing": {
                "max_selected_skills": self.max_selected_skills,
                "seed_limit": self.seed_limit,
                "expanded_limit": self.expanded_limit,
                "max_depth": self.max_depth,
                "explorer_max_turns": self.explorer_max_turns,
                "explorer_load_timeout_ms": self.explorer_load_timeout_ms,
                "explorer_timeout_seconds": self.explorer_timeout_seconds,
                "explorer_max_attempts": self.explorer_max_attempts,
                "explorer_retry_delay_seconds": self.explorer_retry_delay_seconds,
            },
            "planning": {
                "context_max_tokens": self.planner_context_max_tokens,
                "timeout_seconds": self.planner_timeout_seconds,
                "max_attempts": self.planner_max_attempts,
                "retry_delay_seconds": self.planner_retry_delay_seconds,
            },
        }


def validate_graph_workspace(
    tier: str,
    graph_workspace: str | Path,
    *,
    skill_root: str | Path | None = None,
) -> dict[str, Any]:
    """Validate current graph structure and its AgentSkillOS tier membership."""

    if tier not in TIER_SKILL_DIRECTORIES:
        raise ValueError(f"unsupported tier: {tier}")
    workspace = Path(graph_workspace).expanduser()
    resolved_skill_root = (
        Path(skill_root).expanduser().resolve()
        if skill_root is not None
        else (DATA_ROOT / TIER_SKILL_DIRECTORIES[tier]).resolve()
    )
    if not resolved_skill_root.is_dir():
        raise FileNotFoundError(f"tier skill root does not exist: {resolved_skill_root}")
    inspected = inspect_graph_workspace(workspace)
    # Locally built pools share the large-scale builder identifier.
    if inspected.graph not in {TIER_GRAPH_IDS[tier], "G_SR"}:
        raise ValueError(f"Graph does not match AgentSkillOS tier {tier}")
    graph_path = inspected.root / "graph" / "graph.json"
    graph = GraphDocument.from_dict(read_json_object(graph_path, label="graph document"))
    if graph.build_id != inspected.build_id:
        raise ValueError("SkillFabric graph build_id does not match status.json")
    if not graph.nodes:
        raise ValueError("SkillFabric graph has no nodes")

    skills = scan_and_parse(resolved_skill_root)
    skill_count = len(skills)
    if skill_count == 0:
        raise ValueError("AgentSkillOS skills and tasks must both be non-empty")
    if inspected.skill_count != skill_count or len(graph.nodes) != skill_count:
        raise ValueError(
            f"workspace graph has {len(graph.nodes)} nodes but tier {tier} has "
            f"{skill_count} top-level skills"
        )
    expected_nodes = {skill.id: skill.content_hash for skill in skills}
    graph_nodes = {node.id: node.content_hash for node in graph.nodes}
    if graph_nodes != expected_nodes:
        raise ValueError("SkillFabric graph skill manifest does not match the tier")
    model_id, dimension, embedded_skill_ids = binary_embedding_identity(
        inspected.root / "graph" / "embeddings.json"
    )
    if model_id != inspected.embedding_model or dimension != inspected.embedding_dimension:
        raise ValueError("SkillFabric embedding metadata is internally inconsistent")
    if set(embedded_skill_ids) != set(expected_nodes):
        raise ValueError("SkillFabric embedding Skill ids do not match the tier")

    graph_manifest = inspected.to_manifest()
    graph_manifest["graph"] = TIER_GRAPH_IDS[tier]
    return {
        "skills": skill_count,
        "build_id": inspected.build_id,
        "graph": graph_manifest,
    }


def _require_integer(name: str, value: Any, *, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        if minimum == 0:
            requirement = "a non-negative integer"
        elif minimum == 1:
            requirement = "a positive integer"
        else:
            requirement = f"an integer of at least {minimum}"
        raise ValueError(f"{name} must be {requirement}")


def _require_number(
    name: str,
    value: Any,
    *,
    minimum: float,
    inclusive: bool = True,
) -> None:
    valid = (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and (value >= minimum if inclusive else value > minimum)
    )
    if not valid:
        comparison = "at least" if inclusive else "greater than"
        raise ValueError(f"{name} must be finite and {comparison} {minimum}")

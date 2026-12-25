"""Dataset contracts and default values for SkillsBench experiments."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

BENCHMARK_NAME = "skillsbench"
BENCHMARK_VERSION = "1.1"
DATASET_ID = "skillsbench@1.1"
BENCHMARK_TAG = "v1.1"
BENCHMARK_REPOSITORY = "benchflow-ai/skillsbench"
BENCHMARK_GIT_URL = "https://github.com/benchflow-ai/skillsbench.git"
TASK_SNAPSHOT_COMMIT = "55bfe693f2a19f6b2f29aca3f54fe98b9d994668"
BENCHFLOW_COMPATIBILITY = ">=0.6.3,<0.7"
TASK_COUNT = 87
EXPECTED_REGISTRY_SHA256 = "sha256:ade4beaad3092cdbe9870f54e6a3e222e71f53be3527ec539ae002e1d6e5f6dc"
EXPECTED_ROSTER_SHA256 = "sha256:eb560c4c02da4c2a250a4dc30568a53307fdfb9e03fcac6cc3dbbd9ad6b98572"

MAX_SELECTED_SKILLS = 10
ROUTING_SEED_LIMIT = 100
ROUTING_EXPANDED_LIMIT = 1000
ROUTING_MAX_DEPTH = 2
DEFAULT_ROUTE_PARALLEL = 32
DEFAULT_EXECUTE_PARALLEL = 24
SERVER_RPM_CAPACITY = 200

TRIAL_SLOTS = (1, 2, 3)
RUN_MANIFEST_SCHEMA_VERSION = 3
RUN_MANIFEST_REQUIRED_FIELDS = frozenset(
    {"schema_version", "created_at", "identity", "lineage", "tasks"}
)
RUN_MANIFEST_SUPPORTED_FIELD_SETS = frozenset(
    {
        RUN_MANIFEST_REQUIRED_FIELDS,
        RUN_MANIFEST_REQUIRED_FIELDS | {"provenance"},
    }
)
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 2027
BOOTSTRAP_CONFIDENCE_LEVEL = 0.95


@dataclass(frozen=True, slots=True)
class RoutingLimits:
    max_selected_skills: int
    seed_limit: int
    expanded_limit: int
    max_depth: int


@dataclass(frozen=True, slots=True)
class ConditionSpec:
    condition_id: str
    selection_mode: str
    requires_corpus: bool
    requires_package_store: bool
    requires_graph: bool
    uses_planner: bool
    skill_mode: str

    def __post_init__(self) -> None:
        if self.selection_mode not in {"deterministic", "routed"}:
            raise ValueError("selection_mode must be deterministic or routed")
        if self.skill_mode not in {"no-skill", "with-skill"}:
            raise ValueError("skill_mode must be no-skill or with-skill")
        if self.skill_mode == "no-skill" and self.requires_package_store:
            raise ValueError("no-skill conditions cannot require a package store")
        if self.requires_graph and not self.requires_corpus:
            raise ValueError("graph-backed conditions must bind a candidate corpus")

    def to_dict(self) -> dict[str, Any]:
        return {
            "condition_id": self.condition_id,
            "selection_mode": self.selection_mode,
            "requires_corpus": self.requires_corpus,
            "requires_package_store": self.requires_package_store,
            "requires_graph": self.requires_graph,
            "uses_planner": self.uses_planner,
            "skill_mode": self.skill_mode,
        }


CONDITION_SPECS: Mapping[str, ConditionSpec] = MappingProxyType(
    {
        spec.condition_id: spec
        for spec in (
            ConditionSpec(
                condition_id="without_skills",
                selection_mode="deterministic",
                requires_corpus=False,
                requires_package_store=False,
                requires_graph=False,
                uses_planner=False,
                skill_mode="no-skill",
            ),
            ConditionSpec(
                condition_id="golden_skills",
                selection_mode="deterministic",
                requires_corpus=False,
                requires_package_store=True,
                requires_graph=False,
                uses_planner=False,
                skill_mode="with-skill",
            ),
            ConditionSpec(
                condition_id="skillrouter",
                selection_mode="routed",
                requires_corpus=True,
                requires_package_store=True,
                requires_graph=False,
                uses_planner=False,
                skill_mode="with-skill",
            ),
            ConditionSpec(
                condition_id="skillsvote",
                selection_mode="routed",
                requires_corpus=True,
                requires_package_store=True,
                requires_graph=False,
                uses_planner=False,
                skill_mode="with-skill",
            ),
            ConditionSpec(
                condition_id="skillfabric",
                selection_mode="routed",
                requires_corpus=True,
                requires_package_store=True,
                requires_graph=True,
                uses_planner=True,
                skill_mode="with-skill",
            ),
        )
    }
)

ROUTING_LIMITS = RoutingLimits(
    max_selected_skills=MAX_SELECTED_SKILLS,
    seed_limit=ROUTING_SEED_LIMIT,
    expanded_limit=ROUTING_EXPANDED_LIMIT,
    max_depth=ROUTING_MAX_DEPTH,
)


def condition_spec(condition_id: str) -> ConditionSpec:
    try:
        return CONDITION_SPECS[condition_id]
    except (KeyError, TypeError) as error:
        raise ValueError(f"unknown SkillsBench condition: {condition_id}") from error

"""Snapshot-backed SkillFabric facade for AgentSkillOS Wiki ablations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from skillfabric.router.config import RouterConfig
from skillfabric.router.models import RouteResult
from skillfabric.router.traces import _create_trace_dir, _new_trace_id
from skillfabric.runtime.defaults import default_router_options
from skillfabric.storage import Workspace, atomic_write_text
from skillfabric.wiki.explorer.validation import route_from_skill_package

from skillfabric_experiments.agentskillos.ablation.explorer import (
    _tool_call_count,
    explore_ablation_wiki,
)
from skillfabric_experiments.agentskillos.ablation.prompting import build_ablation_prompt
from skillfabric_experiments.agentskillos.ablation.protocol import (
    ABLATION_PROTOCOL_VERSION,
    AblationVariant,
    candidate_ids,
    channel_policy,
    project_bundle,
)
from skillfabric_experiments.agentskillos.ablation.snapshots import BundleSnapshot
from skillfabric_experiments.agentskillos.ablation.wiki import (
    evidence_closure,
    materialize_ablation_wiki,
)
from skillfabric_experiments.core.artifacts import canonical_json_sha256
from skillfabric_experiments.core.fabric import AgentSkillOSFabric, selection_bundle


class AblationFabric(AgentSkillOSFabric):
    """Route one task from an immutable localization snapshot."""

    def __init__(
        self,
        *,
        workspace: Workspace | str | Path,
        bundle_snapshot: BundleSnapshot,
        variant: AblationVariant | str,
        env_file: str | Path = ".env",
    ) -> None:
        super().__init__(workspace=workspace, env_file=env_file)
        self.bundle_snapshot = bundle_snapshot
        self.variant = AblationVariant(variant)

    def route(
        self,
        query: str,
        *,
        explorer_backend: Any | None = None,
        **overrides: Any,
    ) -> RouteResult:
        defaults = default_router_options()
        sdk_runtime = overrides.pop("sdk_runtime", None)
        required_selected_skills = overrides.pop("required_selected_skills", None)
        config = RouterConfig(
            workspace=self.workspace.root,
            query=query,
            env_file=overrides.pop("env_file", self.env_file),
            max_selected_skills=overrides.pop("max_selected_skills", defaults.max_selected_skills),
            seed_limit=overrides.pop("seed_limit", defaults.seed_limit),
            expanded_limit=overrides.pop("expanded_limit", defaults.expanded_limit),
            max_depth=overrides.pop("max_depth", defaults.max_depth),
            trace_id=overrides.pop("trace_id", None),
            explorer_model=overrides.pop("explorer_model", None),
            explorer_reasoning_effort=overrides.pop("explorer_reasoning_effort", None),
            explorer_max_turns=overrides.pop("explorer_max_turns", defaults.explorer_max_turns),
            explorer_load_timeout_ms=overrides.pop(
                "explorer_load_timeout_ms", defaults.explorer_load_timeout_ms
            ),
            explorer_timeout_seconds=overrides.pop(
                "explorer_timeout_seconds", defaults.explorer_timeout_seconds
            ),
            explorer_max_attempts=overrides.pop(
                "explorer_max_attempts", defaults.explorer_max_attempts
            ),
            explorer_retry_delay_seconds=overrides.pop(
                "explorer_retry_delay_seconds", defaults.explorer_retry_delay_seconds
            ),
        )
        if overrides:
            raise TypeError(f"unsupported route option(s): {', '.join(sorted(overrides))}")
        if sdk_runtime is not None and explorer_backend is not None:
            raise TypeError("sdk_runtime and explorer_backend cannot be used together")
        self._validate_snapshot(config)
        self.workspace.ensure()
        trace_id = config.trace_id or _new_trace_id(config.query)
        trace_dir = _create_trace_dir(self.workspace.runs_dir, trace_id)
        atomic_write_text(
            trace_dir / "query.json",
            json.dumps({"query": config.query}, ensure_ascii=False, indent=2) + "\n",
        )
        projected = project_bundle(self.bundle_snapshot.bundle, self.variant)
        task_wiki = materialize_ablation_wiki(
            self.workspace,
            projected,
            variant=self.variant,
            trace_dir=trace_dir,
        )
        explorer_run = explore_ablation_wiki(
            variant=self.variant,
            query=config.query,
            task_wiki_root=task_wiki.root,
            trace_dir=trace_dir,
            sdk_runtime=sdk_runtime,
            backend=explorer_backend,
            env_file=config.env_file,
            max_selected_skills=config.max_selected_skills,
            required_selected_skills=required_selected_skills,
            max_attempts=config.explorer_max_attempts,
            retry_delay_seconds=config.explorer_retry_delay_seconds,
            model=config.explorer_model,
            reasoning_effort=config.explorer_reasoning_effort,
            max_turns=config.explorer_max_turns,
            load_timeout_ms=config.explorer_load_timeout_ms,
            execution_timeout_seconds=config.explorer_timeout_seconds,
        )
        if not explorer_run.validation.valid:
            raise ValueError("; ".join(explorer_run.validation.errors) or "invalid SkillPackage")
        result = route_from_skill_package(
            explorer_run.package,
            selection_bundle(projected),
        )
        atomic_write_text(
            trace_dir / "route.json",
            json.dumps(result.to_dict(), ensure_ascii=False, indent=2) + "\n",
        )
        self._write_analysis(trace_dir, task_wiki.root, config, projected)
        return result

    def _validate_snapshot(self, config: RouterConfig) -> None:
        if config.query != self.bundle_snapshot.query:
            raise ValueError("route query does not match the bundle task prompt")
        routing = {
            "seed_limit": config.seed_limit,
            "expanded_limit": config.expanded_limit,
            "max_depth": config.max_depth,
        }
        if routing != self.bundle_snapshot.routing:
            raise ValueError("routing configuration does not match the bundle snapshot")

    def _write_analysis(
        self,
        trace_dir: Path,
        wiki_root: Path,
        config: RouterConfig,
        projected: Any,
    ) -> None:
        tool_calls = _explorer_tool_calls(trace_dir)
        prompt = build_ablation_prompt(
            query=config.query,
            task_wiki_root=wiki_root,
            variant=self.variant,
            max_selected_skills=config.max_selected_skills,
        )
        base = (
            projected
            if self.variant is AblationVariant.NO_GRAPH_EXPANSION
            else self.bundle_snapshot.bundle
        )
        payload = {
            "schema_version": 1,
            "protocol_version": ABLATION_PROTOCOL_VERSION,
            "variant": self.variant.value,
            "bundle_sha256": self.bundle_snapshot.bundle_sha256,
            "channels": channel_policy(self.variant).to_dict(),
            "prompt_fingerprint": prompt.prompt_fingerprint,
            "actual_prompt_sha256": prompt.actual_prompt_sha256,
            "evidence_closure_sha256": evidence_closure(wiki_root).sha256,
            "tool_budget": prompt.tool_budget,
            "tool_calls": tool_calls,
            "primary_count": len(base.selected_skills),
            "alternative_count": len(base.alternatives),
            "wiki_skill_count": len(candidate_ids(projected)),
            "candidate_ids_sha256": canonical_json_sha256(list(candidate_ids(projected))),
        }
        atomic_write_text(
            trace_dir / "analysis.json",
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        )


def _explorer_tool_calls(trace_dir: Path) -> int | None:
    path = trace_dir / "explorer" / "usage.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("cannot read Explorer usage for analysis audit") from exc
    if not isinstance(payload, dict):
        raise ValueError("Explorer usage for analysis audit must be an object")
    attempts = payload.get("attempts")
    if isinstance(attempts, list):
        if not attempts:
            return None
        values: list[int] = []
        missing_value = False
        for attempt in attempts:
            if not isinstance(attempt, dict):
                return None
            value = attempt.get("tool_calls")
            if value is None:
                missing_value = True
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                return None
            values.append(value)
        if missing_value:
            attempts_dir = path.parent / "attempts"
            attempt_dirs = sorted(
                candidate for candidate in attempts_dir.glob("attempt-*") if candidate.is_dir()
            )
            if len(attempt_dirs) != len(attempts) or any(
                not (candidate / "agent_events.jsonl").is_file() for candidate in attempt_dirs
            ):
                return None
            return sum(_tool_call_count(candidate) for candidate in attempt_dirs)
        return sum(values)
    value = payload.get("tool_calls")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("Explorer tool_calls for analysis audit must be a non-negative integer")
    return value


__all__ = ["AblationFabric"]

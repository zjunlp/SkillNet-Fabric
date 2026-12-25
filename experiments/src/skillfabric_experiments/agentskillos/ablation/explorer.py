"""Explorer validation and SDK options for channel-restricted Wikis."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from skillfabric.storage import atomic_write_text
from skillfabric.wiki.explorer import agent as explorer_agent
from skillfabric.wiki.explorer.agent import WikiExplorerRun
from skillfabric.wiki.explorer.backends.claude_code import (
    _build_claude_agent_options,
    _load_sdk_runtime,
    _payload_from_result_message,
    _run_sdk_query_sync,
    _safe_error_text,
    _sdk_env,
)
from skillfabric.wiki.explorer.skill_package import SkillPackage
from skillfabric.wiki.explorer.validation import SkillPackageValidationResult

from skillfabric_experiments.agentskillos.ablation.prompting import build_ablation_prompt
from skillfabric_experiments.agentskillos.ablation.protocol import AblationVariant, channel_policy

_MANIFEST_FIELDS = {
    "schema_version",
    "query",
    "skills",
    "relations_path",
    "alternatives_path",
}
_SKILL_FIELDS = {
    "skill_id",
    "name",
    "description",
    "selectable",
    "card_path",
    "source_path",
}


def _validate_required_selected_skills(
    required_selected_skills: int | None,
    *,
    max_selected_skills: int,
) -> None:
    if (
        isinstance(max_selected_skills, bool)
        or not isinstance(max_selected_skills, int)
        or max_selected_skills < 0
    ):
        raise ValueError("max_selected_skills must be a non-negative integer")
    if required_selected_skills is None:
        return
    if (
        isinstance(required_selected_skills, bool)
        or not isinstance(required_selected_skills, int)
        or required_selected_skills < 0
    ):
        raise ValueError("required_selected_skills must be a non-negative integer when provided")
    if required_selected_skills > max_selected_skills:
        raise ValueError("required_selected_skills must not exceed max_selected_skills")


class _RetryableAblationValidationError(ValueError):
    __skillfabric_recoverable_route_failure__ = True


@dataclass(slots=True)
class AblationClaudeExplorerBackend:
    """Claude SDK backend whose visible evidence is fixed by one ablation variant."""

    variant: AblationVariant | str
    env_file: str | Path = ".env"
    max_selected_skills: int = 8
    model: str | None = None
    sdk_runtime: Any | None = None
    max_turns: int = 24
    load_timeout_ms: int = 30_000
    execution_timeout_seconds: float = 300.0
    reasoning_effort: str | None = None

    def __post_init__(self) -> None:
        self.variant = AblationVariant(self.variant)
        if (
            isinstance(self.max_selected_skills, bool)
            or not isinstance(self.max_selected_skills, int)
            or self.max_selected_skills < 1
        ):
            raise ValueError("max_selected_skills must be a positive integer")
        if (
            isinstance(self.max_turns, bool)
            or not isinstance(self.max_turns, int)
            or self.max_turns < 1
        ):
            raise ValueError("max_turns must be a positive integer")
        timeout = self.execution_timeout_seconds
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout < 0
        ):
            raise ValueError("execution_timeout_seconds must be finite and non-negative")

    def explore(
        self,
        *,
        query: str,
        task_wiki_root: Path,
        trace_dir: Path,
    ) -> SkillPackage:
        root = task_wiki_root.resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"task_wiki root does not exist: {root}")
        cc_dir = trace_dir / "explorer"
        cc_dir.mkdir(parents=True, exist_ok=True)
        prompt = build_ablation_prompt(
            query=query,
            task_wiki_root=root,
            variant=self.variant,
            max_selected_skills=self.max_selected_skills,
        )
        atomic_write_text(cc_dir / "prompt.system.md", prompt.system_prompt)
        atomic_write_text(cc_dir / "prompt.user.md", prompt.user_prompt)
        atomic_write_text(
            cc_dir / "prompt_contract.json",
            json.dumps(
                {
                    "prompt_id": prompt.prompt_id,
                    "prompt_fingerprint": prompt.prompt_fingerprint,
                    "actual_prompt_sha256": prompt.actual_prompt_sha256,
                    "evidence_closure_sha256": prompt.evidence_closure_sha256,
                },
                indent=2,
            )
            + "\n",
        )
        atomic_write_text(
            cc_dir / "prompt_context.json",
            json.dumps(
                {
                    "query": query,
                    "task_wiki_root": ".",
                    "max_selected_skills": self.max_selected_skills,
                    "allowed_tools": list(prompt.allowed_tools),
                    "tool_budget": prompt.tool_budget,
                    "evidence_closure_sha256": prompt.evidence_closure_sha256,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
        )
        try:
            runtime = self.sdk_runtime or _load_sdk_runtime()
            options = _build_claude_agent_options(
                runtime,
                system_prompt=prompt.system_prompt,
                cwd=root,
                model=self.model,
                read_roots=[root],
                env=_sdk_env(
                    self.env_file,
                    model=self.model,
                    reasoning_effort=self.reasoning_effort,
                ),
                event_dir=cc_dir,
                max_turns=self.max_turns,
                load_timeout_ms=self.load_timeout_ms,
                tool_budget=prompt.tool_budget,
            )
            result = _run_sdk_query_sync(
                runtime,
                prompt=prompt.user_prompt,
                options=options,
                event_dir=cc_dir,
                timeout_seconds=self.execution_timeout_seconds,
            )
            package = SkillPackage.from_dict(_payload_from_result_message(result))
            usage = _sdk_usage(result)
            usage["tool_calls"] = _tool_call_count(cc_dir)
            atomic_write_text(
                cc_dir / "skill_package.json",
                json.dumps(package.to_dict(), ensure_ascii=False, indent=2) + "\n",
            )
            atomic_write_text(
                cc_dir / "usage.json",
                json.dumps(usage, ensure_ascii=False, indent=2) + "\n",
            )
            return package
        except Exception as exc:
            atomic_write_text(
                cc_dir / "error.json",
                json.dumps(
                    {"error_type": type(exc).__name__, "error": _safe_error_text(str(exc))},
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
            )
            raise


def _sdk_usage(message: Any) -> dict[str, Any]:
    usage = getattr(message, "usage", None)
    if not isinstance(usage, dict):
        usage = {}
    return {
        "duration_ms": getattr(message, "duration_ms", 0) or 0,
        "total_cost_usd": getattr(message, "total_cost_usd", 0.0) or 0.0,
        "input_tokens": usage.get("input_tokens", 0) or 0,
        "output_tokens": usage.get("output_tokens", 0) or 0,
        "cache_creation_input_tokens": usage.get("cache_creation_input_tokens", 0) or 0,
        "cache_read_input_tokens": usage.get("cache_read_input_tokens", 0) or 0,
        "num_turns": getattr(message, "num_turns", 0) or 0,
        "is_error": bool(getattr(message, "is_error", False)),
        "subtype": getattr(message, "subtype", "") or "",
    }


def validate_ablation_skill_package(
    package: SkillPackage,
    task_wiki_root: str | Path,
    *,
    variant: AblationVariant | str,
    max_selected_skills: int = 8,
    required_selected_skills: int | None = None,
) -> SkillPackageValidationResult:
    """Validate a package against the channels physically present in an analysis Wiki."""

    _validate_required_selected_skills(
        required_selected_skills,
        max_selected_skills=max_selected_skills,
    )
    resolved = AblationVariant(variant)
    root = Path(task_wiki_root).resolve()
    manifest = _load_manifest(root)
    policy = channel_policy(resolved)
    _validate_manifest_channels(manifest, policy.cards, policy.sources, policy.relations)
    skills = {row["skill_id"]: row for row in manifest["skills"]}
    errors: list[str] = []
    selected_ids = [selected.skill_id for selected in package.selected_skills]
    if len(selected_ids) > max_selected_skills:
        errors.append(
            f"selected skill count {len(selected_ids)} exceeds max_selected_skills={max_selected_skills}"
        )
    if required_selected_skills is not None and len(selected_ids) != required_selected_skills:
        errors.append(
            f"selected skill count {len(selected_ids)} differs from "
            f"required_selected_skills={required_selected_skills}"
        )
    if len(set(selected_ids)) != len(selected_ids):
        errors.append("selected_skills contains duplicate skill ids")

    pages_read = list(package.wiki_pages_read)
    if len(set(pages_read)) != len(pages_read):
        errors.append("wiki_pages_read contains duplicate paths")
    for path in pages_read:
        error = _evidence_path_error(root, path, cards=policy.cards, sources=policy.sources)
        if error:
            errors.append(error)
    pages_read_set = set(pages_read)

    for selected in package.selected_skills:
        row = skills.get(selected.skill_id)
        if row is None:
            errors.append(f"selected skill not in task_wiki manifest: {selected.skill_id}")
            continue
        if not row["selectable"]:
            errors.append(f"selected skill is not selectable: {selected.skill_id}")
        own_paths = {
            path
            for path in (row["card_path"], row["source_path"])
            if isinstance(path, str) and path
        }
        cited_paths = {evidence.path for evidence in selected.evidence}
        if not selected.evidence:
            errors.append(f"selected skill has no evidence: {selected.skill_id}")
        for evidence in selected.evidence:
            error = _evidence_path_error(
                root,
                evidence.path,
                cards=policy.cards,
                sources=policy.sources,
            )
            if error:
                errors.append(error)
            if evidence.path not in pages_read_set:
                errors.append(
                    f"selected skill evidence was not declared in wiki_pages_read: {evidence.path}"
                )
        if own_paths.isdisjoint(cited_paths):
            errors.append(
                f"selected skill evidence must cite its own available page: {selected.skill_id}"
            )

    near_miss_ids: set[str] = set()
    selected_set = set(selected_ids)
    for near_miss in package.near_misses:
        if near_miss.skill_id in near_miss_ids:
            errors.append(f"near_misses contains duplicate skill id: {near_miss.skill_id}")
        near_miss_ids.add(near_miss.skill_id)
        if near_miss.skill_id not in skills:
            errors.append(f"near miss not in task_wiki manifest: {near_miss.skill_id}")
        if near_miss.skill_id in selected_set:
            errors.append(f"near miss is also selected: {near_miss.skill_id}")
    if not selected_ids and not package.coverage_gaps:
        errors.append("empty selected_skills requires at least one explicit coverage gap")
    return SkillPackageValidationResult(valid=not errors, errors=tuple(errors))


def explore_ablation_wiki(
    *,
    variant: AblationVariant | str,
    query: str,
    task_wiki_root: Path,
    trace_dir: Path,
    backend: Any | None = None,
    sdk_runtime: Any | None = None,
    env_file: str | Path = ".env",
    max_selected_skills: int = 8,
    required_selected_skills: int | None = None,
    max_attempts: int = 2,
    retry_delay_seconds: float = 1.0,
    model: str | None = None,
    reasoning_effort: str | None = None,
    max_turns: int = 24,
    load_timeout_ms: int = 30_000,
    execution_timeout_seconds: float = 300.0,
) -> WikiExplorerRun:
    """Run bounded retries while validating against the projected Wiki channels."""

    resolved = AblationVariant(variant)
    if backend is not None and sdk_runtime is not None:
        raise TypeError("sdk_runtime and backend cannot be used together")
    if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts < 1:
        raise ValueError("max_attempts must be a positive integer")
    root = task_wiki_root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"task_wiki root does not exist: {root}")
    resolved_backend = backend or AblationClaudeExplorerBackend(
        variant=resolved,
        env_file=env_file,
        max_selected_skills=max_selected_skills,
        model=model,
        sdk_runtime=sdk_runtime,
        max_turns=max_turns,
        load_timeout_ms=load_timeout_ms,
        execution_timeout_seconds=execution_timeout_seconds,
        reasoning_effort=reasoning_effort,
    )
    cc_dir = trace_dir / "explorer"
    attempts_root = trace_dir / ".explorer_attempts"
    if cc_dir.exists() or attempts_root.exists():
        raise FileExistsError("explorer trace already contains attempt artifacts")
    attempts_root.mkdir(parents=True, exist_ok=False)
    records: list[dict[str, Any]] = []
    winner: int | None = None
    terminal_error: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        attempt_dir = attempts_root / f"attempt-{attempt:02d}"
        attempt_trace = trace_dir / f".explorer_run-{attempt:02d}"
        attempt_trace.mkdir(parents=True, exist_ok=False)
        package: SkillPackage | None = None
        validation: SkillPackageValidationResult | None = None
        started = time.monotonic()
        try:
            package = resolved_backend.explore(
                query=query,
                task_wiki_root=root,
                trace_dir=attempt_trace,
            )
            validation = validate_ablation_skill_package(
                package,
                root,
                variant=resolved,
                max_selected_skills=max_selected_skills,
                required_selected_skills=required_selected_skills,
            )
            if validation.valid:
                winner = attempt
                terminal_error = None
            else:
                terminal_error = _RetryableAblationValidationError(
                    "; ".join(validation.errors) or "invalid SkillPackage"
                )
        except Exception as exc:  # noqa: BLE001 - one bounded route retry policy.
            terminal_error = exc
        finally:
            explorer_agent._archive_attempt(
                attempt_trace,
                attempt_dir,
                package=package,
                validation=validation,
                error=terminal_error,
                started=started,
                trace_root=trace_dir,
                redaction_roots=(root, trace_dir.resolve(), Path(env_file).expanduser().resolve()),
            )
        record = explorer_agent._load_attempt_record(attempt_dir, trace_root=trace_dir)
        records.append(record)
        if winner is not None:
            break
        if terminal_error is None:
            terminal_error = RuntimeError("explorer attempt ended without a result")
        if (
            record.get("unmetered_attempt")
            or attempt == max_attempts
            or not explorer_agent._retryable_explorer_error(terminal_error)
        ):
            break
        if retry_delay_seconds:
            time.sleep(retry_delay_seconds)
    explorer_agent._publish_explorer_closure(trace_dir, attempt_records=records, winner=winner)
    atomic_write_text(
        cc_dir / "attempts.json",
        json.dumps(
            {"schema_version": 1, "accepted_attempt": winner, "attempts": records},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
    )
    if winner is None:
        raise terminal_error or RuntimeError("explorer retry loop ended without a result")
    package = SkillPackage.from_dict(
        json.loads((cc_dir / "skill_package.json").read_text(encoding="utf-8"))
    )
    validation_payload = json.loads((cc_dir / "validation.json").read_text(encoding="utf-8"))
    validation = SkillPackageValidationResult(
        valid=validation_payload["valid"],
        errors=tuple(validation_payload["errors"]),
    )
    return WikiExplorerRun(package=package, validation=validation)


def _tool_call_count(directory: Path) -> int:
    path = directory / "agent_events.jsonl"
    if not path.is_file():
        return 0
    count = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if payload.get("event") == "sdk:tool_allowed":
            count += 1
    return count


def _load_manifest(root: Path) -> dict[str, Any]:
    path = root / "manifest.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read analysis Wiki manifest: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError("analysis Wiki manifest must use the canonical v1 fields")
    if (
        set(payload) != _MANIFEST_FIELDS
        or payload.get("schema_version") != 1
        or not isinstance(payload.get("skills"), list)
    ):
        raise ValueError("analysis Wiki manifest must use the canonical v1 fields")
    seen: set[str] = set()
    for index, row in enumerate(payload["skills"]):
        if not isinstance(row, dict) or set(row) != _SKILL_FIELDS:
            raise ValueError(f"analysis Wiki manifest skills[{index}] has invalid fields")
        skill_id = row.get("skill_id")
        if not isinstance(skill_id, str) or not skill_id or skill_id in seen:
            raise ValueError(f"analysis Wiki manifest skills[{index}] has invalid skill_id")
        seen.add(skill_id)
        if not isinstance(row.get("selectable"), bool):
            raise ValueError(f"analysis Wiki manifest skills[{index}] has invalid selectable")
        for field in ("card_path", "source_path"):
            if row[field] is not None and (not isinstance(row[field], str) or not row[field]):
                raise ValueError(f"analysis Wiki manifest skills[{index}] has invalid {field}")
    return payload


def _validate_manifest_channels(
    manifest: dict[str, Any],
    cards: bool,
    sources: bool,
    relations: bool,
) -> None:
    if any(bool(row["card_path"]) != cards for row in manifest["skills"]):
        raise ValueError("analysis Wiki manifest does not match the card channel policy")
    if any(bool(row["source_path"]) != sources for row in manifest["skills"]):
        raise ValueError("analysis Wiki manifest does not match the source channel policy")
    relation_fields = bool(manifest["relations_path"]) and bool(manifest["alternatives_path"])
    if relation_fields != relations:
        raise ValueError("analysis Wiki manifest does not match the relation channel policy")


def _evidence_path_error(root: Path, relative: str, *, cards: bool, sources: bool) -> str | None:
    path = Path(relative)
    if path.is_absolute() or not relative:
        return f"evidence path must be relative to task_wiki: {relative}"
    normalized = path.as_posix().removeprefix("./")
    if normalized.startswith("skills/cards/") and not cards:
        return f"evidence path uses a disabled Wiki channel: {relative}"
    if normalized.startswith("skills/sources/") and not sources:
        return f"evidence path uses a disabled Wiki channel: {relative}"
    candidate = (root / normalized).resolve()
    if not candidate.is_relative_to(root):
        return f"evidence path escapes task_wiki: {relative}"
    if not candidate.is_file():
        return f"evidence path is missing: {relative}"
    return None


__all__ = [
    "AblationClaudeExplorerBackend",
    "explore_ablation_wiki",
    "validate_ablation_skill_package",
]

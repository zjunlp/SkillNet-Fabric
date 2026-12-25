"""Claude Agent SDK executor used by the AgentSkillOS harness."""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from skillfabric.runtime.sdk_env import build_claude_code_sdk_env

EXECUTION_TOOLS = ["Bash", "Read", "Write", "Glob", "Grep", "Edit"]
DISALLOWED_TOOLS = ["WebSearch", "WebFetch", "AskUserQuestion"]
JUDGE_TOOLS = ["Bash", "Read", "Glob", "Grep"]


@dataclass(frozen=True, slots=True)
class SdkExecutionResult:
    status: str
    error: str | None = None
    metrics: dict[str, Any] | None = None
    error_class: str | None = None


async def query_judge(
    prompt: str,
    system: str = "",
    cwd: str | None = None,
    model: str | None = None,
    max_turns: int = 50,
    sdk_runtime: Any = None,
    require_success_result: bool = False,
    **_kwargs: Any,
) -> str:
    """Run the official Judge prompt with root-safe Claude Code permissions."""

    try:
        from claude_agent_sdk import (
            AssistantMessage,
            ClaudeAgentOptions,
            ResultMessage,
            TextBlock,
            query,
        )
    except ImportError as exc:
        raise RuntimeError("claude-agent-sdk is required to run the AgentSkillOS Judge") from exc

    if sdk_runtime is not None:
        query = sdk_runtime.query

    full_prompt = f"{system}\n\n{prompt}" if system else prompt
    full_prompt = full_prompt.replace("\x00", "")
    option_values: dict[str, Any] = {
        "allowed_tools": JUDGE_TOOLS,
        "permission_mode": "default",
        "max_turns": max_turns,
        "max_buffer_size": 10 * 1024 * 1024,
    }
    if cwd:
        option_values["cwd"] = cwd
    if model:
        option_values["model"] = model

    text_parts: list[str] = []
    result_text = ""
    result_received = False
    try:
        async for message in query(
            prompt=full_prompt,
            options=ClaudeAgentOptions(**option_values),
        ):
            if isinstance(message, AssistantMessage):
                text_parts.extend(
                    block.text for block in message.content if isinstance(block, TextBlock)
                )
            elif isinstance(message, ResultMessage):
                result_received = True
                if require_success_result and message.is_error:
                    raise RuntimeError("judge returned an error ResultMessage")
                if message.result:
                    result_text = message.result
    except Exception as exc:
        stderr_info = ""
        current: BaseException | None = exc
        while current is not None:
            stderr = getattr(current, "stderr", None)
            if stderr:
                stderr_info = f" | stderr: {stderr}"
                break
            current = current.__cause__ or current.__context__
        raise RuntimeError(f"{exc} (prompt length: {len(full_prompt)} chars){stderr_info}") from exc

    if require_success_result and not result_received:
        raise RuntimeError("judge ended without a ResultMessage")
    return result_text or "\n".join(text_parts)


def execute_prompt(
    prompt: str,
    *,
    execution_root: str | Path,
    log_path: str | Path,
    env_file: str | Path,
    runtime_env: str | Path | None,
    session_id: str,
    selected_skills: list[str],
    timeout_seconds: float,
    model: str | None = None,
    reasoning_effort: str = "medium",
    sdk_runtime: Any = None,
    require_success_result: bool = False,
) -> SdkExecutionResult:
    env = build_claude_code_sdk_env(
        env_file,
        runtime_env_path=runtime_env,
        model=model,
        reasoning_effort=reasoning_effort,
    )
    resolved_model = model or env.get("ANTHROPIC_MODEL")
    if not resolved_model:
        raise ValueError(
            "executor model is not configured; set MODEL in the env file or pass --model"
        )
    return asyncio.run(
        _execute_prompt(
            prompt,
            execution_root=Path(execution_root),
            log_path=Path(log_path),
            env=env,
            session_id=session_id,
            selected_skills=selected_skills,
            timeout_seconds=timeout_seconds,
            model=resolved_model,
            reasoning_effort=reasoning_effort,
            sdk_runtime=sdk_runtime,
            require_success_result=require_success_result,
        )
    )


async def _execute_prompt(
    prompt: str,
    *,
    execution_root: Path,
    log_path: Path,
    env: dict[str, str],
    session_id: str,
    selected_skills: list[str],
    timeout_seconds: float,
    model: str,
    reasoning_effort: str,
    sdk_runtime: Any = None,
    require_success_result: bool = False,
) -> SdkExecutionResult:
    try:
        from claude_agent_sdk import (
            AssistantMessage,
            ClaudeAgentOptions,
            ClaudeSDKClient,
            ResultMessage,
            TextBlock,
            ToolUseBlock,
        )
    except ImportError as exc:
        raise RuntimeError("claude-agent-sdk is required to execute AgentSkillOS tasks") from exc

    if sdk_runtime is not None:
        ClaudeSDKClient = sdk_runtime.ClaudeSDKClient

    execution_root.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    metrics: dict[str, Any] | None = None
    result_api_status: int | None = None

    def log(event: str, payload: Any) -> None:
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {"event": event, "payload": _public_log_value(payload, execution_root)},
                    ensure_ascii=False,
                )
                + "\n"
            )

    options = ClaudeAgentOptions(
        allowed_tools=EXECUTION_TOOLS,
        disallowed_tools=DISALLOWED_TOOLS,
        setting_sources=["project"],
        skills=selected_skills,
        permission_mode="default",
        cwd=str(execution_root),
        max_buffer_size=10 * 1024 * 1024,
        model=model,
        env=env,
        effort=reasoning_effort or None,
    )
    client = ClaudeSDKClient(options)
    try:

        async def run_session() -> None:
            nonlocal metrics, result_api_status
            await client.connect()
            log(
                "session",
                {"id": session_id, "model": model, "reasoning_effort": reasoning_effort},
            )
            await client.query(prompt, session_id=session_id)
            async for message in client.receive_messages():
                if isinstance(message, AssistantMessage):
                    for block in message.content:
                        if isinstance(block, TextBlock):
                            log("assistant", block.text)
                        elif isinstance(block, ToolUseBlock):
                            event = {"tool": block.name, "input": block.input}
                            log("tool", event)
                elif isinstance(message, ResultMessage):
                    metrics = _result_metrics(message)
                    status = getattr(message, "api_error_status", None)
                    result_api_status = status if isinstance(status, int) else None
                    log("result", metrics)
                    break

        if timeout_seconds > 0:
            await asyncio.wait_for(run_session(), timeout=timeout_seconds)
        else:
            await run_session()
        if metrics is None:
            return SdkExecutionResult(
                status="failed",
                error="Claude Agent SDK session ended without a result message",
                error_class="SdkMissingResultError",
            )
        if require_success_result and metrics.get("is_error"):
            error_class = "SdkResultError"
            if result_api_status == 429:
                error_class = "RateLimitError"
            elif result_api_status is not None and result_api_status >= 500:
                error_class = "InternalServerError"
            elif result_api_status == 401:
                error_class = "AuthenticationError"
            elif result_api_status == 403:
                error_class = "PermissionDeniedError"
            return SdkExecutionResult(
                status="failed",
                error="executor returned an error ResultMessage",
                metrics=metrics,
                error_class=error_class,
            )
        return SdkExecutionResult(
            status="completed",
            metrics=metrics,
        )
    except TimeoutError:
        error = f"Claude Agent SDK execution exceeded {timeout_seconds} seconds"
        log("error", error)
        return SdkExecutionResult(
            status="failed",
            error=error,
            metrics=metrics,
            error_class="TimeoutError",
        )
    except Exception as exc:  # noqa: BLE001 - task failures must be persisted for the run.
        error = _sanitize_log_text(f"{type(exc).__name__}: {exc}", execution_root)
        log("error", error)
        return SdkExecutionResult(
            status="failed",
            error=error,
            metrics=metrics,
            error_class=type(exc).__name__,
        )
    finally:
        try:
            await client.disconnect()
        except Exception as exc:  # noqa: BLE001 - cleanup must not replace the execution result.
            log("cleanup_error", f"{type(exc).__name__}: {exc}")


def _public_log_value(value: Any, workspace: Path) -> Any:
    if isinstance(value, str):
        return _sanitize_log_text(value, workspace)
    if isinstance(value, dict):
        return {
            str(key): (
                "[redacted]" if _is_secret_key(str(key)) else _public_log_value(item, workspace)
            )
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_public_log_value(item, workspace) for item in value]
    return value


def _sanitize_log_text(value: str, workspace: Path) -> str:
    text = value.replace(str(workspace.resolve()), ".").replace(str(Path.home()), "~")
    return redact_credentials(text)


def redact_credentials(value: str) -> str:
    """Remove common credentials while preserving enough context for diagnosis."""

    text = value
    text = re.sub(r"(?i)\bsk-[a-z0-9._-]+", "[redacted]", text)
    text = re.sub(
        r"(?i)(\bAuthorization\s*:\s*Bearer\s+)[^\s\"']+",
        r"\1[redacted]",
        text,
    )
    text = re.sub(
        r"(?i)(\bBearer\s+)[^\s\"']+",
        r"\1[redacted]",
        text,
    )
    text = re.sub(
        r"(?i)(--(?:api[-_]?key|token|secret|password)(?:=|\s+))[^\s\"']+",
        r"\1[redacted]",
        text,
    )
    return re.sub(
        r"(?i)([\"']?[A-Za-z0-9_-]*(?:api[-_]?key|token|secret|password)"
        r"[\"']?\s*[:=]\s*[\"']?)[^\s\"',}]+",
        r"\1[redacted]",
        text,
    )


def _is_secret_key(value: str) -> bool:
    normalized = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    parts = normalized.split("_")
    return normalized == "authorization" or any(
        part in {"key", "token", "secret", "password"} for part in parts
    )


def _result_metrics(message: Any) -> dict[str, Any]:
    usage = getattr(message, "usage", None)
    usage = usage if isinstance(usage, dict) else {}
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

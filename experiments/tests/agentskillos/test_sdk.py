from __future__ import annotations

import asyncio
import json
import sys
import types
from pathlib import Path
from unittest.mock import patch

from skillfabric_experiments.agentskillos import sdk as sdk_module
from skillfabric_experiments.agentskillos.sdk import _execute_prompt, _public_log_value


def test_judge_query_uses_root_safe_default_permissions(tmp_path: Path) -> None:
    captured: dict[str, object] = {}

    class AssistantMessage:
        def __init__(self, content: list[object]) -> None:
            self.content = content

    class TextBlock:
        def __init__(self, text: str) -> None:
            self.text = text

    class ResultMessage:
        def __init__(self, result: str) -> None:
            self.result = result

    class ClaudeAgentOptions:
        def __init__(self, **kwargs: object) -> None:
            captured["options"] = kwargs

    async def query(*, prompt: str, options: object):
        captured.update(prompt=prompt, options_object=options)
        yield AssistantMessage([TextBlock("draft")])
        yield ResultMessage("final")

    fake_sdk = types.SimpleNamespace(
        AssistantMessage=AssistantMessage,
        ClaudeAgentOptions=ClaudeAgentOptions,
        ResultMessage=ResultMessage,
        TextBlock=TextBlock,
        query=query,
    )
    query_judge = getattr(sdk_module, "query_judge", None)

    assert query_judge is not None
    with patch.dict(sys.modules, {"claude_agent_sdk": fake_sdk}):
        result = asyncio.run(
            query_judge(
                prompt="compare",
                system="judge",
                cwd=str(tmp_path),
                model="gpt-5.6-terra",
                max_turns=150,
            )
        )

    assert result == "final"
    assert captured["prompt"] == "judge\n\ncompare"
    assert captured["options"] == {
        "allowed_tools": ["Bash", "Read", "Glob", "Grep"],
        "permission_mode": "default",
        "max_turns": 150,
        "max_buffer_size": 10 * 1024 * 1024,
        "cwd": str(tmp_path),
        "model": "gpt-5.6-terra",
    }


def test_disconnect_failure_does_not_replace_a_completed_execution(tmp_path: Path) -> None:
    captured_options: dict[str, object] = {}

    class AssistantMessage:
        pass

    class TextBlock:
        pass

    class ToolUseBlock:
        pass

    class ResultMessage:
        def __init__(self) -> None:
            self.usage = {"input_tokens": 4, "output_tokens": 2}
            self.duration_ms = 10
            self.total_cost_usd = 0.01
            self.num_turns = 1
            self.is_error = False
            self.subtype = "success"

    class ClaudeAgentOptions:
        def __init__(self, **kwargs: object) -> None:
            captured_options.update(kwargs)

    class ClaudeSDKClient:
        def __init__(self, _options: object) -> None:
            pass

        async def connect(self) -> None:
            return None

        async def query(self, _prompt: str, *, session_id: str) -> None:
            assert session_id == "test-session"

        async def receive_messages(self):
            yield ResultMessage()

        async def disconnect(self) -> None:
            raise RuntimeError("cleanup failed")

    fake_sdk = types.SimpleNamespace(
        AssistantMessage=AssistantMessage,
        ClaudeAgentOptions=ClaudeAgentOptions,
        ClaudeSDKClient=ClaudeSDKClient,
        ResultMessage=ResultMessage,
        TextBlock=TextBlock,
        ToolUseBlock=ToolUseBlock,
    )
    log_path = tmp_path / "executor.jsonl"

    with patch.dict(sys.modules, {"claude_agent_sdk": fake_sdk}):
        result = asyncio.run(
            _execute_prompt(
                "Complete the task.",
                execution_root=tmp_path / "execution-root",
                log_path=log_path,
                env={},
                session_id="test-session",
                selected_skills=[],
                timeout_seconds=0,
                model="gpt-test",
                reasoning_effort="medium",
            )
        )

    events = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert result.status == "completed"
    assert captured_options["allowed_tools"] == ["Bash", "Read", "Write", "Glob", "Grep", "Edit"]
    assert captured_options["disallowed_tools"] == ["WebSearch", "WebFetch", "AskUserQuestion"]
    assert captured_options["permission_mode"] == "default"
    assert captured_options["setting_sources"] == ["project"]
    assert captured_options["skills"] == []
    assert captured_options["cwd"] == str(tmp_path / "execution-root")
    assert events[-1] == {
        "event": "cleanup_error",
        "payload": "RuntimeError: cleanup failed",
    }


def test_error_result_matches_official_completed_status(tmp_path: Path) -> None:
    class AssistantMessage:
        pass

    class TextBlock:
        pass

    class ToolUseBlock:
        pass

    class ResultMessage:
        def __init__(self) -> None:
            self.usage = {"input_tokens": 4, "output_tokens": 2}
            self.duration_ms = 10
            self.total_cost_usd = 0.01
            self.num_turns = 1
            self.is_error = True
            self.subtype = "success"

    class ClaudeAgentOptions:
        def __init__(self, **_kwargs: object) -> None:
            pass

    class ClaudeSDKClient:
        def __init__(self, _options: object) -> None:
            pass

        async def connect(self) -> None:
            return None

        async def query(self, _prompt: str, *, session_id: str) -> None:
            assert session_id == "test-session"

        async def receive_messages(self):
            yield ResultMessage()

        async def disconnect(self) -> None:
            return None

    fake_sdk = types.SimpleNamespace(
        AssistantMessage=AssistantMessage,
        ClaudeAgentOptions=ClaudeAgentOptions,
        ClaudeSDKClient=ClaudeSDKClient,
        ResultMessage=ResultMessage,
        TextBlock=TextBlock,
        ToolUseBlock=ToolUseBlock,
    )

    with patch.dict(sys.modules, {"claude_agent_sdk": fake_sdk}):
        result = asyncio.run(
            _execute_prompt(
                "Complete the task.",
                execution_root=tmp_path / "execution-root",
                log_path=tmp_path / "executor.jsonl",
                env={},
                session_id="test-session",
                selected_skills=[],
                timeout_seconds=1,
                model="gpt-test",
                reasoning_effort="medium",
            )
        )

    assert result.status == "completed"
    assert result.error is None
    assert result.metrics is not None
    assert result.metrics["is_error"] is True


def test_public_log_value_recursively_redacts_credentials(tmp_path: Path) -> None:
    secret = "test-secret-value"
    payload = {
        "OPENROUTER_API_KEY": secret,
        "nested": {
            "authorization": secret,
            "header": f"Authorization: Bearer {secret}",
            "command": f"tool --api-key {secret}",
            "assignment": f"OPENROUTER_API_KEY={secret}",
            "json": f'{{"access_token": "{secret}"}}',
        },
    }

    sanitized = _public_log_value(payload, tmp_path)
    serialized = json.dumps(sanitized)

    assert sanitized["OPENROUTER_API_KEY"] == "[redacted]"
    assert sanitized["nested"]["authorization"] == "[redacted]"
    assert secret not in serialized
    assert "Bearer [redacted]" in serialized
    assert "--api-key [redacted]" in serialized

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType

from skillfabric_experiments.core.redaction import redact_json, redact_text, safe_error


def test_redact_text_removes_roots_tokens_and_authorization() -> None:
    root = Path("/workspace/private")
    text = (
        "/workspace/private/run API_KEY=secret-value "
        "Authorization: Bearer bearer-value sk-example-token"
    )

    redacted = redact_text(text, roots=(root,))

    assert redacted == ("<root>/run API_KEY=[redacted] Authorization: Bearer [redacted] [redacted]")


def test_redact_json_hides_sensitive_fields_recursively() -> None:
    payload = {
        "model": "gpt",
        "api_key": "secret",
        "nested": {
            "auth_token": "token",
            "max_prompt_tokens": 48_000,
        },
        "rows": [{"password": "unsafe"}, "safe"],
    }

    assert redact_json(payload) == {
        "model": "gpt",
        "api_key": "[redacted]",
        "nested": {
            "auth_token": "[redacted]",
            "max_prompt_tokens": 48_000,
        },
        "rows": [{"password": "[redacted]"}, "safe"],
    }


def test_redact_json_supports_read_only_mappings() -> None:
    payload = MappingProxyType({"api_key": "secret", "nested": MappingProxyType({"value": "safe"})})

    assert redact_json(payload) == {
        "api_key": "[redacted]",
        "nested": {"value": "safe"},
    }


def test_safe_error_is_single_line_and_redacted() -> None:
    error = RuntimeError("failed\nwith API_KEY=secret-value at /workspace/private/run")

    message = safe_error(error, roots=("/workspace/private",))

    assert message == "RuntimeError: failed with API_KEY=[redacted] at <root>/run"

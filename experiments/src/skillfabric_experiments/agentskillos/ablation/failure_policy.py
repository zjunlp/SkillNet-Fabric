"""Failure classification for analysis recovery and scoring eligibility."""

from __future__ import annotations

_PROTOCOL_STOP_MARKERS = (
    "maximum context length",
    "context window",
    "context length exceeded",
    "prompt is too long",
    "too many tokens",
    "config mismatch",
    "configuration error",
    "disabled wiki channel",
    "channel policy",
    "outside_task_wiki",
    "write_attempt",
    "information leakage",
    "authentication",
    "unauthorized",
    "invalid api key",
    "permission denied",
)
_INFRASTRUCTURE_MARKERS = (
    "provider returned 429",
    "provider returned 500",
    "provider returned 502",
    "provider returned 503",
    "provider returned 504",
    "provider returned 529",
    "api error: 429",
    "api error: 500",
    "api error: 502",
    "api error: 503",
    "api error: 504",
    "api error: 529",
    "overloaded_error",
    "internal_server_error",
    "rate limit",
    "service unavailable",
    "server busy",
    "connection reset",
    "connection refused",
    "transport error",
    "temporarily unavailable",
    "gateway timeout",
)


def failure_disposition(error: str | None) -> str:
    """Return protocol_stop, infrastructure, or method for one terminal error."""

    message = str(error or "").casefold()
    if any(marker in message for marker in _PROTOCOL_STOP_MARKERS):
        return "protocol_stop"
    if any(marker in message for marker in _INFRASTRUCTURE_MARKERS):
        return "infrastructure"
    return "method"


__all__ = ["failure_disposition"]

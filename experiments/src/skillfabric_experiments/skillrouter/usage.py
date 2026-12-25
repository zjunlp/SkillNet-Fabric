"""Account for recorded Explorer calls, including retries with missing telemetry."""

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from skillfabric_experiments.report import read


def _sum_usage(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = list(rows)
    fields = (
        "input_tokens",
        "cache_read_input_tokens",
        "output_tokens",
        "reasoning_output_tokens",
        "total_tokens",
    )
    values: dict[str, list[float]] = {f: [] for f in fields}
    unknown: dict[str, int] = dict.fromkeys(fields, 0)
    for row in rows:
        for field in fields:
            value = row.get(field)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                values[field].append(float(value))
            else:
                unknown[field] += 1
    result: dict[str, Any] = {}
    for field in fields:
        result[field] = {
            "observed_total": int(sum(values[field])) if values[field] else (None if rows else 0),
            "complete_total": int(sum(values[field])) if unknown[field] == 0 else None,
            "available_records": len(values[field]),
            "unknown_records": unknown[field],
        }
    uncached = [
        r["input_tokens"] - r["cache_read_input_tokens"]
        for r in rows
        if isinstance(r.get("input_tokens"), (int, float))
        and isinstance(r.get("cache_read_input_tokens"), (int, float))
    ]
    result["uncached_input_tokens"] = {
        "observed_total": sum(uncached) if uncached else (None if rows else 0),
        "available_records": len(uncached),
        "unknown_records": len(rows) - len(uncached),
        "complete_total": sum(uncached) if len(uncached) == len(rows) else None,
    }
    return result


def attempt_usage(root: Path) -> dict:
    tasks = []
    records = []
    for path in sorted(root.glob("tasks/*/result.json")):
        result = read(path)
        attempts = result["attempts"]
        rows = [item.get("usage") or {} for item in attempts] or [{}]
        records.extend(rows)
        tokens = _sum_usage(rows)["total_tokens"]
        tasks.append(
            {
                "task_id": result["task_id"],
                "explorer_attempt_count": len(attempts),
                "explorer_failed_attempt_count": sum(a["status"] == "failed" for a in attempts),
                "explorer_tokens_all_attempts": tokens["complete_total"],
                "observed_subtotal_tokens": tokens["observed_total"],
                "unknown_token_records": tokens["unknown_records"],
                "total_tokens": tokens["complete_total"],
            }
        )
    totals = _sum_usage(records)
    return {
        "tasks": tasks,
        "usage": {
            "scope": "recorded Explorer attempts including retries",
            "explorer": totals,
            "combined": totals,
            "explorer_attempt_count": sum(t["explorer_attempt_count"] for t in tasks),
            "explorer_failed_attempt_count": sum(t["explorer_failed_attempt_count"] for t in tasks),
            "explorer_retry_count": sum(max(0, t["explorer_attempt_count"] - 1) for t in tasks),
            "observed_total_tokens": totals["total_tokens"]["observed_total"],
            "complete_total_tokens": totals["total_tokens"]["complete_total"],
        },
    }

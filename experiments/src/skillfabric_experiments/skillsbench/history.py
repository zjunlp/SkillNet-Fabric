"""SkillsBench trial state transitions and interrupted runs."""

from collections import defaultdict
from pathlib import Path

from skillfabric_experiments.core.artifacts import iter_jsonl
from skillfabric_experiments.report import compare, read
from skillfabric_experiments.skillsbench.models import TERMINAL_STATUSES, TrialKey


def execution_history(source: Path, manifest: dict) -> dict[str, list[dict]]:
    """Group execution events by trial and reject transitions after a terminal state."""
    identity = manifest["identity"]
    expected = {k: identity[k] for k in ("run_id", "method_id", "model")}
    roster = {t["task_id"] for t in manifest["tasks"]}
    history = defaultdict(list)
    path = source / "events.jsonl"
    for event in iter_jsonl(path, label=str(path)):
        if event.get("stage") != "execute":
            continue
        compare(expected, event, str(path))
        if event["event"] == "stage_started":
            # A worker may seal its result just before the coordinator is interrupted.
            for events in history.values():
                if events[-1]["status"] == "executing":
                    events[-1].setdefault("resumed_at", event["timestamp"])
        if event["event"] != "slot_state":
            continue
        key = TrialKey(event["task_id"], event["trial"], event["method_id"])
        slot = f"{key.trial_name}/{key.task_id}"
        compare(slot, event["slot"], str(path))
        if key.task_id not in roster or key.trial not in identity["trials"]:
            raise ValueError(f"Execution event outside the trial roster: {slot}")
        events = history[slot]
        if events and events[-1]["status"] in TERMINAL_STATUSES:
            raise ValueError(f"Reopened terminal trial: {slot}")
        fields = ["timestamp", "status"]
        if event["status"] in TERMINAL_STATUSES:
            fields.extend(["reward", "score", "attempts"])
            result = read(source / slot / "result.json")
            compare(
                {
                    "status": result["status"],
                    "reward": result["reward"],
                    "attempts": len(result["attempts"]),
                },
                event,
                slot,
            )
        events.append({field: event[field] for field in fields})
    return history


def verify_history(record: dict, path: Path) -> None:
    events = record.get("execution_events")
    if not isinstance(events, list):
        raise ValueError(f"Invalid execution history: {path}")
    if record["status"] in {"route_failed", "planning_failed", "package_resolution_failed"}:
        if events:
            raise ValueError(f"Execution recorded for a pre-execution failure: {path}")
        return
    active = False
    for index, event in enumerate(events):
        if not event["timestamp"]:
            raise ValueError(f"Missing execution timestamp: {path}")
        if event["status"] == "executing" and (not active or events[index - 1].get("resumed_at")):
            active = True
        elif event["status"] == "prepared" and active:
            active = False
        elif active and index == len(events) - 1 and event["status"] in TERMINAL_STATUSES:
            compare(
                {key: record[key] for key in ("status", "reward", "score", "attempts")},
                event,
                str(path),
            )
        else:
            raise ValueError(f"Invalid or reopened execution: {path}")
    if not active or (events[-1]["status"] == "executing" and not events[-1].get("resumed_at")):
        raise ValueError(f"Incomplete execution history: {path}")

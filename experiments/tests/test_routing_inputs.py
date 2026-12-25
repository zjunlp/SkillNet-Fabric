from pathlib import Path

EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = EXPERIMENT_ROOT / "src" / "skillfabric_experiments"


def test_skillrouter_adapter_has_no_direct_scoring_references() -> None:
    paths = (
        SOURCE_ROOT / "skillrouter/methods/skillfabric.py",
        SOURCE_ROOT / "skillrouter/skillfabric_backend.py",
        SOURCE_ROOT / "skillrouter/skillfabric_prompt.py",
    )
    forbidden = ("relevance.json", "load_scoring_labels", "score_run", "ScoringLabel")

    for path in paths:
        text = path.read_text(encoding="utf-8")
        assert all(marker not in text for marker in forbidden), path


def test_only_environment_repairs_mention_scored_task_ids() -> None:
    scored_tasks = (
        (EXPERIMENT_ROOT / "configs/skillrouter/scored_tasks.txt")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    matches: dict[str, set[str]] = {}
    for path in SOURCE_ROOT.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        task_ids = {task_id for task_id in scored_tasks if task_id and task_id in text}
        if task_ids:
            matches[path.relative_to(SOURCE_ROOT).as_posix()] = task_ids

    assert matches == {
        "skillsbench/environment_repairs.py": {
            "earthquake-phase-association",
            "seismic-phase-picking",
        }
    }

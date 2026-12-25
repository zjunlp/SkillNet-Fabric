# ruff: noqa: BLE001
"""Official AgentSkillOS pairwise artifact comparison."""

import json
import re
import shutil
from collections.abc import Awaitable, Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .file_converters import (
    RENDERS_DIR_NAME,
    get_file_metadata_summary,
    get_video_metadata_summary,
    render_to_images,
    resize_safe_image,
)

JudgeQuery = Callable[..., Awaitable[str]]

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# File extensions considered as evaluable artifacts
_VISUAL_EXTENSIONS = {".pdf", ".pptx", ".docx", ".html", ".htm"}
_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}
_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".webm"}
_TEXT_EXTENSIONS = {
    ".py",
    ".js",
    ".ts",
    ".jsx",
    ".tsx",
    ".java",
    ".c",
    ".cpp",
    ".h",
    ".css",
    ".scss",
    ".json",
    ".csv",
    ".xml",
    ".yaml",
    ".yml",
    ".toml",
    ".md",
    ".txt",
    ".sh",
    ".bash",
    ".sql",
    ".r",
    ".go",
    ".rs",
    ".rb",
    ".php",
    ".swift",
    ".kt",
    ".scala",
    ".lua",
    ".pl",
    ".ex",
    ".exs",
    ".svelte",
    ".vue",
}
MAX_TEXT_CHARS = 5000
MAX_IMAGES_PER_SIDE = 30

COMPARE_SYSTEM_PROMPT = """\
You are an impartial evaluation expert. You will receive a task description and the output artifacts from two different systems (A and B).
Compare them holistically across dimensions you consider important — such as quality, completeness, correctness, and aesthetics — and decide which one is better.

## Output Format
Output ONLY a single JSON object. No other text, no markdown.
{"preference": "A", "reason": "Brief justification"}

The value of preference must be "A", "B", or "tie"."""


# ---------------------------------------------------------------------------
# Task discovery helpers
# ---------------------------------------------------------------------------


def _build_task_id_map(run_dir: Path, tasks_dir: Path) -> dict[str, Path]:
    """Build a mapping from task_id to actual task directory.

    Supports both plain ``{task_id}/workspace`` and timestamped
    ``{timestamp}-{mode}-{task_id}-{hash}/workspace`` layouts.
    """
    known_task_ids = sorted(
        [p.stem for p in tasks_dir.glob("*.json")],
        key=lambda x: -len(x),
    )
    mapping: dict[str, Path] = {}
    for p in run_dir.iterdir():
        if not p.is_dir() or not (p / "workspace").is_dir():
            continue
        dir_name = p.name
        # Direct match
        if (tasks_dir / f"{dir_name}.json").exists():
            mapping[dir_name] = p
            continue
        # Substring match against known task_ids (longest first)
        for tid in known_task_ids:
            if tid in dir_name:
                mapping[tid] = p
                break
    return mapping


def discover_shared_tasks(
    run_a: Path,
    run_b: Path,
    tasks_dir: Path,
    task_id: str | None = None,
    category: str | None = None,
) -> tuple[list[str], dict[str, Path], dict[str, Path]]:
    """Find task IDs present in both runs, optionally filtered.

    Returns (shared_task_ids, map_a, map_b) where the maps go from
    task_id to the actual directory path in each run.
    """
    map_a = _build_task_id_map(run_a, tasks_dir)
    map_b = _build_task_id_map(run_b, tasks_dir)
    shared = sorted(set(map_a) & set(map_b))

    if task_id:
        shared = [t for t in shared if t == task_id]

    # Only keep tasks that have a config file
    shared = [t for t in shared if (tasks_dir / f"{t}.json").exists()]

    # Prefer matching JSON category field; if no tasks match, fall back to
    # task_id prefix matching (legacy behavior).
    if category:
        json_matched: list[str] = []
        prefix_matched: list[str] = []
        for t in shared:
            if t.startswith(category + "_"):
                prefix_matched.append(t)
            try:
                with open(tasks_dir / f"{t}.json", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception:
                continue
            if data.get("category") == category:
                json_matched.append(t)
        shared = sorted(json_matched) if json_matched else sorted(prefix_matched)

    return shared, map_a, map_b


def load_task_prompt(tasks_dir: Path, task_id: str) -> str:
    """Load the task prompt from the task config JSON."""
    config_path = tasks_dir / f"{task_id}.json"
    with open(config_path, encoding="utf-8") as f:
        data = json.load(f)
    return data.get("prompt", "")


def _get_task_category(tasks_dir: Path, task_id: str) -> str:
    """Get category from task config JSON, falling back to task_id prefix."""
    try:
        with open(tasks_dir / f"{task_id}.json", encoding="utf-8") as f:
            data = json.load(f)
        category = data.get("category", "")
        if category:
            return category
    except Exception:
        pass
    parts = task_id.rsplit("_task", 1)
    return parts[0] if len(parts) == 2 else task_id


def collect_evaluator_paths(
    tasks_dir: Path, task_id: str, workspace: Path | None = None
) -> set[str]:
    """Extract all file paths referenced in evaluators' op_args.

    Handles both ``op_args.path`` (file_exists, file_content_check, etc.) and
    ``op_args.directory`` + ``op_args.pattern`` (files_match_pattern).  For the
    latter, *workspace* must be provided so that the directory can be listed and
    filenames matched against the regex pattern.
    """
    config_path = tasks_dir / f"{task_id}.json"
    with open(config_path, encoding="utf-8") as f:
        data = json.load(f)

    paths: set[str] = set()
    for ev in data.get("evaluators", []):
        op_args = ev.get("op_args", {})

        # --- path-based evaluators (file_exists, file_content_check, ...) ---
        path_val = op_args.get("path")
        if path_val is not None:
            if isinstance(path_val, str):
                paths.add(path_val)
            elif isinstance(path_val, list):
                for p in path_val:
                    if isinstance(p, str):
                        paths.add(p)

        # --- files_match_pattern evaluator ---
        if ev.get("op_func") == "files_match_pattern" and workspace is not None:
            directory = op_args.get("directory", ".")
            pattern = op_args.get("pattern")
            if pattern:
                dir_path = workspace / directory
                if dir_path.is_dir():
                    regex = re.compile(pattern)
                    for f in sorted(dir_path.iterdir()):
                        if f.is_file() and regex.match(f.name):
                            # Store as relative path from workspace
                            rel = str(f.relative_to(workspace))
                            paths.add(rel)

    return paths


# ---------------------------------------------------------------------------
# Artifact discovery and rendering
# ---------------------------------------------------------------------------


def discover_artifacts(workspace: Path, evaluator_paths: set[str]) -> list[Path]:
    """Discover task deliverable files in a workspace.

    Only includes files referenced by evaluators (via ``evaluator_paths``).
    When an evaluator-referenced file is not at its expected relative path,
    a recursive search of the workspace is used as a fallback.
    """
    found: dict[str, Path] = {}

    for rel_path in sorted(evaluator_paths):
        full = workspace / rel_path
        if full.exists() and full.is_file():
            found[str(full)] = full
        else:
            # Try recursive search by filename
            candidates = list(workspace.rglob(Path(rel_path).name))
            for c in sorted(candidates, key=lambda p: (len(p.parts), p)):
                if c.is_file():
                    found[str(c)] = c
                    break

    return list(found.values())


async def prerender_artifacts(artifacts: list[Path], render_dir: Path | None = None) -> list[Path]:
    """Render visual artifacts (PDF/PPTX/DOCX/HTML/Video) to images.

    Args:
        artifacts: List of artifact file paths to render.
        render_dir: Isolated directory for rendered output.  When ``None``,
                    renders are placed next to the original artifacts (legacy
                    behavior).

    Returns the list of rendered image paths.
    """
    rendered: list[Path] = []
    for index, artifact in enumerate(artifacts):
        dest = render_dir / str(index) if render_dir else None
        suffix = artifact.suffix.lower()
        if suffix in (_VISUAL_EXTENSIONS | _VIDEO_EXTENSIONS):
            images = await render_to_images(artifact, out_dir=dest)
            rendered.extend(images)
        elif suffix in _IMAGE_EXTENSIONS:
            safe = resize_safe_image(
                artifact,
                out_dir=dest or (artifact.parent / RENDERS_DIR_NAME),
            )
            if safe is not None:
                rendered.append(safe)
    return rendered


# ---------------------------------------------------------------------------
# Prompt building
# ---------------------------------------------------------------------------


def _read_text_truncated(path: Path) -> str | None:
    """Read a text file, truncated to MAX_TEXT_CHARS."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
        if len(text) > MAX_TEXT_CHARS:
            text = text[:MAX_TEXT_CHARS] + f"\n... [truncated, {len(text)} chars total]"
        return text
    except Exception:
        return None


def build_compare_prompt(
    task_prompt: str,
    artifacts_a: list[Path],
    artifacts_b: list[Path],
    images_a: list[Path],
    images_b: list[Path],
    *,
    judge_dir: Path,
) -> str:
    """Build the comparison prompt for the LLM judge.

    For claude_code backend: image paths are relative to the working directory for the
    agent to read; text files are embedded inline.
    """
    parts: list[str] = []

    parts.append("## Task Description\n")
    parts.append(task_prompt)
    parts.append("")

    # --- System A ---
    parts.append("## System A Output\n")
    _append_side_artifacts(parts, "A", artifacts_a, images_a, judge_dir)

    # --- System B ---
    parts.append("## System B Output\n")
    _append_side_artifacts(parts, "B", artifacts_b, images_b, judge_dir)

    parts.append("## Evaluation Instructions\n")
    parts.append(
        "Carefully read all files listed above (use the Read tool to read images and text files), "
        "then holistically compare the output quality of A and B.\n"
        'Output ONLY a single JSON: {"preference": "A" or "B" or "tie", "reason": "Brief justification"}'
    )

    return "\n".join(parts)


def _append_side_artifacts(
    parts: list[str],
    label: str,
    artifacts: list[Path],
    images: list[Path],
    judge_dir: Path,
) -> None:
    """Append artifact descriptions for one side to the prompt parts list."""
    if not artifacts and not images:
        parts.append(f"(System {label} produced no output files)\n")
        return

    # Render in context (HTML may need adjacent resources). Keep the original
    # metadata cache keys, but expose only copies under neutral parent paths.
    paths: dict[Path, Path] = {}

    def expose(source: Path) -> Path:
        if source not in paths:
            relative = Path(label) / str(len(paths)) / source.name
            destination = judge_dir / relative
            destination.parent.mkdir(parents=True)
            shutil.copyfile(source, destination)
            paths[source] = relative
        return paths[source]

    # File metadata (video resolution/duration, image size, PDF pages, etc.)
    # Placed before screenshots so the judge has context while reviewing visuals.
    file_metadata: str | None = None
    for artifact in artifacts:
        suffix = artifact.suffix.lower()
        if suffix in _VIDEO_EXTENSIONS:
            metadata = get_video_metadata_summary(artifact)
            if metadata:
                file_metadata = (file_metadata or "") + metadata + "\n"
        if suffix in _IMAGE_EXTENSIONS | _VISUAL_EXTENSIONS:
            metadata = get_file_metadata_summary(artifact)
            if metadata:
                file_metadata = (file_metadata or "") + metadata + "\n"
    if file_metadata:
        parts.append(f"### {label} File Metadata:")
        parts.append(file_metadata)
        parts.append("")

    # Images (rendered screenshots + native images)
    capped_images = images[:MAX_IMAGES_PER_SIDE]
    if capped_images:
        parts.append(f"### {label} Visual Screenshots (read each one):")
        parts.extend(f"  - {expose(image)}" for image in capped_images)
        if len(images) > MAX_IMAGES_PER_SIDE:
            parts.append(f"  ... {len(images)} total, showing first {MAX_IMAGES_PER_SIDE}")
        parts.append("")

    # Text files — embed inline
    text_files = [a for a in artifacts if a.suffix.lower() in _TEXT_EXTENSIONS]
    if text_files:
        parts.append(f"### {label} Text Files:")
        for tf in text_files:
            content = _read_text_truncated(tf)
            if content is not None:
                parts.append(f"**{tf.name}** (`{expose(tf)}`):")
                parts.append(f"```\n{content}\n```")
            else:
                parts.append(f"**{tf.name}** — could not read")
        parts.append("")

    # List all artifact paths for reference
    non_text_non_image = [
        a
        for a in artifacts
        if a.suffix.lower() not in _TEXT_EXTENSIONS and a.suffix.lower() not in _IMAGE_EXTENSIONS
    ]
    if non_text_non_image:
        parts.append(f"### {label} Other Files (pre-rendered as screenshots above):")
        parts.extend(f"  - {expose(artifact)}" for artifact in non_text_non_image)
        parts.append("")


# ---------------------------------------------------------------------------
# LLM comparison call
# ---------------------------------------------------------------------------


def _parse_preference(response: str) -> tuple[str, str]:
    """Parse LLM response to extract preference and reason.

    Returns (preference, reason). preference is one of "A", "B", "tie", or "error".
    """
    text = response.strip()
    # Strip markdown code fences
    text = re.sub(r"^```(?:json)?\s*\n?", "", text)
    text = re.sub(r"\n?```\s*$", "", text)

    # Try JSON extraction
    json_match = re.search(r"\{[^{}]*\"preference\"[^{}]*\}", text, re.DOTALL)
    if json_match:
        try:
            data = json.loads(json_match.group(0))
            pref = str(data.get("preference", "")).strip().upper()
            reason = str(data.get("reason", ""))
            if pref in ("A", "B", "TIE"):
                return pref.lower() if pref == "TIE" else pref, reason
        except (json.JSONDecodeError, ValueError):
            pass

    # Fallback: balanced brace extraction
    start = text.find("{")
    if start != -1:
        depth = 0
        for i, ch in enumerate(text[start:], start):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        data = json.loads(text[start : i + 1])
                        pref = str(data.get("preference", "")).strip().upper()
                        reason = str(data.get("reason", ""))
                        if pref in ("A", "B", "TIE"):
                            return pref.lower() if pref == "TIE" else pref, reason
                    except (json.JSONDecodeError, ValueError):
                        pass
                    break

    # Last resort: regex for preference value
    pref_match = re.search(r'"preference"\s*:\s*"([^"]*)"', text, re.IGNORECASE)
    if pref_match:
        pref = pref_match.group(1).strip().upper()
        if pref in ("A", "B", "TIE"):
            return pref.lower() if pref == "TIE" else pref, text[:200]

    return "error", f"Failed to parse: {text[:300]}"


def _artifact_paths(artifacts: list[Path], workspace: Path) -> list[str]:
    """Convert artifact paths to workspace-relative strings."""
    result = []
    for a in artifacts:
        try:
            result.append(str(a.relative_to(workspace)))
        except ValueError:
            result.append(a.name)
    return result


async def compare_artifacts(
    task_id: str,
    task_prompt: str,
    workspace_a: Path,
    workspace_b: Path,
    evaluator_paths: set[str],
    *,
    query: JudgeQuery,
    max_retries: int = 2,
) -> dict[str, Any]:
    """Run a single pairwise comparison (one presentation ordering).

    Returns dict with keys: preference, reason.
    Retries up to *max_retries* times when the LLM response cannot be parsed.

    All rendered images are written into an isolated temporary directory so
    that concurrent fwd/rev comparisons on the same workspace pair never
    interfere with each other.
    """
    # Discover artifacts
    artifacts_a = discover_artifacts(workspace_a, evaluator_paths)
    artifacts_b = discover_artifacts(workspace_b, evaluator_paths)

    if not artifacts_a and not artifacts_b:
        return {
            "preference": "tie",
            "reason": "Both sides have no artifacts",
            "artifacts_a": [],
            "artifacts_b": [],
            "num_images_a": 0,
            "num_images_b": 0,
        }

    with TemporaryDirectory(prefix="comparison-") as temp:
        render_dir = Path(temp) / "renders"
        judge_dir = Path(temp) / "outputs"
        judge_dir.mkdir()
        # Pre-render visual files into isolated subdirectories
        images_a = await prerender_artifacts(artifacts_a, render_dir=render_dir / "a")
        images_b = await prerender_artifacts(artifacts_b, render_dir=render_dir / "b")

        # File info to include in every return value
        file_info = {
            "artifacts_a": _artifact_paths(artifacts_a, workspace_a),
            "artifacts_b": _artifact_paths(artifacts_b, workspace_b),
            "num_images_a": len(images_a),
            "num_images_b": len(images_b),
        }

        # Build prompt
        prompt = build_compare_prompt(
            task_prompt, artifacts_a, artifacts_b, images_a, images_b, judge_dir=judge_dir
        )

        last_reason = ""
        for attempt in range(1, max_retries + 2):  # 1 initial + max_retries retries
            try:
                response = await query(
                    cwd=str(judge_dir),
                    prompt=prompt,
                    system=COMPARE_SYSTEM_PROMPT,
                    max_turns=150,
                    model="claude-opus-4-5",
                )
            except Exception as e:
                last_reason = f"LLM call failed: {e}"
                if attempt <= max_retries:
                    print(
                        f"    [retry {attempt}/{max_retries}] {task_id}: LLM call failed, retrying..."
                    )
                    continue
                break

            preference, reason = _parse_preference(response)
            if preference != "error":
                return {"preference": preference, "reason": reason, **file_info}

            last_reason = reason
            if attempt <= max_retries:
                print(f"    [retry {attempt}/{max_retries}] {task_id}: parse failed, retrying...")

    return {"preference": "error", "reason": last_reason, **file_info}

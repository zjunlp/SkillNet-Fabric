"""SkillsBench execution prompts and runtime skill names."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath

from skillfabric_experiments.skillsbench.models import sha256_text

RUNTIME_SKILLS_DISPLAY_PATH = "~/.agents/skills"
_NUDGE_PREFIX = f"Skills available at {RUNTIME_SKILLS_DISPLAY_PATH}: "


@dataclass(frozen=True, slots=True)
class PromptArtifact:
    """Execution prompt, runtime skill prefix, and content digests."""

    prompt: str
    execution_prompt: str
    nudge: str
    runtime_names: tuple[str, ...]
    sha256: str
    execution_prompt_sha256: str

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "prompt": self.prompt,
            "execution_prompt": self.execution_prompt,
            "nudge": self.nudge,
            "runtime_names": list(self.runtime_names),
            "sha256": self.sha256,
            "execution_prompt_sha256": self.execution_prompt_sha256,
        }


def build_final_prompt(
    execution_prompt: str,
    runtime_names: Sequence[str],
) -> PromptArtifact:
    """Prepend the BenchFlow skill list unless the prompt already includes it."""

    if not isinstance(execution_prompt, str):
        raise TypeError("execution_prompt must be a string")
    names = _runtime_names(runtime_names)
    nudge = _build_nudge(names)
    product_prompt = execution_prompt
    if nudge and execution_prompt.startswith(nudge):
        product_prompt = execution_prompt[len(nudge) :]
        final_prompt = execution_prompt
    elif execution_prompt.startswith(_NUDGE_PREFIX):
        raise ValueError("execution prompt already has a different runtime skill nudge")
    else:
        final_prompt = nudge + execution_prompt
    return PromptArtifact(
        prompt=final_prompt,
        execution_prompt=product_prompt,
        nudge=nudge,
        runtime_names=names,
        sha256=sha256_text(final_prompt),
        execution_prompt_sha256=sha256_text(product_prompt),
    )


def _build_nudge(names: tuple[str, ...]) -> str:
    if not names:
        return ""
    return f"{_NUDGE_PREFIX}{', '.join(names)}. Read them before starting.\n\n"


def _runtime_names(values: Sequence[str]) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError("runtime skill names must be a sequence")
    names: list[str] = []
    for value in values:
        if (
            not isinstance(value, str)
            or not value
            or value != value.strip()
            or value in {".", ".."}
            or "/" in value
            or "\\" in value
            or PurePosixPath(value).name != value
        ):
            raise ValueError("runtime skill names must be first-level directory names")
        names.append(value)
    if len(names) != len(set(names)):
        raise ValueError("runtime skill names must not contain duplicates")
    return tuple(sorted(names))


__all__ = ["RUNTIME_SKILLS_DISPLAY_PATH", "PromptArtifact", "build_final_prompt"]

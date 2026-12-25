"""Recursion-safe projection with product-equivalent graph semantics."""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path
from typing import Any

from skillfabric.graph.semantic.models import GraphProjectionResult, RelationDecision
from skillfabric.graph.semantic.projection import (
    CycleAdjudicator,
    _project_relation_decisions_with_cycle_finder,
)
from skillfabric.registry.models import SkillNode

from skillfabric_experiments.graph_build.large_scale.cycle_projection import (
    CycleProjectionOptions,
    project_relation_decisions_batched,
)


def project_relation_decisions_large_scale(
    decisions: list[RelationDecision] | tuple[RelationDecision, ...],
    skills: list[SkillNode],
    *,
    cycle_adjudicator: CycleAdjudicator | None = None,
    cycle_options: CycleProjectionOptions | None = None,
    checkpoint_root: str | Path | None = None,
    report_path: str | Path | None = None,
    base_relation_sha256: str | None = None,
) -> GraphProjectionResult:
    """Project decisions without recursive DFS while preserving product ordering."""

    batch_paths_supplied = any(
        value is not None for value in (checkpoint_root, report_path, base_relation_sha256)
    )
    if cycle_options is None and batch_paths_supplied:
        raise ValueError("cycle_options is required with batch projection paths")
    if cycle_options is not None:
        if cycle_adjudicator is None:
            raise ValueError("cycle_adjudicator is required for batched cycle projection")
        if checkpoint_root is None or report_path is None or base_relation_sha256 is None:
            raise ValueError(
                "checkpoint_root, report_path, and base_relation_sha256 are required "
                "for batched cycle projection"
            )
        return project_relation_decisions_batched(
            decisions,
            skills,
            cycle_adjudicator=cycle_adjudicator,
            checkpoint_root=checkpoint_root,
            report_path=report_path,
            base_relation_sha256=base_relation_sha256,
            options=cycle_options,
        )

    return _project_relation_decisions_with_cycle_finder(
        decisions,
        skills,
        cycle_adjudicator=cycle_adjudicator,
        cycle_finder=_first_dependency_cycle_iterative,
    )


def _first_dependency_cycle_iterative(decisions: Any) -> tuple[tuple[str, str], ...]:
    """Return the same first DFS cycle as the product implementation, iteratively."""

    adjacency: dict[str, list[str]] = {}
    pair_by_edge: dict[tuple[str, str], tuple[str, str]] = {}
    for decision in decisions:
        if decision.relation != "depend_on":
            continue
        adjacency.setdefault(decision.source_skill, []).append(decision.target_skill)
        pair_by_edge[(decision.source_skill, decision.target_skill)] = decision.candidate.key
    for targets in adjacency.values():
        targets.sort()

    state: dict[str, int] = {}
    path: list[str] = []
    path_index: dict[str, int] = {}
    for root in sorted(adjacency):
        if state.get(root, 0) != 0:
            continue
        state[root] = 1
        path_index[root] = len(path)
        path.append(root)
        frames: list[list[Any]] = [[root, 0]]
        while frames:
            node, next_index = frames[-1]
            targets = adjacency.get(node, ())
            if next_index >= len(targets):
                frames.pop()
                popped = path.pop()
                path_index.pop(popped)
                state[node] = 2
                continue
            target = targets[next_index]
            frames[-1][1] = next_index + 1
            target_state = state.get(target, 0)
            if target_state == 0:
                state[target] = 1
                path_index[target] = len(path)
                path.append(target)
                frames.append([target, 0])
                continue
            if target_state == 1:
                start = path_index[target]
                cycle_nodes = [*path[start:], target]
                return tuple(pair_by_edge[(left, right)] for left, right in pairwise(cycle_nodes))
    return ()


__all__ = ["project_relation_decisions_large_scale"]

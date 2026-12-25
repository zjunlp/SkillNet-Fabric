"""Deterministic SCC analysis and edge-disjoint dependency-cycle selection."""

from __future__ import annotations

import heapq
from collections import defaultdict, deque
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from typing import Any

PairKey = tuple[str, str]

_MAX_BASIS_CYCLES = 8_192
_MAX_BASIS_EDGE_VISITS = 2_000_000


@dataclass(frozen=True, slots=True)
class DependencyArc:
    source: str
    target: str
    pair_key: PairKey
    confidence: float


@dataclass(frozen=True, slots=True)
class DependencyCycle:
    arcs: tuple[DependencyArc, ...]

    @property
    def pair_keys(self) -> tuple[PairKey, ...]:
        return tuple(arc.pair_key for arc in self.arcs)

    @property
    def minimum_confidence(self) -> float:
        return min(arc.confidence for arc in self.arcs)


@dataclass(frozen=True, slots=True)
class DependencyGraphStats:
    node_count: int
    dependency_edge_count: int
    cyclic_scc_count: int
    cyclic_node_count: int
    cyclic_edge_count: int
    largest_scc_node_count: int
    approximate_feedback_edge_count: int


@dataclass(frozen=True, slots=True)
class DependencyGraphAnalysis:
    arcs: tuple[DependencyArc, ...]
    cyclic_components: tuple[tuple[str, ...], ...]
    feedback_pair_keys: frozenset[PairKey]
    cycle_basis_coverage: tuple[tuple[PairKey, int], ...]
    stats: DependencyGraphStats


@dataclass(frozen=True, slots=True)
class CycleBatch:
    cycles: tuple[DependencyCycle, ...]
    stats: DependencyGraphStats


def analyze_dependency_graph(
    decisions: Collection[Any] | Iterable[Any],
) -> DependencyGraphAnalysis:
    """Return deterministic cycle statistics and advisory feedback-edge priorities."""

    arcs = _dependency_arcs(decisions)
    components = _strongly_connected_components(arcs)
    component_by_node = {
        node: component_index
        for component_index, component in enumerate(components)
        for node in component
    }
    self_loop_nodes = {arc.source for arc in arcs if arc.source == arc.target}
    cyclic_indexes = {
        index
        for index, component in enumerate(components)
        if len(component) > 1 or component[0] in self_loop_nodes
    }
    cyclic_components = tuple(
        components[index] for index in sorted(cyclic_indexes, key=lambda item: components[item])
    )
    cyclic_arcs = tuple(
        arc
        for arc in arcs
        if component_by_node[arc.source] in cyclic_indexes
        and component_by_node[arc.source] == component_by_node[arc.target]
    )
    feedback: set[PairKey] = set()
    coverage: dict[PairKey, int] = defaultdict(int)
    arcs_by_component: dict[int, list[DependencyArc]] = defaultdict(list)
    for arc in cyclic_arcs:
        arcs_by_component[component_by_node[arc.source]].append(arc)
    for component_index in sorted(arcs_by_component, key=lambda item: components[item]):
        component_arcs = tuple(
            sorted(
                arcs_by_component[component_index],
                key=lambda arc: (arc.source, arc.target, arc.pair_key),
            )
        )
        feedback.update(
            _approximate_feedback_edges(
                components[component_index],
                component_arcs,
            )
        )
        for pair_key, count in _bounded_cycle_basis_coverage(
            components[component_index],
            component_arcs,
        ).items():
            coverage[pair_key] += count
    stats = DependencyGraphStats(
        node_count=len({node for arc in arcs for node in (arc.source, arc.target)}),
        dependency_edge_count=len(arcs),
        cyclic_scc_count=len(cyclic_components),
        cyclic_node_count=sum(len(component) for component in cyclic_components),
        cyclic_edge_count=len(cyclic_arcs),
        largest_scc_node_count=max((len(item) for item in cyclic_components), default=0),
        approximate_feedback_edge_count=len(feedback),
    )
    return DependencyGraphAnalysis(
        arcs=arcs,
        cyclic_components=cyclic_components,
        feedback_pair_keys=frozenset(feedback),
        cycle_basis_coverage=tuple(sorted(coverage.items())),
        stats=stats,
    )


def select_cycle_batch(
    decisions: Collection[Any] | Iterable[Any],
    *,
    max_cycles: int,
) -> CycleBatch:
    """Select a deterministic high-leverage batch of edge-disjoint concrete cycles."""

    if isinstance(max_cycles, bool) or not isinstance(max_cycles, int) or max_cycles < 1:
        raise ValueError("max_cycles must be a positive integer")
    analysis = analyze_dependency_graph(decisions)
    if not analysis.cyclic_components:
        return CycleBatch(cycles=(), stats=analysis.stats)
    component_by_node = {
        node: index
        for index, component in enumerate(analysis.cyclic_components)
        for node in component
    }
    cyclic_arcs = tuple(
        arc
        for arc in analysis.arcs
        if arc.source in component_by_node
        and component_by_node[arc.source] == component_by_node.get(arc.target)
    )
    coverage = dict(analysis.cycle_basis_coverage)
    ordered_candidates = sorted(
        cyclic_arcs,
        key=lambda arc: (
            0 if arc.pair_key in analysis.feedback_pair_keys else 1,
            -coverage.get(arc.pair_key, 0),
            arc.confidence,
            arc.source,
            arc.target,
            arc.pair_key,
        ),
    )
    adjacency = _arc_adjacency(cyclic_arcs)
    reserved: set[PairKey] = set()
    cycles: list[DependencyCycle] = []
    for candidate in ordered_candidates:
        if len(cycles) >= max_cycles:
            break
        if candidate.pair_key in reserved:
            continue
        return_path = _shortest_return_path(
            candidate.target,
            candidate.source,
            adjacency,
            blocked=reserved | {candidate.pair_key},
        )
        if not return_path:
            continue
        cycle = DependencyCycle(arcs=(candidate, *return_path))
        if len(set(cycle.pair_keys)) != len(cycle.pair_keys):
            continue
        cycles.append(cycle)
        reserved.update(cycle.pair_keys)
    return CycleBatch(cycles=tuple(cycles), stats=analysis.stats)


def _dependency_arcs(decisions: Iterable[Any]) -> tuple[DependencyArc, ...]:
    arcs: list[DependencyArc] = []
    seen_pairs: set[PairKey] = set()
    for decision in decisions:
        if getattr(decision, "relation", None) != "depend_on":
            continue
        source = str(decision.source_skill)
        target = str(decision.target_skill)
        raw_key = tuple(decision.candidate.key)
        if len(raw_key) != 2:
            raise ValueError("dependency candidate key must contain two skill IDs")
        pair_key = (str(raw_key[0]), str(raw_key[1]))
        if pair_key in seen_pairs:
            raise ValueError(f"duplicate dependency pair: {pair_key}")
        seen_pairs.add(pair_key)
        arcs.append(
            DependencyArc(
                source=source,
                target=target,
                pair_key=pair_key,
                confidence=float(decision.confidence),
            )
        )
    return tuple(
        sorted(
            arcs,
            key=lambda arc: (arc.source, arc.target, arc.pair_key),
        )
    )


def _strongly_connected_components(
    arcs: tuple[DependencyArc, ...],
) -> tuple[tuple[str, ...], ...]:
    nodes = sorted({node for arc in arcs for node in (arc.source, arc.target)})
    adjacency: dict[str, list[str]] = {node: [] for node in nodes}
    reverse: dict[str, list[str]] = {node: [] for node in nodes}
    for arc in arcs:
        adjacency[arc.source].append(arc.target)
        reverse[arc.target].append(arc.source)
    for neighbors in adjacency.values():
        neighbors.sort()
    for neighbors in reverse.values():
        neighbors.sort()

    visited: set[str] = set()
    finish_order: list[str] = []
    for root in nodes:
        if root in visited:
            continue
        visited.add(root)
        frames: list[tuple[str, int]] = [(root, 0)]
        while frames:
            node, next_index = frames[-1]
            neighbors = adjacency[node]
            if next_index >= len(neighbors):
                frames.pop()
                finish_order.append(node)
                continue
            target = neighbors[next_index]
            frames[-1] = (node, next_index + 1)
            if target in visited:
                continue
            visited.add(target)
            frames.append((target, 0))

    assigned: set[str] = set()
    components: list[tuple[str, ...]] = []
    for root in reversed(finish_order):
        if root in assigned:
            continue
        assigned.add(root)
        component: list[str] = []
        stack = [root]
        while stack:
            node = stack.pop()
            component.append(node)
            for target in reversed(reverse[node]):
                if target in assigned:
                    continue
                assigned.add(target)
                stack.append(target)
        components.append(tuple(sorted(component)))
    return tuple(sorted(components))


def _approximate_feedback_edges(
    nodes: tuple[str, ...],
    arcs: tuple[DependencyArc, ...],
) -> frozenset[PairKey]:
    order = _eades_order(nodes, arcs)
    rank = {node: index for index, node in enumerate(order)}
    return frozenset(arc.pair_key for arc in arcs if rank[arc.source] >= rank[arc.target])


def _eades_order(
    nodes: tuple[str, ...],
    arcs: tuple[DependencyArc, ...],
) -> tuple[str, ...]:
    outgoing: dict[str, list[str]] = {node: [] for node in nodes}
    incoming: dict[str, list[str]] = {node: [] for node in nodes}
    for arc in arcs:
        outgoing[arc.source].append(arc.target)
        incoming[arc.target].append(arc.source)
    for neighbors in outgoing.values():
        neighbors.sort()
    for neighbors in incoming.values():
        neighbors.sort()
    indegree = {node: len(incoming[node]) for node in nodes}
    outdegree = {node: len(outgoing[node]) for node in nodes}
    active = set(nodes)
    sources = [node for node in nodes if indegree[node] == 0]
    sinks = [node for node in nodes if outdegree[node] == 0]
    heapq.heapify(sources)
    heapq.heapify(sinks)
    score_heap = [(-(outdegree[node] - indegree[node]), node) for node in nodes]
    heapq.heapify(score_heap)
    left: list[str] = []
    right: list[str] = []

    def refresh(node: str) -> None:
        if node not in active:
            return
        if indegree[node] == 0:
            heapq.heappush(sources, node)
        if outdegree[node] == 0:
            heapq.heappush(sinks, node)
        heapq.heappush(score_heap, (-(outdegree[node] - indegree[node]), node))

    def remove(node: str, destination: list[str]) -> None:
        active.remove(node)
        destination.append(node)
        for target in outgoing[node]:
            if target in active:
                indegree[target] -= 1
                refresh(target)
        for source in incoming[node]:
            if source in active:
                outdegree[source] -= 1
                refresh(source)

    def pop_valid(heap: list[str], *, source: bool) -> str | None:
        while heap:
            node = heapq.heappop(heap)
            if node not in active:
                continue
            degree = indegree[node] if source else outdegree[node]
            if degree == 0:
                return node
        return None

    while active:
        sink = pop_valid(sinks, source=False)
        if sink is not None:
            remove(sink, right)
            continue
        source = pop_valid(sources, source=True)
        if source is not None:
            remove(source, left)
            continue
        while score_heap:
            negative_score, node = heapq.heappop(score_heap)
            if node not in active:
                continue
            if negative_score != -(outdegree[node] - indegree[node]):
                continue
            remove(node, left)
            break
    return (*left, *reversed(right))


def _bounded_cycle_basis_coverage(
    nodes: tuple[str, ...],
    arcs: tuple[DependencyArc, ...],
) -> dict[PairKey, int]:
    adjacency = _arc_adjacency(arcs)
    state: dict[str, int] = {}
    path_nodes: list[str] = []
    path_arcs: list[DependencyArc] = []
    path_index: dict[str, int] = {}
    coverage: dict[PairKey, int] = defaultdict(int)
    cycle_count = 0
    edge_visits = 0
    for root in nodes:
        if state.get(root, 0) != 0:
            continue
        state[root] = 1
        path_index[root] = len(path_nodes)
        path_nodes.append(root)
        frames: list[tuple[str, int]] = [(root, 0)]
        while frames:
            node, next_index = frames[-1]
            neighbors = adjacency.get(node, ())
            if next_index >= len(neighbors):
                frames.pop()
                popped = path_nodes.pop()
                path_index.pop(popped)
                state[node] = 2
                if path_arcs and len(path_arcs) >= len(path_nodes):
                    path_arcs.pop()
                continue
            arc = neighbors[next_index]
            frames[-1] = (node, next_index + 1)
            target_state = state.get(arc.target, 0)
            if target_state == 0:
                state[arc.target] = 1
                path_index[arc.target] = len(path_nodes)
                path_nodes.append(arc.target)
                path_arcs.append(arc)
                frames.append((arc.target, 0))
                continue
            if target_state != 1:
                continue
            start = path_index[arc.target]
            cycle_arcs = (*path_arcs[start:], arc)
            if edge_visits + len(cycle_arcs) > _MAX_BASIS_EDGE_VISITS:
                return dict(coverage)
            for cycle_arc in cycle_arcs:
                coverage[cycle_arc.pair_key] += 1
            cycle_count += 1
            edge_visits += len(cycle_arcs)
            if cycle_count >= _MAX_BASIS_CYCLES:
                return dict(coverage)
    return dict(coverage)


def _arc_adjacency(
    arcs: Iterable[DependencyArc],
) -> dict[str, tuple[DependencyArc, ...]]:
    rows: dict[str, list[DependencyArc]] = defaultdict(list)
    for arc in arcs:
        rows[arc.source].append(arc)
    return {
        source: tuple(
            sorted(
                neighbors,
                key=lambda arc: (arc.target, arc.pair_key),
            )
        )
        for source, neighbors in rows.items()
    }


def _shortest_return_path(
    start: str,
    goal: str,
    adjacency: dict[str, tuple[DependencyArc, ...]],
    *,
    blocked: set[PairKey],
) -> tuple[DependencyArc, ...]:
    queue = deque([start])
    parent: dict[str, tuple[str, DependencyArc] | None] = {start: None}
    while queue:
        node = queue.popleft()
        for arc in adjacency.get(node, ()):
            if arc.pair_key in blocked or arc.target in parent:
                continue
            parent[arc.target] = (node, arc)
            if arc.target == goal:
                queue.clear()
                break
            queue.append(arc.target)
    if goal not in parent:
        return ()
    reversed_path: list[DependencyArc] = []
    node = goal
    while node != start:
        step = parent[node]
        assert step is not None
        previous, arc = step
        reversed_path.append(arc)
        node = previous
    return tuple(reversed(reversed_path))


__all__ = [
    "CycleBatch",
    "DependencyArc",
    "DependencyCycle",
    "DependencyGraphAnalysis",
    "DependencyGraphStats",
    "analyze_dependency_graph",
    "select_cycle_batch",
]

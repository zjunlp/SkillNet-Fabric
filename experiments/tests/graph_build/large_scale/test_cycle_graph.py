from __future__ import annotations

from dataclasses import dataclass

from skillfabric_experiments.graph_build.large_scale.cycle_graph import (
    analyze_dependency_graph,
    select_cycle_batch,
)


@dataclass(frozen=True)
class _Candidate:
    key: tuple[str, str]


@dataclass(frozen=True)
class _Decision:
    source_skill: str
    target_skill: str
    confidence: float = 0.8
    relation: str = "depend_on"

    @property
    def candidate(self) -> _Candidate:
        return _Candidate(tuple(sorted((self.source_skill, self.target_skill))))


def _edge(source: str, target: str, confidence: float = 0.8) -> _Decision:
    return _Decision(f"skill:{source}", f"skill:{target}", confidence)


def _two_triangles() -> list[_Decision]:
    return [
        _edge("a", "b", 0.9),
        _edge("b", "c", 0.9),
        _edge("c", "a", 0.9),
        _edge("d", "e", 0.2),
        _edge("e", "f", 0.2),
        _edge("f", "d", 0.2),
        _Decision("skill:x", "skill:y", relation="compose_with"),
    ]


def test_analysis_reports_only_cyclic_dependency_components() -> None:
    analysis = analyze_dependency_graph(_two_triangles())

    assert analysis.stats.node_count == 6
    assert analysis.stats.dependency_edge_count == 6
    assert analysis.stats.cyclic_scc_count == 2
    assert analysis.stats.cyclic_node_count == 6
    assert analysis.stats.cyclic_edge_count == 6
    assert analysis.stats.largest_scc_node_count == 3
    assert analysis.stats.approximate_feedback_edge_count == 2


def test_cycle_batch_is_deterministic_and_edge_disjoint() -> None:
    decisions = _two_triangles()

    first = select_cycle_batch(decisions, max_cycles=8)
    second = select_cycle_batch(list(reversed(decisions)), max_cycles=8)

    assert first == second
    assert len(first.cycles) == 2
    used: set[tuple[str, str]] = set()
    for cycle in first.cycles:
        assert cycle.pair_keys
        assert not used.intersection(cycle.pair_keys)
        used.update(cycle.pair_keys)
        assert all(
            left.target == right.source
            for left, right in zip(cycle.arcs, (*cycle.arcs[1:], cycle.arcs[0]), strict=True)
        )


def test_lower_confidence_independent_cycle_is_reviewed_first() -> None:
    batch = select_cycle_batch(_two_triangles(), max_cycles=2)

    assert [cycle.minimum_confidence for cycle in batch.cycles] == [0.2, 0.9]


def test_cycles_that_share_an_edge_are_not_selected_together() -> None:
    decisions = [
        _edge("a", "b"),
        _edge("b", "c"),
        _edge("c", "a"),
        _edge("a", "d"),
        _edge("d", "c"),
    ]

    batch = select_cycle_batch(decisions, max_cycles=8)

    assert len(batch.cycles) == 1
    assert ("skill:a", "skill:c") in batch.cycles[0].pair_keys


def test_batch_limit_is_validated_and_enforced() -> None:
    decisions = _two_triangles()

    assert len(select_cycle_batch(decisions, max_cycles=1).cycles) == 1

    try:
        select_cycle_batch(decisions, max_cycles=0)
    except ValueError as exc:
        assert str(exc) == "max_cycles must be a positive integer"
    else:
        raise AssertionError("zero max_cycles should fail")


def test_iterative_analysis_handles_a_100000_node_chain() -> None:
    decisions = [
        _Decision(f"skill:{index:06d}", f"skill:{index + 1:06d}") for index in range(100_000)
    ]

    analysis = analyze_dependency_graph(decisions)

    assert analysis.stats.node_count == 100_001
    assert analysis.stats.dependency_edge_count == 100_000
    assert analysis.stats.cyclic_scc_count == 0
    assert select_cycle_batch(decisions, max_cycles=8).cycles == ()


def test_acyclic_and_non_dependency_edges_produce_no_cycles() -> None:
    decisions = [
        _edge("a", "b"),
        _edge("b", "c"),
        _Decision("skill:c", "skill:a", relation="similar_to"),
    ]

    batch = select_cycle_batch(decisions, max_cycles=8)

    assert batch.cycles == ()
    assert batch.stats.cyclic_scc_count == 0

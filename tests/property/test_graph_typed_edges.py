"""Property test for typed-edge restriction on the Evidence Graph.

Feature: rdtii-aegis, Property 21

Property 21: Graph edges are restricted to the typed set.
*For any* relationship written to the Evidence Graph between findings/clauses, the
stored edge type is one of {supports, contradicts, amends, references,
supersedes}.

**Validates: Requirements 7.2**

The property is exercised against :class:`~aegis.graph.InMemoryEvidenceGraph`,
the driver-free backend, so it is proven without a live Neo4j connection. Two
complementary generators drive the property:

- ``valid_edges`` yields every accepted spelling of the five permitted edges
  (the :class:`~aegis.graph.EdgeType` enum itself plus case/whitespace variants
  of its value), establishing that accepted writes always land *inside* the
  typed set.
- ``invalid_edges`` yields anything outside the set (arbitrary text, the
  graph's non-typed structural edges, the empty string, and non-string values),
  establishing that a rejected write raises :class:`InvalidEdgeTypeError` and
  persists nothing -- so the graph can never hold an out-of-vocabulary edge.
"""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aegis.graph import EdgeType, InMemoryEvidenceGraph, InvalidEdgeTypeError
from aegis.graph.schema import TYPED_EDGES

# Minimum examples per the design convention for all correctness properties.
_MIN_EXAMPLES = 100

# The five lowercase edge values mandated by Requirement 7.2 -- the single set an
# accepted edge is allowed to belong to.
_VALID_VALUES = {e.value for e in EdgeType}

# Padding fragments that ``coerce_edge_type`` strips before matching, used to
# build whitespace-padded (but still valid) spellings of an edge value.
_PADDING = ["", " ", "  ", "\t", "\n", " \t ", "\n "]

# Non-typed structural edges that exist in the schema but are NOT part of the
# R7.2 typed vocabulary -- writing any of these as a graph link must be rejected.
_STRUCTURAL_EDGES = ["has_law", "contains", "about", "cites"]


@st.composite
def node_ids(draw: st.DrawFn) -> str:
    """Generate a small, arbitrary node identifier (link does not constrain it)."""
    return draw(st.text(max_size=8))


@st.composite
def valid_edges(draw: st.DrawFn) -> EdgeType | str:
    """Generate an accepted edge: the enum, or a case/whitespace spelling of it.

    Covers every form :func:`~aegis.graph.coerce_edge_type` accepts -- the
    :class:`EdgeType` member directly, and the lowercase/uppercase/title-case
    value optionally padded with surrounding whitespace -- so the positive side
    of the property spans the whole accepted input space.
    """
    member = draw(st.sampled_from(list(EdgeType)))
    style = draw(st.sampled_from(["enum", "lower", "upper", "title", "pad"]))
    if style == "enum":
        return member
    value = member.value
    if style == "upper":
        value = value.upper()
    elif style == "title":
        value = value.title()
    elif style == "pad":
        value = f"{draw(st.sampled_from(_PADDING))}{value}{draw(st.sampled_from(_PADDING))}"
    return value


# Anything outside the typed set: arbitrary text whose normalized form is not a
# permitted value, the non-typed structural edges, and non-string values.
invalid_edges = st.one_of(
    st.text(max_size=24).filter(lambda s: s.strip().lower() not in _VALID_VALUES),
    st.sampled_from(_STRUCTURAL_EDGES),
    st.sampled_from(["support", "supportss", "reference", "supersede", "amend"]),
    st.none(),
    st.integers(),
)


@st.composite
def link_operations(draw: st.DrawFn) -> tuple[str, str, object, bool]:
    """Generate a single link attempt tagged with whether it should be accepted."""
    src = draw(node_ids())
    dst = draw(node_ids())
    if draw(st.booleans()):
        return src, dst, draw(valid_edges()), True
    return src, dst, draw(invalid_edges), False


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(operations=st.lists(link_operations(), max_size=30))
def test_stored_edge_type_is_always_in_typed_set(
    operations: list[tuple[str, str, object, bool]],
) -> None:
    """Every edge the graph stores has a type drawn from the R7.2 typed set.

    Applies an arbitrary interleaving of valid and invalid link attempts. Valid
    attempts are accepted; invalid attempts must raise
    :class:`InvalidEdgeTypeError`. Afterwards, no matter the mix, every stored
    edge's type is one of the five permitted edges.

    Feature: rdtii-aegis, Property 21
    **Validates: Requirements 7.2**
    """
    graph = InMemoryEvidenceGraph()
    for src, dst, edge, is_valid in operations:
        if is_valid:
            graph.link(src, dst, edge)  # type: ignore[arg-type]
        else:
            with pytest.raises(InvalidEdgeTypeError):
                graph.link(src, dst, edge)  # type: ignore[arg-type]

    stored = graph.edges()
    stored_edge_types = {edge for (_src, _dst, edge) in stored}

    # The headline property: the stored edge-type set never escapes the typed set.
    assert stored_edge_types <= set(EdgeType)
    for edge_type in stored_edge_types:
        assert isinstance(edge_type, EdgeType)
        assert edge_type.value in _VALID_VALUES
        assert edge_type.relationship_type in TYPED_EDGES


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(src=node_ids(), dst=node_ids(), edge=valid_edges())
def test_valid_edge_representations_round_trip_into_the_typed_set(
    src: str, dst: str, edge: EdgeType | str
) -> None:
    """Any accepted spelling of an edge is stored as a typed-set member.

    Confirms the accepted-input side of the property in isolation: for every
    permitted edge representation, exactly one edge is recorded and its stored
    type is a genuine :class:`EdgeType` value within {supports, contradicts,
    amends, references, supersedes}.

    Feature: rdtii-aegis, Property 21
    **Validates: Requirements 7.2**
    """
    graph = InMemoryEvidenceGraph()
    graph.link(src, dst, edge)

    edges = graph.edges()
    assert len(edges) == 1
    (_src, _dst, stored_edge) = next(iter(edges))
    assert isinstance(stored_edge, EdgeType)
    assert stored_edge.value in _VALID_VALUES
    assert stored_edge.relationship_type in TYPED_EDGES


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(src=node_ids(), dst=node_ids(), edge=invalid_edges)
def test_out_of_vocabulary_edges_are_rejected_and_persist_nothing(
    src: str, dst: str, edge: object
) -> None:
    """Any edge outside the typed set is rejected and never stored.

    The complementary side of the property: an out-of-vocabulary edge raises
    :class:`InvalidEdgeTypeError` and leaves the graph empty, so no stored edge
    can ever fall outside {supports, contradicts, amends, references,
    supersedes}.

    Feature: rdtii-aegis, Property 21
    **Validates: Requirements 7.2**
    """
    graph = InMemoryEvidenceGraph()
    with pytest.raises(InvalidEdgeTypeError):
        graph.link(src, dst, edge)  # type: ignore[arg-type]
    assert graph.edge_count() == 0

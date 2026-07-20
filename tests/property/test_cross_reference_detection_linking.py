"""Property test for cross-reference detection and linking.

Feature: rdtii-aegis, Property 14

Property 14: Cross-reference detection and linking.
*For any* clause containing a synthesized inter-law citation of a known pattern,
the Cross-Reference Agent detects that reference target, and when the referenced
provision is present in the graph exactly one ``references`` edge links the
citing clause to the referenced provision.

**Validates: Requirements 4.1, 4.3**

The property is exercised against :class:`~aegis.agents.cross_reference.CrossReferenceAgent`
wired to an :class:`~aegis.graph.InMemoryEvidenceGraph` and an
:class:`~aegis.agents.cross_reference.InMemoryProvisionResolver`, the driver-free
backends, so it is proven without a live Neo4j connection, a browser, or spaCy.

A *smart* generator (:func:`synthesized_citations`) constructs only well-formed
inter-law citations of the shape the detector recognises — ``"<unit> <n>[<sub>]
of [the] <Title-Cased Act Title> [year]"`` — and embeds each in a clause wrapped
in citation-free filler. Because the synthesized components are known up front,
the test asserts both that the agent recovers exactly that reference target
(R4.1) and that resolving it against a graph in which the provision is present
yields exactly one citing-clause → provision ``references`` edge (R4.3).
"""

from __future__ import annotations

import string
from typing import NamedTuple

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aegis.agents.cross_reference import (
    CrossReferenceAgent,
    InMemoryProvisionResolver,
    ReferenceTarget,
    ResolutionStatus,
    detect_citations,
)
from aegis.graph import EdgeType, InMemoryEvidenceGraph
from aegis.models.document import Clause

# Minimum examples per the design convention for all correctness properties.
_MIN_EXAMPLES = 100

# Unit spellings the detector recognises (canonicalised internally). Mixed case
# and abbreviations exercise the case-insensitive, multi-spelling matcher (R4.1).
_UNIT_TOKENS = [
    "Section", "section", "Sec", "sec", "S", "s",
    "Article", "article", "Art", "art",
    "Regulation", "regulation", "Reg", "reg",
    "Clause", "clause", "Paragraph", "Para", "para",
    "Part", "Rule", "rule",
]

# Title-cased leading words for an act title; each starts uppercase so it matches
# the act-title sub-pattern. Deliberately disjoint from the legislative keywords
# so a leading word is never mistaken for the title's terminal keyword.
_TITLE_WORDS = [
    "Personal", "Data", "Protection", "Electronic", "Transactions", "Digital",
    "Trade", "Privacy", "Cyber", "Security", "National", "Commerce", "Consumer",
]

# Terminal legislative keyword that makes the "of <Act>" tail an inter-law
# reference rather than an internal cross-reference.
_ACT_KEYWORDS = [
    "Act", "Regulations", "Regulation", "Bill", "Code", "Ordinance",
    "Decree", "Law", "Rules",
]

# Optional trailing year/number forms accepted by the act-title pattern (kept
# comma-free so the synthesized title round-trips through detection unchanged).
_YEARS = ["", " 2012", " 2020", " 2008", " 1998"]

# Optional pinned subdivision(s) on the citation (e.g. "(1)", "(1)(a)").
_SUBDIVISIONS = ["", "(1)", "(2)", "(a)", "(b)", "(1)(a)"]

# Citation-free filler. Prefixes/suffixes are lowercase and contain no
# "<unit> <n> of <Title> <Keyword>" sequence, so the only citation in a clause
# is the synthesized one (keeping "exactly one edge" unambiguous).
_PREFIXES = [
    "the controller shall comply as required by",
    "an operator must observe the duties under",
    "compliance is mandated by",
    "this section operates subject to",
]
_SUFFIXES = [
    ".",
    " in every case.",
    " unless otherwise provided.",
    " for data processing.",
]

# Short node identifiers for the referenced provision node.
_node_ids = st.text(
    alphabet=string.ascii_letters + string.digits, min_size=1, max_size=10
)


class Synth(NamedTuple):
    """A synthesized citation plus the components used to build it.

    ``text`` is the full clause text; the remaining fields are the exact citation
    components the detector is expected to recover and the resolver is registered
    under, so detection and resolution can both be asserted precisely.
    """

    text: str
    unit: str
    identifier: str
    subdivision: str | None
    act_title: str


@st.composite
def synthesized_citations(draw: st.DrawFn) -> Synth:
    """Generate one well-formed inter-law citation embedded in a clause (R4.1).

    Composes a recognised ``<unit>``, a numeric ``<identifier>`` (optionally with
    a trailing letter such as ``12A``), an optional ``<subdivision>``, and a
    Title-cased ``<act_title>`` ending in a legislative keyword and optional year,
    then wraps the citation in citation-free filler. The exact components are
    returned alongside the text so the property can check the detector recovers
    precisely this target.
    """
    unit = draw(st.sampled_from(_UNIT_TOKENS))
    dot = draw(st.sampled_from(["", "."]))

    number = draw(st.integers(min_value=1, max_value=999))
    letter = draw(st.sampled_from(["", "A", "B", "C"]))
    identifier = f"{number}{letter}"

    sub = draw(st.sampled_from(_SUBDIVISIONS))

    n_words = draw(st.integers(min_value=1, max_value=3))
    words = [draw(st.sampled_from(_TITLE_WORDS)) for _ in range(n_words)]
    keyword = draw(st.sampled_from(_ACT_KEYWORDS))
    year = draw(st.sampled_from(_YEARS))
    act_title = " ".join(words) + " " + keyword + year

    the = draw(st.sampled_from(["", "the "]))
    citation = f"{unit}{dot} {identifier}{sub} of {the}{act_title}"

    prefix = draw(st.sampled_from(_PREFIXES))
    suffix = draw(st.sampled_from(_SUFFIXES))
    text = f"{prefix} {citation}{suffix}"

    return Synth(
        text=text,
        unit=unit,
        identifier=identifier,
        subdivision=(sub or None),
        act_title=act_title,
    )


def _make_clause(text: str, *, document_id: str = "doc-citing") -> Clause:
    """Build a citing clause whose offsets span the whole text."""
    return Clause.create(
        document_id=document_id,
        path=["Act", "S.10"],
        text=text,
        char_offset_start=0,
        char_offset_end=len(text),
        language="en",
    )


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(
    synth=synthesized_citations(),
    node_id=_node_ids,
    context=st.text(max_size=80),
)
def test_synthesized_citation_is_detected_and_linked(
    synth: Synth, node_id: str, context: str
) -> None:
    """Detected citation links the citing clause to its provision with one edge.

    R4.1 — the agent detects exactly the synthesized reference target: a single
    citation is recovered with the same unit, identifier, subdivision, and act
    title that were synthesized.

    R4.3 — with the referenced provision present in the graph, resolving the
    detected reference creates exactly one ``references`` edge from the citing
    clause to the referenced provision node (and nothing else).

    Feature: rdtii-aegis, Property 14
    **Validates: Requirements 4.1, 4.3**
    """
    graph = InMemoryEvidenceGraph()
    resolver = InMemoryProvisionResolver()
    resolver.register(
        act_title=synth.act_title,
        unit=synth.unit,
        identifier=synth.identifier,
        node_id=node_id,
        context_text=context,
    )
    agent = CrossReferenceAgent(graph, resolver)
    clause = _make_clause(synth.text)

    # ----- R4.1: the synthesized citation is detected exactly --------------- #
    targets = agent.detect(clause)
    assert len(targets) == 1
    target = targets[0]
    assert target.unit == synth.unit
    assert target.identifier == synth.identifier
    assert target.subdivision == synth.subdivision
    assert target.act_title == synth.act_title

    # ----- R4.3: present provision → exactly one references edge ------------ #
    refs = agent.process(clause)
    assert len(refs) == 1
    ref = refs[0]
    assert ref.status is ResolutionStatus.RESOLVED_IN_GRAPH
    assert ref.referenced_node_id == node_id
    assert ref.edge_created is True

    # The single stored edge is citing clause -> referenced provision (R4.3).
    assert graph.edges() == {(clause.clause_id, node_id, EdgeType.REFERENCES)}
    assert graph.edge_count() == 1


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(synth=synthesized_citations(), node_id=_node_ids)
def test_reference_edge_is_singular_under_repeated_processing(
    synth: Synth, node_id: str
) -> None:
    """Resolving a present provision yields a single edge, even repeatedly (R4.3).

    The property guarantees *exactly one* ``references`` edge between the citing
    clause and the referenced provision. Processing the same clause twice must
    therefore still leave a single edge — the edge write is idempotent, so a
    detected-and-resolved citation never accumulates duplicate links.

    Feature: rdtii-aegis, Property 14
    **Validates: Requirements 4.1, 4.3**
    """
    graph = InMemoryEvidenceGraph()
    resolver = InMemoryProvisionResolver()
    resolver.register(
        act_title=synth.act_title,
        unit=synth.unit,
        identifier=synth.identifier,
        node_id=node_id,
    )
    agent = CrossReferenceAgent(graph, resolver)
    clause = _make_clause(synth.text)

    first = agent.process(clause)
    second = agent.process(clause)

    # Detected and resolved on both passes (R4.1, R4.2).
    assert len(first) == 1 and len(second) == 1
    assert first[0].status is ResolutionStatus.RESOLVED_IN_GRAPH
    assert second[0].status is ResolutionStatus.RESOLVED_IN_GRAPH

    # Still exactly one references edge after repeated processing (R4.3).
    assert graph.edge_count() == 1
    assert graph.edges() == {(clause.clause_id, node_id, EdgeType.REFERENCES)}


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(synth=synthesized_citations())
def test_detection_recovers_the_synthesized_target(synth: Synth) -> None:
    """The detector always recovers the synthesized citation target (R4.1).

    Independently of the graph, detecting over the clause text yields the exact
    normalized reference target that was synthesized — the detection half of the
    property, isolated from resolution.

    Feature: rdtii-aegis, Property 14
    **Validates: Requirements 4.1**
    """
    expected_key = ReferenceTarget(
        raw_text="synthetic",
        unit=synth.unit,
        identifier=synth.identifier,
        act_title=synth.act_title,
    ).match_key

    targets = detect_citations(synth.text)

    assert len(targets) == 1
    assert targets[0].match_key == expected_key

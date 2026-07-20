"""Unit tests for the Evidence Graph Service writes (task 8.1).

Covers finding upsert (R7.1) and typed-edge linking restricted to the five
Requirement 7.2 edge types {supports, contradicts, amends, references,
supersedes}. The in-memory implementation keeps these fast and driver-free; a
fake Cypher session exercises the Neo4j-backed writes without a live database.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from aegis.graph import (
    EdgeType,
    InMemoryEvidenceGraph,
    InvalidEdgeTypeError,
    Neo4jEvidenceGraph,
    coerce_edge_type,
    make_finding_id,
)
from aegis.graph.schema import TYPED_EDGES
from aegis.models import (
    AuthorityTier,
    Citation,
    Finding,
    FindingType,
    HumanSignoff,
    VerificationPath,
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def make_citation(
    *,
    sha256: str | None = None,
    start: int = 0,
    end: int = 120,
) -> Citation:
    return Citation(
        document_title="Personal Data Protection Act 2012",
        source_url="https://sso.agc.gov.sg/Act/PDPA2012",
        retrieval_timestamp=datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
        document_sha256=sha256 or ("a" * 64),
        article="Part IX",
        section="26",
        char_offset_start=start,
        char_offset_end=end,
        authority_tier=AuthorityTier.TIER_1,
    )


def make_finding(
    *,
    jurisdiction: str = "Singapore",
    indicator: str = "6.4",
    finding_type: FindingType = FindingType.POSITIVE,
    confidence: float = 0.91,
    citation: Citation | None = None,
    signed_off: bool = False,
) -> Finding:
    verbatim = (
        "An organisation shall protect personal data in its possession or under "
        "its control by making reasonable security arrangements to prevent "
        "unauthorised access collection use disclosure copying modification or "
        "disposal of the personal data."
    )
    signoff = (
        HumanSignoff(
            reviewer_id="analyst-7",
            decision="APPROVE",
            timestamp=datetime(2026, 1, 3, tzinfo=timezone.utc),
        )
        if signed_off
        else None
    )
    return Finding(
        jurisdiction=jurisdiction,
        indicator=indicator,
        finding=finding_type,
        confidence=confidence,
        citation=citation or make_citation(),
        verbatim_text=verbatim,
        reasoning="The clause mandates reasonable security arrangements for personal data.",
        temporal_status="CURRENT (amended 2020)",
        verification_path=VerificationPath(
            llm_found=True, keyword_baseline_found=True, paths_agree=True
        ),
        human_signoff=signoff,
    )


# --------------------------------------------------------------------------- #
# Edge-type coercion / restriction (R7.2)
# --------------------------------------------------------------------------- #


def test_edge_type_members_match_schema_typed_edges() -> None:
    """The EdgeType enum must mirror the deploy-time typed-edge vocabulary."""
    assert {e.relationship_type for e in EdgeType} == set(TYPED_EDGES)
    assert {e.value for e in EdgeType} == {
        "supports",
        "contradicts",
        "amends",
        "references",
        "supersedes",
    }


@pytest.mark.parametrize(
    "raw",
    ["supports", "SUPPORTS", "Supports", " contradicts ", "amends", "REFERENCES"],
)
def test_coerce_edge_type_accepts_permitted_edges(raw: str) -> None:
    assert isinstance(coerce_edge_type(raw), EdgeType)


def test_coerce_edge_type_passes_through_enum() -> None:
    assert coerce_edge_type(EdgeType.SUPERSEDES) is EdgeType.SUPERSEDES


@pytest.mark.parametrize(
    "bad",
    ["has_law", "contains", "cites", "about", "", "support", "referencess", None, 42],
)
def test_coerce_edge_type_rejects_anything_else(bad: object) -> None:
    with pytest.raises(InvalidEdgeTypeError):
        coerce_edge_type(bad)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# make_finding_id (R7.1, R15.3)
# --------------------------------------------------------------------------- #


def test_finding_id_is_deterministic_and_content_addressed() -> None:
    f1 = make_finding()
    f2 = make_finding()
    assert make_finding_id(f1) == make_finding_id(f2)
    assert len(make_finding_id(f1)) == 64


def test_finding_id_changes_with_identity_fields() -> None:
    base = make_finding()
    other_indicator = make_finding(indicator="7.1")
    other_jurisdiction = make_finding(jurisdiction="India")
    other_offsets = make_finding(citation=make_citation(start=10, end=200))
    assert make_finding_id(base) != make_finding_id(other_indicator)
    assert make_finding_id(base) != make_finding_id(other_jurisdiction)
    assert make_finding_id(base) != make_finding_id(other_offsets)


# --------------------------------------------------------------------------- #
# InMemoryEvidenceGraph.upsert_finding (R7.1)
# --------------------------------------------------------------------------- #


def test_upsert_finding_stores_node_and_returns_id() -> None:
    graph = InMemoryEvidenceGraph()
    finding = make_finding()

    node_id = graph.upsert_finding(finding)

    assert node_id == make_finding_id(finding)
    assert graph.finding_count() == 1
    stored = graph.get_finding(node_id)
    assert stored is not None
    assert stored.indicator == "6.4"


def test_upsert_finding_projects_node_properties() -> None:
    graph = InMemoryEvidenceGraph()
    finding = make_finding(signed_off=True)

    node_id = graph.upsert_finding(finding)
    props = graph.node_props(node_id)

    assert props is not None
    assert props["finding_id"] == node_id
    assert props["indicator_id"] == "6.4"
    assert props["finding_type"] == "POSITIVE"
    assert props["confidence"] == pytest.approx(0.91)
    assert props["llm_found"] is True
    assert props["keyword_found"] is True
    assert props["paths_agree"] is True
    assert props["human_signoff_reviewer"] == "analyst-7"
    assert props["human_signoff_decision"] == "APPROVE"
    assert props["human_signoff_ts"] is not None


def test_upsert_without_signoff_leaves_signoff_props_none() -> None:
    graph = InMemoryEvidenceGraph()
    props = graph.node_props(graph.upsert_finding(make_finding(signed_off=False)))
    assert props is not None
    assert props["human_signoff_reviewer"] is None
    assert props["human_signoff_decision"] is None
    assert props["human_signoff_ts"] is None


def test_upsert_is_idempotent_for_same_logical_finding() -> None:
    graph = InMemoryEvidenceGraph()
    first = graph.upsert_finding(make_finding(confidence=0.81))
    # Re-upsert the same logical finding with an updated confidence.
    second = graph.upsert_finding(make_finding(confidence=0.95))

    assert first == second  # same node id
    assert graph.finding_count() == 1  # replaced in place, not duplicated
    props = graph.node_props(second)
    assert props is not None
    assert props["confidence"] == pytest.approx(0.95)


def test_distinct_findings_create_distinct_nodes() -> None:
    graph = InMemoryEvidenceGraph()
    graph.upsert_finding(make_finding(indicator="6.4"))
    graph.upsert_finding(make_finding(indicator="7.1"))
    assert graph.finding_count() == 2


def test_get_finding_returns_none_for_unknown_node() -> None:
    graph = InMemoryEvidenceGraph()
    assert graph.get_finding("f" * 64) is None
    assert graph.node_props("f" * 64) is None


# --------------------------------------------------------------------------- #
# InMemoryEvidenceGraph.link (R7.2)
# --------------------------------------------------------------------------- #


def test_link_stores_typed_edge() -> None:
    graph = InMemoryEvidenceGraph()
    graph.link("clause-a", "indicator-6.4", EdgeType.SUPPORTS)
    assert graph.edge_count() == 1
    assert ("clause-a", "indicator-6.4", EdgeType.SUPPORTS) in graph.edges()


def test_link_accepts_string_edge_names() -> None:
    graph = InMemoryEvidenceGraph()
    graph.link("a", "b", "contradicts")
    graph.link("c", "d", "REFERENCES")
    edges = graph.edges()
    assert ("a", "b", EdgeType.CONTRADICTS) in edges
    assert ("c", "d", EdgeType.REFERENCES) in edges


def test_link_is_idempotent() -> None:
    graph = InMemoryEvidenceGraph()
    graph.link("a", "b", EdgeType.AMENDS)
    graph.link("a", "b", "amends")
    assert graph.edge_count() == 1


@pytest.mark.parametrize("bad_edge", ["has_law", "contains", "cites", "", "supportss"])
def test_link_rejects_non_typed_edges(bad_edge: str) -> None:
    graph = InMemoryEvidenceGraph()
    with pytest.raises(InvalidEdgeTypeError):
        graph.link("a", "b", bad_edge)
    assert graph.edge_count() == 0  # nothing persisted on rejection


# --------------------------------------------------------------------------- #
# Neo4jEvidenceGraph over an injected fake Cypher session
# --------------------------------------------------------------------------- #


class FakeSession:
    """Minimal CypherRunner double recording (query, params) pairs."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, object]]] = []

    def run(self, query: str, /, **parameters: object) -> None:
        self.calls.append((query, dict(parameters)))


def test_neo4j_upsert_merges_on_finding_id() -> None:
    session = FakeSession()
    graph = Neo4jEvidenceGraph(session)
    finding = make_finding()

    node_id = graph.upsert_finding(finding)

    assert node_id == make_finding_id(finding)
    assert len(session.calls) == 1
    query, params = session.calls[0]
    assert "MERGE (f:Finding {finding_id: $finding_id})" in query
    assert params["finding_id"] == node_id
    assert isinstance(params["props"], dict)
    assert params["props"]["indicator_id"] == "6.4"


def test_neo4j_link_interpolates_only_validated_relationship_type() -> None:
    session = FakeSession()
    graph = Neo4jEvidenceGraph(session)

    graph.link("src-id", "dst-id", EdgeType.SUPERSEDES)

    assert len(session.calls) == 1
    query, params = session.calls[0]
    assert "-[:SUPERSEDES]->" in query
    assert params == {"src": "src-id", "dst": "dst-id"}


def test_neo4j_link_rejects_bad_edge_without_running_query() -> None:
    session = FakeSession()
    graph = Neo4jEvidenceGraph(session)
    with pytest.raises(InvalidEdgeTypeError):
        graph.link("a", "b", "has_law")
    assert session.calls == []  # no Cypher executed on rejection

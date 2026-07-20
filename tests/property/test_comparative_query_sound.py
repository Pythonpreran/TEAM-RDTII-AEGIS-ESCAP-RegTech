"""Property test for sound, graph-only comparative queries.

Feature: rdtii-aegis, Property 22

Property 22: Comparative queries are sound and graph-only.
*For any* comparative query over an indicator and a list of jurisdictions, every
returned finding belongs to a requested jurisdiction, all stored matching
findings are returned, the result set is empty when there are no matches, and no
result is ever substituted from a non-graph source.

**Validates: Requirements 7.3, 7.4**

The property is exercised against :class:`~aegis.graph.InMemoryEvidenceGraph`,
the driver-free backend, so it is proven without a live Neo4j connection. A
:func:`findings` strategy populates the graph with an arbitrary mix of findings
across jurisdictions, indicators, and finding types (including the absence
result types), and the query is then driven over an arbitrary indicator and an
arbitrary list of jurisdictions — including jurisdictions/indicators that match
nothing — so the soundness, completeness, emptiness, and no-substitution
guarantees are checked together.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aegis.graph import InMemoryEvidenceGraph, make_finding_id
from aegis.models import (
    AuthorityTier,
    Citation,
    Finding,
    FindingType,
    VerificationPath,
)

# Minimum examples per the design convention for all correctness properties.
_MIN_EXAMPLES = 100

# A small universe of jurisdictions/indicators keeps collisions (and therefore
# real matches) frequent while still spanning the prototype's jurisdictions.
_JURISDICTIONS = ["Singapore", "Thailand", "India", "Kenya", "Brazil"]
_INDICATORS = ["6.1", "6.2", "6.4", "7.1", "7.3"]

# A jurisdiction / indicator that is never stored, used to drive guaranteed-empty
# queries that must never be padded with a fabricated substitute (R7.4).
_ABSENT_JURISDICTION = "Atlantis"
_ABSENT_INDICATOR = "99.9"

# A >=20-word verbatim quote so POSITIVE findings satisfy the R3.4 invariant.
_VERBATIM = (
    "An organisation shall protect personal data in its possession or under its "
    "control by making reasonable security arrangements to prevent unauthorised "
    "access collection use or disclosure of the personal data it holds."
)


@st.composite
def findings(draw: st.DrawFn) -> Finding:
    """Generate a valid :class:`Finding` spanning the query input space.

    Jurisdiction and indicator are drawn from the small shared universe so the
    same indicator/jurisdiction recurs across findings (producing genuine
    multi-jurisdiction matches). The finding type spans POSITIVE and both absence
    types, with a confidence that respects each type's construction invariant.
    The SHA-256 and character offsets vary so distinct findings map to distinct
    content-addressed graph nodes.
    """
    finding_type = draw(st.sampled_from(list(FindingType)))
    if finding_type is FindingType.POSITIVE:
        confidence = draw(
            st.floats(min_value=0.6, max_value=1.0, allow_nan=False, allow_infinity=False)
        )
    elif finding_type is FindingType.NO_EVIDENCE:
        confidence = 0.0  # R3.8 invariant
    else:  # NO_EVIDENCE_FOUND — no construction-time confidence constraint
        confidence = draw(
            st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)
        )

    start = draw(st.integers(min_value=0, max_value=500))
    end = start + draw(st.integers(min_value=0, max_value=500))
    sha256 = draw(st.text(alphabet="0123456789abcdef", min_size=64, max_size=64))

    citation = Citation(
        document_title="Source Act",
        source_url="https://example.gov/doc",
        retrieval_timestamp=datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC),
        document_sha256=sha256,
        article="Part IX",
        section="26",
        char_offset_start=start,
        char_offset_end=end,
        authority_tier=draw(st.sampled_from(list(AuthorityTier))),
    )
    return Finding(
        jurisdiction=draw(st.sampled_from(_JURISDICTIONS)),
        indicator=draw(st.sampled_from(_INDICATORS)),
        finding=finding_type,
        confidence=confidence,
        citation=citation,
        verbatim_text=_VERBATIM,
        reasoning="The clause maps to the indicator under evaluation.",
        temporal_status="CURRENT",
        verification_path=VerificationPath(
            llm_found=True, keyword_baseline_found=True, paths_agree=True
        ),
    )


def _store_all(
    graph: InMemoryEvidenceGraph, finding_list: list[Finding]
) -> dict[str, Finding]:
    """Upsert every finding and return the resulting node_id -> finding map.

    Iterating in upsert order with later writes overwriting earlier ones mirrors
    the graph's own idempotent upsert behaviour, so the map is an exact model of
    what the graph stores.
    """
    stored: dict[str, Finding] = {}
    for finding in finding_list:
        node_id = graph.upsert_finding(finding)
        assert node_id == make_finding_id(finding)
        stored[node_id] = finding
    return stored


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(
    finding_list=st.lists(findings(), max_size=20),
    queried_indicator=st.sampled_from([*_INDICATORS, _ABSENT_INDICATOR]),
    requested=st.lists(
        st.sampled_from([*_JURISDICTIONS, _ABSENT_JURISDICTION]), max_size=6
    ),
)
def test_comparative_query_is_sound_and_graph_only(
    finding_list: list[Finding],
    queried_indicator: str,
    requested: list[str],
) -> None:
    """compare() returns exactly the stored matches, grouped, with nothing else.

    For an arbitrary graph and an arbitrary (indicator, jurisdictions) query:

    * every returned finding belongs to a *requested* jurisdiction and carries
      the *queried* indicator (soundness, R7.3);
    * the set of returned findings equals exactly the set of stored findings that
      match the query — every match is returned (completeness, R7.3) and nothing
      outside the graph is ever substituted in (R7.4);
    * the result set is empty when there are no matches (R7.4).

    Feature: rdtii-aegis, Property 22
    **Validates: Requirements 7.3, 7.4**
    """
    graph = InMemoryEvidenceGraph()
    stored = _store_all(graph, finding_list)

    result = graph.compare(queried_indicator, requested)

    # The in-memory backend reads only from the graph and cannot raise a query
    # execution error, so this is always a success result (the R7.5 error shape
    # is covered separately by the graph query-error unit test).
    assert not result.is_error

    requested_set = set(requested)

    # The ground truth, computed directly from what the graph stores: the node
    # ids that match the query, grouped by jurisdiction (only jurisdictions with
    # at least one match appear).
    expected_by_juris: dict[str, set[str]] = {}
    for node_id, finding in stored.items():
        if finding.indicator == queried_indicator and finding.jurisdiction in requested_set:
            expected_by_juris.setdefault(finding.jurisdiction, set()).add(node_id)
    all_expected_ids = set().union(*expected_by_juris.values()) if expected_by_juris else set()

    # Walk the returned structure: soundness of every returned item.
    returned_ids: set[str] = set()
    actual_by_juris: dict[str, set[str]] = {}
    for group in result.results:
        # Only requested jurisdictions are ever grouped (R7.3).
        assert group.jurisdiction in requested_set
        # A jurisdiction group is never emitted empty.
        assert group.findings
        ids = set()
        for detail in group.findings:
            # Every returned node exists in the graph — never fabricated (R7.4).
            assert detail.node_id in stored
            # The returned detail matches the queried indicator and the group's
            # jurisdiction, read straight from the stored provenance.
            assert detail.provenance.indicator == queried_indicator
            assert detail.provenance.jurisdiction == group.jurisdiction
            ids.add(detail.node_id)
        actual_by_juris[group.jurisdiction] = ids
        returned_ids |= ids

    # Completeness + no-substitution: the returned ids are *exactly* the stored
    # matches, grouped identically (R7.3, R7.4).
    assert returned_ids == all_expected_ids
    assert actual_by_juris == expected_by_juris

    # Emptiness: no matches ⇒ empty result set, never a substitute (R7.4).
    if not all_expected_ids:
        assert result.results == []


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(
    finding_list=st.lists(findings(), max_size=20),
    requested=st.lists(st.sampled_from(_JURISDICTIONS), max_size=6),
)
def test_unmatched_query_returns_empty_and_never_substitutes(
    finding_list: list[Finding],
    requested: list[str],
) -> None:
    """A query for an indicator no finding carries yields an empty result set.

    No matter how many findings the graph holds, comparing on an indicator that
    is never stored returns an empty ``results`` list — the graph never pads the
    answer with a fabricated or non-graph substitute (R7.4).

    Feature: rdtii-aegis, Property 22
    **Validates: Requirements 7.3, 7.4**
    """
    graph = InMemoryEvidenceGraph()
    _store_all(graph, finding_list)

    result = graph.compare(_ABSENT_INDICATOR, requested)

    assert not result.is_error
    assert result.results == []

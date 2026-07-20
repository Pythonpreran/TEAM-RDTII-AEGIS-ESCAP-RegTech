"""Property test for negative-evidence determination and audit trail.

Feature: rdtii-aegis, Property 19

Property 19: Negative-evidence determination and audit trail.
*For any* evaluation with zero corpus matches, adequate coverage, and external
confirmation of absence, the result is NO_EVIDENCE_FOUND with the indicator
scored positive-for-absence, and the recorded audit trail's document and portal
counts equal the input search statistics.

**Validates: Requirements 6.3, 6.5, 6.6**

The property is exercised directly against the already-implemented
:class:`NegativeEvidenceAgent` (``aegis.agents.negative_evidence``). The external
known-legislation reference is the injected :class:`InMemoryExternalReference`
double, so the 100+ iterations run without network access and deterministically
(per the design's PBT conventions: mock Ollama/Neo4j/Qdrant in property tests).

To put every generated case on the determination path the test constrains the
input space to the property's precondition:

1. **Zero corpus matches** -- ``relevant_clause_count == 0`` so the trigger guard
   (R6.1) always initiates a determination.
2. **Adequate coverage** -- ``docs_scanned >= 1`` *and* ``portals_crawled >= 1``
   so the coverage guard (R6.2) never withholds.
3. **External confirmation of absence** -- the in-memory reference is built with
   an *empty* known-legislation set, so ``check`` reports
   ``confirms_absence=True`` for every ``(jurisdiction, indicator)`` pair.

Given that precondition the test asserts the three post-conditions of the
property: the NO_EVIDENCE_FOUND determination (R6.5), the positive-for-absence
score (R6.5), and the audit trail whose document/portal counts equal the input
search statistics (R6.3, R6.6).
"""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aegis.agents import (
    CrawlStats,
    InMemoryExternalReference,
    NegativeEvidenceAgent,
    NegativeEvidenceOutcome,
)
from aegis.models import FindingType

# Minimum examples per the design convention for all correctness properties.
_MIN_EXAMPLES = 100


# --------------------------------------------------------------------------- #
# Strategies
# --------------------------------------------------------------------------- #

# Jurisdiction names: a mix of the registered jurisdictions and arbitrary
# non-empty text (including mixed case, to exercise the case-insensitive lookup).
_jurisdictions = st.one_of(
    st.sampled_from(["Singapore", "Thailand", "India", "Kenya", "Brazil"]),
    st.text(min_size=1, max_size=20),
)

# Indicator identifiers: the mandatory Pillar 6/7 indicators plus arbitrary
# bonus-indicator-like labels, since the determination path is indicator-agnostic.
_indicators = st.one_of(
    st.sampled_from(["6.1", "6.2", "6.3", "6.4", "6.5", "7.1", "7.2", "7.3", "7.4"]),
    st.text(min_size=1, max_size=10),
)


@st.composite
def _adequate_coverage(draw: st.DrawFn) -> CrawlStats:
    """Search statistics with adequate coverage: docs >= 1 AND portals >= 1.

    This is exactly the coverage-guard precondition (R6.2) under which a
    determination is reached, so every generated case lands on the
    NO_EVIDENCE_FOUND path rather than being withheld.
    """
    docs = draw(st.integers(min_value=1, max_value=5000))
    portals = draw(st.integers(min_value=1, max_value=200))
    return CrawlStats(docs_scanned=docs, portals_crawled=portals)


def _confirming_agent() -> NegativeEvidenceAgent:
    """Agent whose external reference confirms absence for any pair (R6.4).

    Built with an empty known-legislation set, so ``check`` always reports
    ``confirms_absence=True`` -- the external world corroborates the empty
    corpus scan.
    """
    return NegativeEvidenceAgent(InMemoryExternalReference(set()))


# --------------------------------------------------------------------------- #
# Property 19
# --------------------------------------------------------------------------- #


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(
    jurisdiction=_jurisdictions,
    indicator=_indicators,
    stats=_adequate_coverage(),
)
def test_confirmed_absence_is_no_evidence_with_faithful_audit_trail(
    jurisdiction: str, indicator: str, stats: CrawlStats
) -> None:
    """Zero matches + adequate coverage + external confirmation ⇒ determination.

    Feature: rdtii-aegis, Property 19
    **Validates: Requirements 6.3, 6.5, 6.6**
    """
    agent = _confirming_agent()

    result = agent.evaluate(
        jurisdiction,
        indicator,
        stats,
        relevant_clause_count=0,
    )

    # R6.5: confirmed absence ⇒ NO_EVIDENCE_FOUND, scored positive-for-absence,
    # tied to the canonical finding taxonomy.
    assert result.outcome is NegativeEvidenceOutcome.NO_EVIDENCE_FOUND
    assert result.positive_for_absence is True
    assert result.finding_type is FindingType.NO_EVIDENCE_FOUND

    # The determination was initiated on adequate coverage (R6.1, R6.2).
    assert result.initiated is True
    assert result.coverage_sufficient is True
    assert result.insufficient_coverage_reported is False

    # R6.3, R6.6: the recorded audit trail's document and portal counts equal the
    # input search statistics exactly.
    assert result.audit_trail.documents_scanned == stats.docs_scanned
    assert result.audit_trail.portals_crawled == stats.portals_crawled

    # The audit trail identifies the evaluated jurisdiction/indicator and records
    # the external cross-check that corroborated the absence (R6.4, R6.6).
    assert result.audit_trail.jurisdiction == jurisdiction
    assert result.audit_trail.indicator == indicator
    assert result.audit_trail.external_reference is not None
    assert result.audit_trail.external_reference.confirms_absence is True

    # A confirmed absence carries a defined, bounded confidence (R6.7).
    assert 0.0 <= result.confidence <= 1.0

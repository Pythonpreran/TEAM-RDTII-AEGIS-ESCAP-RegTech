"""Unit tests for the Negative Evidence Agent (task 13.1).

Covers the four determination branches of Requirement 6:

- Trigger guard: only initiate on zero relevant clauses (R6.1).
- Coverage guard: withhold + report insufficient coverage when docs or portals
  scanned is zero (R6.2).
- Determination: zero matches + external confirmation ⇒ NO_EVIDENCE_FOUND scored
  positive-for-absence, with an audit trail of counts (R6.3, R6.5, R6.6).
- Confidence is monotonically non-decreasing in sources searched (R6.7).

The external known-legislation reference is the injected in-memory double so the
tests run without network access.
"""

from __future__ import annotations

import pytest

from aegis.agents import (
    CrawlStats,
    InMemoryExternalReference,
    NegativeEvidenceAgent,
    NegativeEvidenceOutcome,
)
from aegis.models import FindingType


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def confirming_agent(half_saturation: float = 10.0) -> NegativeEvidenceAgent:
    """Agent whose external reference confirms absence for any pair."""
    return NegativeEvidenceAgent(
        InMemoryExternalReference(set()), half_saturation=half_saturation
    )


def contradicting_agent() -> NegativeEvidenceAgent:
    """Agent whose external reference knows of legislation for (Singapore, 6.4)."""
    return NegativeEvidenceAgent(
        InMemoryExternalReference({("Singapore", "6.4")})
    )


# --------------------------------------------------------------------------- #
# R6.1 — trigger guard
# --------------------------------------------------------------------------- #


def test_not_initiated_when_relevant_clauses_found() -> None:
    agent = confirming_agent()
    result = agent.evaluate(
        "Singapore",
        "6.4",
        CrawlStats(docs_scanned=12, portals_crawled=2),
        relevant_clause_count=3,
    )
    assert result.outcome is NegativeEvidenceOutcome.NOT_INITIATED
    assert result.initiated is False
    assert result.positive_for_absence is False
    assert result.confidence == 0.0
    assert result.finding_type is None
    # Audit trail still records what was searched.
    assert result.audit_trail.documents_scanned == 12
    assert result.audit_trail.portals_crawled == 2


# --------------------------------------------------------------------------- #
# R6.2 — coverage guard
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("docs", "portals"),
    [(0, 5), (5, 0), (0, 0)],
)
def test_insufficient_coverage_withholds_determination(docs: int, portals: int) -> None:
    agent = confirming_agent()
    result = agent.evaluate(
        "Thailand",
        "7.1",
        CrawlStats(docs_scanned=docs, portals_crawled=portals),
        relevant_clause_count=0,
    )
    assert result.outcome is NegativeEvidenceOutcome.INSUFFICIENT_COVERAGE
    assert result.initiated is True
    assert result.coverage_sufficient is False
    assert result.insufficient_coverage_reported is True
    assert result.positive_for_absence is False
    assert result.finding_type is None
    # No external check is consulted when coverage is inadequate.
    assert result.audit_trail.external_reference is None


# --------------------------------------------------------------------------- #
# R6.3, R6.5, R6.6 — determination and audit trail
# --------------------------------------------------------------------------- #


def test_confirmed_absence_emits_no_evidence_found() -> None:
    agent = confirming_agent()
    stats = CrawlStats(docs_scanned=20, portals_crawled=4)
    result = agent.evaluate("Kenya", "6.2", stats, relevant_clause_count=0)

    assert result.outcome is NegativeEvidenceOutcome.NO_EVIDENCE_FOUND
    assert result.finding_type is FindingType.NO_EVIDENCE_FOUND
    assert result.positive_for_absence is True
    assert result.coverage_sufficient is True
    assert result.insufficient_coverage_reported is False
    assert 0.0 < result.confidence < 1.0
    # Audit trail counts equal the input search statistics (R6.6).
    assert result.audit_trail.documents_scanned == 20
    assert result.audit_trail.portals_crawled == 4
    assert result.audit_trail.external_reference is not None
    assert result.audit_trail.external_reference.confirms_absence is True


def test_external_contradiction_yields_inconclusive() -> None:
    agent = contradicting_agent()
    result = agent.evaluate(
        "Singapore",
        "6.4",
        CrawlStats(docs_scanned=30, portals_crawled=5),
        relevant_clause_count=0,
    )
    assert result.outcome is NegativeEvidenceOutcome.INCONCLUSIVE
    assert result.positive_for_absence is False
    assert result.confidence == 0.0
    assert result.finding_type is None
    assert result.audit_trail.external_reference is not None
    assert result.audit_trail.external_reference.confirms_absence is False


def test_external_reference_is_case_insensitive_on_jurisdiction() -> None:
    agent = contradicting_agent()  # knows (Singapore, 6.4)
    result = agent.evaluate(
        "singapore",
        "6.4",
        CrawlStats(docs_scanned=10, portals_crawled=3),
        relevant_clause_count=0,
    )
    assert result.outcome is NegativeEvidenceOutcome.INCONCLUSIVE


# --------------------------------------------------------------------------- #
# R6.7 — confidence monotonicity
# --------------------------------------------------------------------------- #


def test_confidence_is_monotonic_in_sources() -> None:
    agent = confirming_agent()
    confidences = [
        agent.evaluate(
            "Brazil",
            "6.1",
            CrawlStats(docs_scanned=d, portals_crawled=1),
            relevant_clause_count=0,
        ).confidence
        for d in (1, 5, 10, 50, 200)
    ]
    # Non-decreasing across increasing source counts.
    assert confidences == sorted(confidences)
    # Strictly increasing here since each step adds sources.
    assert all(b > a for a, b in zip(confidences, confidences[1:]))


def test_more_sources_never_lowers_confidence_vs_fewer() -> None:
    agent = confirming_agent()
    fewer = agent.evaluate(
        "India",
        "7.3",
        CrawlStats(docs_scanned=2, portals_crawled=1),
        relevant_clause_count=0,
    ).confidence
    more = agent.evaluate(
        "India",
        "7.3",
        CrawlStats(docs_scanned=40, portals_crawled=6),
        relevant_clause_count=0,
    ).confidence
    assert more >= fewer


def test_half_saturation_must_be_positive() -> None:
    with pytest.raises(ValueError, match="half_saturation"):
        NegativeEvidenceAgent(InMemoryExternalReference(set()), half_saturation=0)

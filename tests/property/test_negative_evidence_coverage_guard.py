"""Property test for the negative-evidence search-coverage guard.

Feature: rdtii-aegis, Property 18

Property 18: Negative evidence requires search coverage.
*For any* negative-evidence evaluation where documents scanned is zero or portals
crawled is zero, no NO_EVIDENCE_FOUND determination is produced and insufficient
search coverage is reported.

**Validates: Requirements 6.2**

The property is exercised against :class:`~aegis.agents.NegativeEvidenceAgent`,
the pure decision function over a corpus-scan result and a :class:`CrawlStats`
coverage summary. The agent's only external dependency -- the
known-legislation reference -- is mocked through the injected
:class:`ExternalLegislationReference` protocol, so the property runs with no
network access.

Two complementary generators drive the property:

- ``inadequate_coverage_stats`` yields every shape of *insufficient* coverage
  required by R6.2: zero documents (with any portal count), zero portals (with
  any document count), and the doubly-empty search. These are the inputs for
  which a determination must be withheld.
- ``relevant_clause_counts`` separates the two conjuncts of the property. With
  zero relevant clauses a determination is *initiated* and the coverage guard
  must fire (``INSUFFICIENT_COVERAGE``); with any clause count the headline
  safety conjunct -- *no NO_EVIDENCE_FOUND is ever produced under inadequate
  coverage* -- must still hold.

A :class:`_RaisingExternalReference` double stands in for the external
known-legislation reference and fails the test if it is ever consulted, proving
the coverage guard short-circuits *before* any external dependency is touched.
"""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aegis.agents import (
    CrawlStats,
    ExternalRefResult,
    InMemoryExternalReference,
    NegativeEvidenceAgent,
    NegativeEvidenceOutcome,
)
from aegis.models import FindingType

# Minimum examples per the design convention for all correctness properties.
_MIN_EXAMPLES = 100

# Upper bound for generated counts -- large enough to exercise the "one axis is
# arbitrary while the other is zero" cases without slowing the suite.
_MAX_COUNT = 10_000


class _RaisingExternalReference:
    """External-reference double that must never be consulted under R6.2.

    Implements the :class:`~aegis.agents.ExternalLegislationReference`
    structural contract. The coverage guard is reached *before* the external
    cross-check (R6.4), so for any inadequate-coverage input ``check`` must not
    be called. If it is, the test fails loudly rather than silently passing.
    """

    def check(self, jurisdiction: str, indicator: str) -> ExternalRefResult:
        raise AssertionError(
            "external known-legislation reference was consulted despite "
            f"inadequate coverage ({jurisdiction!r}, {indicator!r}); the R6.2 "
            "coverage guard must short-circuit before the external cross-check"
        )


# Free-form identifiers: the guard is independent of jurisdiction/indicator text.
_names = st.text(max_size=24)

# Positive saturation constants -- confidence scaling is irrelevant to the guard,
# but varying it confirms the withheld determination always carries confidence 0.
_saturations = st.sampled_from([0.5, 1.0, 10.0, 100.0])


@st.composite
def inadequate_coverage_stats(draw: st.DrawFn) -> CrawlStats:
    """Generate :class:`CrawlStats` with zero documents or zero portals (R6.2).

    Spans the full insufficient-coverage input space: zero documents paired with
    any portal count, zero portals paired with any document count, and the
    doubly-empty search where both are zero.
    """
    mode = draw(st.sampled_from(["zero_docs", "zero_portals", "both_zero"]))
    other = draw(st.integers(min_value=0, max_value=_MAX_COUNT))
    if mode == "zero_docs":
        return CrawlStats(docs_scanned=0, portals_crawled=other)
    if mode == "zero_portals":
        return CrawlStats(docs_scanned=other, portals_crawled=0)
    return CrawlStats(docs_scanned=0, portals_crawled=0)


def _guarded_agent(half_saturation: float) -> NegativeEvidenceAgent:
    """Agent wired to a reference that fails if the coverage guard is bypassed."""
    return NegativeEvidenceAgent(
        _RaisingExternalReference(), half_saturation=half_saturation
    )


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(
    jurisdiction=_names,
    indicator=_names,
    stats=inadequate_coverage_stats(),
    half_saturation=_saturations,
)
def test_inadequate_coverage_withholds_determination(
    jurisdiction: str,
    indicator: str,
    stats: CrawlStats,
    half_saturation: float,
) -> None:
    """Zero docs or zero portals (with zero matches) withholds the determination.

    With a corpus scan that found nothing (``relevant_clause_count == 0``) the
    determination is initiated, but inadequate coverage forces it to be withheld:
    the outcome is ``INSUFFICIENT_COVERAGE``, no NO_EVIDENCE_FOUND finding is
    produced, the indicator is not scored positive-for-absence, insufficient
    coverage is reported, and confidence is zero. The external reference is never
    consulted (the double would raise) and the audit trail records the searched
    counts with no external cross-check attached.

    Feature: rdtii-aegis, Property 18
    **Validates: Requirements 6.2**
    """
    agent = _guarded_agent(half_saturation)

    result = agent.evaluate(
        jurisdiction,
        indicator,
        stats,
        relevant_clause_count=0,
    )

    # No NO_EVIDENCE_FOUND determination is produced under inadequate coverage.
    assert result.outcome is NegativeEvidenceOutcome.INSUFFICIENT_COVERAGE
    assert result.finding_type is None
    assert result.positive_for_absence is False

    # Insufficient search coverage is reported.
    assert result.insufficient_coverage_reported is True
    assert result.coverage_sufficient is False

    # A withheld determination is initiated but carries no confidence, and the
    # external dependency is never consulted (audit trail confirms it).
    assert result.initiated is True
    assert result.confidence == 0.0
    assert result.audit_trail.external_reference is None
    assert result.audit_trail.documents_scanned == stats.docs_scanned
    assert result.audit_trail.portals_crawled == stats.portals_crawled


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(
    jurisdiction=_names,
    indicator=_names,
    stats=inadequate_coverage_stats(),
    relevant_clause_count=st.integers(min_value=0, max_value=_MAX_COUNT),
    known_legislation=st.booleans(),
)
def test_no_evidence_found_never_produced_under_inadequate_coverage(
    jurisdiction: str,
    indicator: str,
    stats: CrawlStats,
    relevant_clause_count: int,
    known_legislation: bool,
) -> None:
    """No NO_EVIDENCE_FOUND is ever produced when coverage is inadequate.

    The headline safety conjunct of Property 18 holds for *any* corpus-scan
    result: whether or not relevant clauses were found, and regardless of what
    the (mocked) external reference would say, inadequate coverage never yields a
    NO_EVIDENCE_FOUND determination or a positive-for-absence score. Here the
    external reference is a real in-memory double whose verdict is varied to
    confirm the guard's decision is independent of it.

    Feature: rdtii-aegis, Property 18
    **Validates: Requirements 6.2**
    """
    # Vary the external verdict: when the pair is "known", the reference would
    # contradict absence; otherwise it would confirm it. Neither should matter.
    known = {(jurisdiction, indicator)} if known_legislation else set()
    agent = NegativeEvidenceAgent(InMemoryExternalReference(known))

    result = agent.evaluate(
        jurisdiction,
        indicator,
        stats,
        relevant_clause_count=relevant_clause_count,
    )

    assert result.outcome is not NegativeEvidenceOutcome.NO_EVIDENCE_FOUND
    assert result.finding_type is not FindingType.NO_EVIDENCE_FOUND
    assert result.positive_for_absence is False

    # When the scan found nothing, the coverage guard is the active branch and
    # insufficient coverage must be reported; otherwise the determination was
    # never initiated (R6.1) so coverage is not the reported concern.
    if relevant_clause_count == 0:
        assert result.outcome is NegativeEvidenceOutcome.INSUFFICIENT_COVERAGE
        assert result.insufficient_coverage_reported is True
    else:
        assert result.outcome is NegativeEvidenceOutcome.NOT_INITIATED

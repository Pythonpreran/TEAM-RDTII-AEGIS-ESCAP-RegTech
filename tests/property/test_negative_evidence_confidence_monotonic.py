"""Property test for negative-evidence confidence monotonicity in coverage.

Feature: rdtii-aegis, Property 20

Property 20: Negative-evidence confidence is monotonic in coverage.
*For any* two coverage levels a ≤ b (by combined documents and portals searched),
the confidence assigned to a negative-evidence determination satisfies
``confidence(a) ≤ confidence(b)``.

**Validates: Requirements 6.7**

Requirement 6.7 states the Negative_Evidence_Agent SHALL assign a higher
Confidence_Score to a determination when a greater number of sources have been
searched. The agent's confidence model (``sources / (sources + half_saturation)``)
is monotonically non-decreasing in the combined source count, so a determination
backed by more documents/portals never receives a lower confidence than one
backed by fewer.

The property is exercised against :class:`~aegis.agents.NegativeEvidenceAgent`
with the injected :class:`~aegis.agents.InMemoryExternalReference` test double
(constructed empty, so it confirms absence for every pair). This keeps the
property network-free: no Ollama, Qdrant, Neo4j, or PostgreSQL is touched.

Generators are constrained to the input space where a confidence is actually
assigned: a determination only reaches a ``NO_EVIDENCE_FOUND`` outcome (and thus
a coverage-scaled confidence) when the corpus scan found zero relevant clauses
(R6.1), both documents and portals scanned are strictly positive (R6.2), and the
external reference confirms absence (R6.4). The strategies below guarantee all
three so that every drawn example yields a meaningful, comparable confidence.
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

# Minimum examples per the design convention for all correctness properties.
_MIN_EXAMPLES = 100


@st.composite
def adequate_coverage(draw: st.DrawFn) -> CrawlStats:
    """Generate coverage with strictly positive documents and portals (R6.2).

    Both counts are >= 1 so the coverage guard passes and the evaluation reaches
    a real ``NO_EVIDENCE_FOUND`` determination with an assigned confidence. The
    upper bound is generous (10_000 each) to span small and very large searches.
    """
    docs = draw(st.integers(min_value=1, max_value=10_000))
    portals = draw(st.integers(min_value=1, max_value=10_000))
    return CrawlStats(docs_scanned=docs, portals_crawled=portals)


# Positive, finite half-saturation constants spanning sharp-to-gentle curves;
# monotonicity must hold for every tuning of the confidence function.
half_saturations = st.floats(
    min_value=0.01, max_value=1_000.0, allow_nan=False, allow_infinity=False
)

# Arbitrary jurisdiction/indicator labels: they must not influence the confidence
# assigned, which depends solely on the combined source count.
labels = st.text(max_size=12)


def _confirming_agent(half_saturation: float) -> NegativeEvidenceAgent:
    """Agent whose external reference confirms absence for any pair (R6.4)."""
    return NegativeEvidenceAgent(
        InMemoryExternalReference(set()), half_saturation=half_saturation
    )


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(
    first=adequate_coverage(),
    second=adequate_coverage(),
    half_saturation=half_saturations,
    jurisdiction=labels,
    indicator=labels,
)
def test_confidence_is_non_decreasing_in_combined_sources(
    first: CrawlStats,
    second: CrawlStats,
    half_saturation: float,
    jurisdiction: str,
    indicator: str,
) -> None:
    """Lower combined coverage never yields higher confidence than higher coverage.

    Orders an arbitrary pair of adequate-coverage searches by their combined
    document+portal count and asserts ``confidence(a) ≤ confidence(b)`` for
    a ≤ b. When the two totals are equal the confidences must be exactly equal,
    since confidence depends only on the combined source count.

    Feature: rdtii-aegis, Property 20
    **Validates: Requirements 6.7**
    """
    agent = _confirming_agent(half_saturation)
    lower, higher = sorted((first, second), key=lambda s: s.total_sources)

    low_result = agent.evaluate(
        jurisdiction, indicator, lower, relevant_clause_count=0
    )
    high_result = agent.evaluate(
        jurisdiction, indicator, higher, relevant_clause_count=0
    )

    # Both must be genuine determinations carrying a coverage-scaled confidence.
    assert low_result.outcome is NegativeEvidenceOutcome.NO_EVIDENCE_FOUND
    assert high_result.outcome is NegativeEvidenceOutcome.NO_EVIDENCE_FOUND

    # The headline property: confidence is monotonically non-decreasing in coverage.
    assert low_result.confidence <= high_result.confidence

    # Confidence depends only on the combined source count: equal totals tie.
    if lower.total_sources == higher.total_sources:
        assert low_result.confidence == high_result.confidence

    # Confidences stay within the valid score band in every case.
    assert 0.0 <= low_result.confidence <= 1.0
    assert 0.0 <= high_result.confidence <= 1.0


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(
    coverages=st.lists(adequate_coverage(), min_size=1, max_size=15),
    half_saturation=half_saturations,
    jurisdiction=labels,
    indicator=labels,
)
def test_confidence_sequence_is_monotonic_across_increasing_coverage(
    coverages: list[CrawlStats],
    half_saturation: float,
    jurisdiction: str,
    indicator: str,
) -> None:
    """Across any chain of increasing coverage, the confidences never decrease.

    Generalises the pairwise property to an arbitrary-length sequence: sorting
    the searches by combined source count and evaluating each must produce a
    non-decreasing sequence of confidences. This catches any non-monotonic dip
    that a single pair might miss.

    Feature: rdtii-aegis, Property 20
    **Validates: Requirements 6.7**
    """
    agent = _confirming_agent(half_saturation)
    ordered = sorted(coverages, key=lambda s: s.total_sources)

    confidences = [
        agent.evaluate(
            jurisdiction, indicator, stats, relevant_clause_count=0
        ).confidence
        for stats in ordered
    ]

    # Non-decreasing across non-decreasing combined source counts.
    assert confidences == sorted(confidences)
    # Equal source totals must map to identical confidences.
    for i in range(len(ordered) - 1):
        if ordered[i].total_sources == ordered[i + 1].total_sources:
            assert confidences[i] == confidences[i + 1]

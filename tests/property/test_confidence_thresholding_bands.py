"""Property test for confidence thresholding bands.

Feature: rdtii-aegis, Property 29

Property 29: Confidence thresholding bands.
*For any* Finding: confidence below 0.6 is rejected; confidence in [0.6, 0.8]
requires human approval before export; confidence above 0.8 is accepted pending
human sign-off.

**Validates: Requirements 8.8, 8.9, 8.10**

Layer 5 of the Anti-Hallucination Framework
(:mod:`aegis.antihallucination.confidence_gate`) is a pure, deterministic
mapping from a candidate finding's confidence onto a fixed set of bands, so the
property is asserted directly on the returned :class:`ConfidenceBand` /
:class:`ConfidenceResult` with no external dependencies. The boundary points
``0.6`` and ``0.8`` are exercised explicitly (the requirement makes the middle
band inclusive on both ends) alongside Hypothesis-generated confidences spanning
the whole ``[0.0, 1.0]`` interval.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from aegis.antihallucination.confidence_gate import (
    APPROVAL_UPPER,
    REJECT_BELOW,
    ConfidenceBand,
    classify_confidence,
    confidence_gate,
)
from aegis.models import AuthorityTier, Citation, FindingType
from aegis.models.finding import CandidateFinding

# All correctness properties run a minimum of 100 examples (design convention).
_MIN_EXAMPLES = 100

# The two band boundaries; the middle (approval) band is inclusive on both ends.
_LOWER = REJECT_BELOW  # 0.6
_UPPER = APPROVAL_UPPER  # 0.8

# Confidences across the whole unit interval, plus values that crowd the two
# band boundaries so the inclusive/exclusive edges are exercised.
_confidences = st.one_of(
    st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    st.sampled_from(
        [
            0.0,
            0.5999999999,
            _LOWER,  # 0.6 -> requires approval (inclusive lower edge)
            0.6000000001,
            0.7,
            0.7999999999,
            _UPPER,  # 0.8 -> requires approval (inclusive upper edge)
            0.8000000001,
            1.0,
        ]
    ),
)


def _expected_band(confidence: float) -> ConfidenceBand:
    """The band the requirement prescribes for ``confidence`` (R8.8-R8.10)."""
    if confidence < _LOWER:
        return ConfidenceBand.REJECTED
    if confidence <= _UPPER:
        return ConfidenceBand.ACCEPTED_REQUIRES_APPROVAL
    return ConfidenceBand.ACCEPTED_PENDING_SIGNOFF


def _make_candidate(confidence: float) -> CandidateFinding:
    """A minimal pre-verification candidate carrying the given confidence.

    ``CandidateFinding`` relaxes the positive/verbatim invariants (those gates
    are applied by the framework), so any confidence in ``[0.0, 1.0]`` can be
    constructed without tripping construction-time validation.
    """
    citation = Citation(
        document_title="Personal Data Protection Act 2012",
        source_url="https://sso.agc.gov.sg/Act/PDPA2012",
        retrieval_timestamp=datetime(2026, 6, 15, 10, 23, tzinfo=UTC),
        document_sha256="0" * 64,
        char_offset_start=100,
        char_offset_end=180,
        authority_tier=AuthorityTier.TIER_1,
    )
    return CandidateFinding(
        jurisdiction="Singapore",
        indicator="6.4",
        finding=FindingType.POSITIVE,
        confidence=confidence,
        citation=citation,
        verbatim_text="placeholder verbatim text",
        reasoning="Placeholder reasoning statement.",
    )


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(confidence=_confidences)
@example(confidence=_LOWER)  # 0.6 inclusive lower edge of the approval band
@example(confidence=_UPPER)  # 0.8 inclusive upper edge of the approval band
def test_confidence_thresholding_bands(confidence: float) -> None:
    """Confidence maps onto the correct band and gate verdict.

    Feature: rdtii-aegis, Property 29
    **Validates: Requirements 8.8, 8.9, 8.10**
    """
    expected = _expected_band(confidence)

    # The pure mapping agrees with the requirement-prescribed band.
    band = classify_confidence(confidence)
    assert band == expected

    # The gate, applied to a candidate finding carrying this confidence, resolves
    # the same band and the verdict consistent with it.
    result = confidence_gate(_make_candidate(confidence))
    assert result.band == expected
    assert result.confidence == confidence

    if confidence < _LOWER:
        # R8.8: below threshold -> rejected, gate does not pass it through.
        assert band == ConfidenceBand.REJECTED
        assert result.verdict.rejected
        assert not result.passed
        assert not result.requires_approval
        assert not result.pending_signoff
    elif confidence <= _UPPER:
        # R8.9: [0.6, 0.8] inclusive -> accepted but requires human approval.
        assert band == ConfidenceBand.ACCEPTED_REQUIRES_APPROVAL
        assert result.passed
        assert result.requires_approval
        assert not result.pending_signoff
    else:
        # R8.10: above 0.8 -> accepted pending human sign-off.
        assert band == ConfidenceBand.ACCEPTED_PENDING_SIGNOFF
        assert result.passed
        assert result.pending_signoff
        assert not result.requires_approval


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(confidence=_confidences)
def test_bands_partition_the_unit_interval(confidence: float) -> None:
    """Every confidence falls into exactly one band -- no gaps, no overlaps.

    Feature: rdtii-aegis, Property 29
    **Validates: Requirements 8.8, 8.9, 8.10**
    """
    band = classify_confidence(confidence)

    in_rejected = confidence < _LOWER
    in_approval = _LOWER <= confidence <= _UPPER
    in_signoff = confidence > _UPPER

    # Exactly one membership predicate holds for any confidence.
    assert sum((in_rejected, in_approval, in_signoff)) == 1

    expected = {
        in_rejected: ConfidenceBand.REJECTED,
        in_approval: ConfidenceBand.ACCEPTED_REQUIRES_APPROVAL,
        in_signoff: ConfidenceBand.ACCEPTED_PENDING_SIGNOFF,
    }[True]
    assert band == expected
